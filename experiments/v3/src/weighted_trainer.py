"""Field-weighted SFT Trainer for Qwen2.5-VL eliminating causal-LM gradient drowning."""

from __future__ import annotations

import json
import re
from typing import Any

import torch
import torch.nn.functional as F
from transformers import Trainer


def build_token_loss_weights(
    tokenizer: Any,
    input_ids: torch.Tensor,
    prompt_len: int,
    assistant_text: str,
    is_vqa_aux: bool,
    field_weights: dict[str, float],
) -> torch.Tensor:
    """Build per-token loss weight tensor aligned with `input_ids` (0.0 for prompt/pad)."""
    seq_len = input_ids.shape[1]
    weights = torch.zeros((1, seq_len), dtype=torch.float32)

    if is_vqa_aux:
        u_w = float(field_weights.get("vqa_uniform", 1.0))
        weights[:, prompt_len:] = u_w
        pad_id = tokenizer.pad_token_id
        if pad_id is not None:
            weights[input_ids == pad_id] = 0.0
        return weights

    # Default JSON syntax/boilerplate weight for all assistant tokens
    syntax_w = float(field_weights.get("json_syntax", 0.25))
    weights[:, prompt_len:] = syntax_w

    # Locate character spans of JSON values in assistant_text and map via offset_mapping
    enc = tokenizer(assistant_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]

    span_weights: list[tuple[int, int, float]] = []
    field_patterns = [
        ("stance", r'"stance"\s*:\s*"([^"]*)"', float(field_weights.get("stance", 6.0))),
        ("incident_type", r'"incident_type"\s*:\s*"([^"]*)"', float(field_weights.get("incident_type", 5.0))),
        ("objects", r'"objects"\s*:\s*(\[.*?\])(?=\s*,)', float(field_weights.get("objects", 2.0))),
        ("observation", r'"observation"\s*:\s*"((?:[^"\\]|\\.)*)"', float(field_weights.get("observation", 1.0))),
    ]
    for _, pat, w_val in field_patterns:
        m = re.search(pat, assistant_text, re.DOTALL)
        if m:
            span_weights.append((m.start(1), m.end(1), w_val))

    # Map assistant_text token weights onto input_ids[0, prompt_len:]
    n_asst = min(len(offsets), seq_len - prompt_len)
    for tok_i in range(n_asst):
        c_start, c_end = offsets[tok_i]
        for s_start, s_end, w_val in span_weights:
            if c_end > s_start and c_start < s_end:
                weights[0, prompt_len + tok_i] = w_val
                break

    pad_id = tokenizer.pad_token_id
    if pad_id is not None:
        weights[input_ids == pad_id] = 0.0
    return weights


class FieldWeightedSFTTrainer(Trainer):
    """HF Trainer subclass applying normalized per-token field weights (no sample double-weighting)."""

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> Any:
        loss_weights = inputs.pop("loss_weights", None)
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        if loss_weights is None or labels is None:
            loss = outputs.loss
            return (loss, outputs) if return_outputs else loss

        # Shift logits and labels for causal next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        shift_weights = loss_weights[:, 1:].contiguous().to(shift_logits.device, dtype=torch.float32)

        valid_mask = (shift_labels != -100).to(dtype=torch.float32)
        effective_weights = shift_weights * valid_mask

        per_token_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(shift_labels).to(dtype=torch.float32)

        loss = (per_token_loss * effective_weights).sum() / effective_weights.sum().clamp_min(1.0)
        return (loss, outputs) if return_outputs else loss
