"""Decoupled 2-pass inference with prefix KV caching + training-free SemanticRefiner."""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_parser import load_config
from src.inference_zeroshot import filter_pack_samples
from src.schema import SharedEvidenceRecord
from experiments.v3.src.semantic_refiner import INCIDENT_TYPES, STANCES, SemanticRefiner
from experiments.v3.src.visual_evidence import (
    configure_processor_pixels,
    load_and_cap_frames,
    summarize_tracks_from_bboxes,
)

PASS1_SYSTEM_PROMPT = (
    "You are an autonomous traffic safety perception agent. "
    "Given 8 sequential frames from a single camera view (and optional track summary), "
    "classify the safety stance ('supports', 'contradicts', 'not_visible') and incident_type "
    "('pedestrian_vehicle_conflict', 'no_incident', 'collision', 'near_miss')."
)

PASS2_SYSTEM_PROMPT = (
    "You are an autonomous traffic safety perception agent. "
    "Given 8 sequential frames and the verified classification, write ONLY a concise, factual "
    "1-3 sentence observation matching the frames and locked stance/incident_type."
)


def _get_cache_kwarg_name(model: Any) -> str:
    """Return 'cache' on transformers 5.x (if supported), else 'past_key_values'."""
    target = model
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        target = model.base_model.model
    params = inspect.signature(target.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def _get_rope_deltas(model: Any) -> torch.Tensor | None:
    """Read cached M-RoPE rope_deltas through PeftModel wrappers if present."""
    for candidate in (
        model,
        getattr(model, "model", None),
        getattr(getattr(model, "base_model", None), "model", None),
        getattr(getattr(getattr(model, "base_model", None), "model", None), "model", None),
    ):
        if candidate is not None and hasattr(candidate, "rope_deltas"):
            rd = getattr(candidate, "rope_deltas")
            if rd is not None:
                return rd
    return None


def _extract_cache(outputs: Any) -> Any:
    """Extract cache object across transformers 4.x (`past_key_values`) and 5.x (`cache`)."""
    c = getattr(outputs, "cache", None)
    if c is None:
        c = getattr(outputs, "past_key_values", None)
    return c


def _restore_cache_length(cache: Any, target_len: int) -> None:
    """Truncate DynamicCache back to `target_len` across transformers 4.x and 5.x."""
    if not hasattr(cache, "crop") or not hasattr(cache, "get_seq_length"):
        return
    cur_len = int(cache.get_seq_length())
    if cur_len > target_len:
        try:
            cache.crop(-(cur_len - target_len))
        except (TypeError, ValueError):
            cache.crop(target_len)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file + os.replace to prevent truncated outputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
            json.dump(payload, tmp_f, indent=2)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def score_candidate_continuations(
    model: Any,
    tokenizer: Any,
    prefix_kv: Any,
    prefix_logits: torch.Tensor,
    prefix_seq_len: int,
    candidates: list[str],
    device: Any,
    rope_deltas: torch.Tensor | None = None,
    prefix_inputs: dict[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Score normalized probabilities for candidate strings using prefix KV cache safely.

    Uses explicit 3D M-RoPE `position_ids` (shape 3 x 1 x q_len, incorporating `rope_deltas`)
    and `cache_position` to prevent transformers 5.x `compute_3d_position_ids` broadcast errors.
    """
    cache_kwarg = _get_cache_kwarg_name(model)
    can_crop = hasattr(prefix_kv, "crop")
    log_probs: list[float] = []

    for cand in candidates:
        cand_ids = tokenizer.encode(cand, add_special_tokens=False)
        if not cand_ids:
            log_probs.append(-1e9)
            continue

        # First token is scored directly from prefix_logits[-1]
        lp = float(F.log_softmax(prefix_logits[0, -1, :].float(), dim=-1)[cand_ids[0]].item())
        if len(cand_ids) > 1:
            cand_in = torch.tensor([cand_ids[:-1]], device=device, dtype=torch.long)
            q_len = int(cand_in.shape[1])
            attn = torch.ones((1, prefix_seq_len + q_len), device=device, dtype=torch.long)
            cache_pos = torch.arange(prefix_seq_len, prefix_seq_len + q_len, device=device, dtype=torch.long)
            pos_1d = torch.arange(prefix_seq_len, prefix_seq_len + q_len, device=device, dtype=torch.long)
            pos_3d = pos_1d.view(1, 1, -1).expand(3, 1, -1)
            if rope_deltas is not None:
                pos_3d = pos_3d + rope_deltas.to(device=device, dtype=pos_3d.dtype).view(1, 1, 1)

            kv = prefix_kv if can_crop else copy.deepcopy(prefix_kv)
            fwd_kwargs: dict[str, Any] = {
                "input_ids": cand_in,
                "attention_mask": attn,
                "position_ids": pos_3d,
                "cache_position": cache_pos,
                "use_cache": True,
                cache_kwarg: kv,
            }
            try:
                with torch.inference_mode():
                    out = model(**fwd_kwargs)
                for i in range(q_len):
                    lp += float(F.log_softmax(out.logits[0, i, :].float(), dim=-1)[cand_ids[i + 1]].item())
                if can_crop:
                    _restore_cache_length(prefix_kv, prefix_seq_len)
            except Exception as exc:
                if can_crop:
                    try:
                        _restore_cache_length(prefix_kv, prefix_seq_len)
                    except Exception:
                        pass
                if prefix_inputs is None:
                    raise
                print(
                    f"[WARN] Cached continuation scoring failed for {cand!r} ({exc}); "
                    "falling back to uncached full-sequence scoring.",
                    flush=True,
                )
                full_ids = torch.cat([prefix_inputs["input_ids"], torch.tensor([cand_ids], device=device, dtype=torch.long)], dim=1)
                full_attn = torch.ones_like(full_ids)
                full_kwargs = {k: v for k, v in prefix_inputs.items() if k not in {"input_ids", "attention_mask"}}
                full_kwargs["input_ids"] = full_ids
                full_kwargs["attention_mask"] = full_attn
                full_kwargs["use_cache"] = False
                with torch.inference_mode():
                    out_full = model(**full_kwargs)
                lp = 0.0
                for i, tok_id in enumerate(cand_ids):
                    logits_pos = out_full.logits[0, prefix_seq_len - 1 + i, :]
                    lp += float(F.log_softmax(logits_pos.float(), dim=-1)[tok_id].item())

        log_probs.append(lp / max(1, len(cand_ids)))

    probs_t = F.softmax(torch.tensor(log_probs, dtype=torch.float32), dim=0)
    return {c: round(float(p), 5) for c, p in zip(candidates, probs_t.tolist())}


class DecoupledV3Runner:
    """Single-model 2-pass inference with prefix KV caching and SemanticRefiner."""

    def __init__(
        self,
        config_path: str | Path = "experiments/v3/configs/train_v3.yaml",
        adapter_path: str | Path | None = None,
        disable_tracks: bool = False,
        track_summaries_json: str | Path | None = None,
    ) -> None:
        self.config = load_config(config_path)
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.disable_tracks = disable_tracks
        self.track_summaries: dict[str, str] = {}
        ts_path = Path(
            track_summaries_json
            or self.config["paths"].get("val_track_summaries", "data/colab_pack/val_track_summaries.json")
        )
        if not self.disable_tracks and ts_path.is_file():
            self.track_summaries = json.loads(ts_path.read_text(encoding="utf-8"))
            print(f"Loaded {len(self.track_summaries)} precomputed track summaries from {ts_path}", flush=True)

        mcfg = self.config["model"]
        model_id = mcfg["model_id"]
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=torch.float16,
            attn_implementation=mcfg.get("attn_implementation", "sdpa"),
        )
        self.model = PeftModel.from_pretrained(base, self.adapter_path) if self.adapter_path else base
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(model_id)
        configure_processor_pixels(
            self.processor,
            shortest_edge=int(mcfg.get("shortest_edge", 100352)),
            longest_edge=int(mcfg.get("longest_edge", 200704)),
        )
        self.resize_wh = (int(mcfg.get("resize_width", 448)), int(mcfg.get("resize_height", 252)))
        self.pass2_max_tokens = int(mcfg.get("pass2_max_new_tokens", 280))

    def _encode_prefix_kv(
        self, pil_frames: list[Any], prompt_text: str
    ) -> tuple[Any, torch.Tensor, int, torch.Tensor | None, dict[str, torch.Tensor]]:
        messages = [
            {"role": "system", "content": PASS1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": pil_frames},
                    {"type": "text", "text": prompt_text},
                ],
            },
        ]
        chat_str = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[chat_str], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
        ).to(self.model.device)
        with torch.inference_mode():
            out = self.model(**inputs, use_cache=True)
        seq_len = int(inputs["input_ids"].shape[1])
        prefix_kv = _extract_cache(out)
        rope_deltas = _get_rope_deltas(self.model)
        return prefix_kv, out.logits, seq_len, rope_deltas, dict(inputs)

    def _generate_observation(
        self,
        pil_frames: list[Any],
        incident_id: str,
        camera_id: str,
        locked_stance: str,
        locked_type: str,
        track_summary: str,
    ) -> str:
        if locked_stance == "not_visible":
            return f"Neither the pedestrian nor the vehicle is clearly visible in camera {camera_id}."
        user_txt = (
            f"Incident: {incident_id} | Camera: {camera_id}\n"
            f"Track summary: {track_summary}\n"
            f"Verified stance: {locked_stance} | Verified incident_type: {locked_type}\n"
            "Write a concise factual observation of pedestrian and vehicle behavior."
        )
        messages = [
            {"role": "system", "content": PASS2_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": pil_frames},
                    {"type": "text", "text": user_txt},
                ],
            },
        ]
        chat_str = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[chat_str], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
        ).to(self.model.device)
        with torch.inference_mode():
            gen_ids = self.model.generate(**inputs, max_new_tokens=self.pass2_max_tokens, do_sample=False)
        trimmed = gen_ids[0][inputs["input_ids"].shape[1] :]
        return self.processor.tokenizer.decode(trimmed, skip_special_tokens=True).strip()

    def run_pack(
        self,
        data_dir: Path,
        split: str = "val",
        sample_strategy: str = "all",
        max_clips: int = 25,
        use_refiner: bool = True,
        train_jsonl_for_refiner: Path | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Run Pass 1 (cached prefix log-probs) -> Refiner -> Pass 2 (grounded observation)."""
        jsonl_path = data_dir / f"{split}.jsonl"
        all_samples = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        selected = filter_pack_samples(all_samples, sample_strategy, max_clips)

        bbox_root = Path(self.config["paths"]["bbox_dir"])
        raw_results: list[dict[str, Any]] = []

        for idx, sample in enumerate(selected, 1):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()

            meta = json.loads(sample["messages"][-1]["content"])
            incident_id = meta["incident_id"]
            camera_id = sample["camera_id"]
            view = sample["view"]
            t_start = float(meta["t_start"])
            t_end = float(meta["t_end"])

            pil_frames = load_and_cap_frames(
                [data_dir / rel for rel in sample["frames"]],
                resize_wh=self.resize_wh,
                cap_pixels_per_frame=True,
            )
            clip_key = f"{incident_id}|{camera_id}"
            if self.disable_tracks:
                track_summary = "tracks_unavailable"
            elif clip_key in self.track_summaries:
                track_summary = self.track_summaries[clip_key]
            else:
                track_summary = summarize_tracks_from_bboxes(
                    bbox_root, split, sample["scenario_id"], view, camera_id, sample["phase_id"]
                )
            p1_prompt = (
                f"Incident: {incident_id} | Camera: {camera_id} ({view}) | "
                f"Window: {t_start:.2f}s-{t_end:.2f}s\nTrack summary: {track_summary}\n"
                "Classify stance and incident_type."
            )
            prefix_kv, prefix_logits, seq_len, rope_deltas, prefix_inputs = self._encode_prefix_kv(
                pil_frames, p1_prompt
            )
            stance_probs = score_candidate_continuations(
                self.model,
                self.processor.tokenizer,
                prefix_kv,
                prefix_logits,
                seq_len,
                STANCES,
                self.model.device,
                rope_deltas=rope_deltas,
                prefix_inputs=prefix_inputs,
            )
            type_probs = score_candidate_continuations(
                self.model,
                self.processor.tokenizer,
                prefix_kv,
                prefix_logits,
                seq_len,
                INCIDENT_TYPES,
                self.model.device,
                rope_deltas=rope_deltas,
                prefix_inputs=prefix_inputs,
            )
            del prefix_kv, prefix_logits, prefix_inputs

            raw_stance = max(stance_probs, key=stance_probs.get)
            raw_type = max(type_probs, key=type_probs.get)
            objs = []
            if raw_stance != "not_visible":
                if "pedestrian:present" in track_summary:
                    objs.append({"track_id": -1, "class": "pedestrian", "bbox": [0.0, 0.0, 0.0, 0.0]})
                if "vehicle:present" in track_summary:
                    objs.append({"track_id": -1, "class": "vehicle", "bbox": [0.0, 0.0, 0.0, 0.0]})

            raw_obs = self._generate_observation(
                pil_frames, incident_id, camera_id, raw_stance, raw_type, track_summary
            )
            rec = SharedEvidenceRecord(
                incident_id=incident_id,
                dataset="synwts",
                camera_id=camera_id,
                t_start=t_start,
                t_end=t_end,
                incident_type=raw_type,
                observation=raw_obs,
                stance=raw_stance,
                objects=objs,
                confidence=round(stance_probs[raw_stance], 3),
                quality={"blur": 0.05, "occlusion": 0.85 if raw_stance == "not_visible" else 0.1},
                sensor_status="ok",
                model="qwen2.5-vl-3b-instruct",
            )
            lat = round(time.perf_counter() - t0, 3)
            vram = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

            raw_results.append({
                "incident_id": incident_id,
                "camera_id": camera_id,
                "view": view,
                "phase_name": f"phase_{sample['phase_id']}",
                "mode": "json",
                "attempts": 1,
                "valid": True,
                "error": None,
                "record": rec.model_dump(by_alias=True),
                "stance_probs": stance_probs,
                "incident_type_probs": type_probs,
                "latency_sec": lat,
                "peak_vram_gb": vram,
            })
            print(
                f"[v3] {idx}/{len(selected)} | {incident_id} | {camera_id} | "
                f"{raw_stance}/{raw_type} | {lat:.2f}s | {vram:.2f} GB",
                flush=True,
            )

        if use_refiner:
            refiner = SemanticRefiner().fit_from_jsonl(
                train_jsonl_for_refiner or Path(self.config["paths"]["raw_train_jsonl"])
            )
            refined_results = refiner.refine_records(raw_results)
        else:
            refined_results = raw_results
        return raw_results, refined_results


def main() -> None:
    parser = argparse.ArgumentParser(description="EVI-VLA v3 Decoupled Inference")
    parser.add_argument("--config", type=str, default="experiments/v3/configs/train_v3.yaml")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="data/colab_pack")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--sample_strategy", type=str, default="all", choices=["first", "one_per_scenario", "one_per_scenario_camera", "all"])
    parser.add_argument("--max_clips", type=int, default=25)
    parser.add_argument("--disable_tracks", "--disable-tracks", action="store_true", dest="disable_tracks")
    parser.add_argument("--track_summaries_json", type=str, default=None, help="Optional precomputed val_track_summaries.json path")
    parser.add_argument("--no_refiner", action="store_true")
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()

    runner = DecoupledV3Runner(
        config_path=args.config,
        adapter_path=args.adapter_path,
        disable_tracks=args.disable_tracks,
        track_summaries_json=args.track_summaries_json,
    )
    raw_res, ref_res = runner.run_pack(
        data_dir=Path(args.data_dir),
        split=args.split,
        sample_strategy=args.sample_strategy,
        max_clips=args.max_clips,
        use_refiner=not args.no_refiner,
    )

    out_p = Path(args.output_path)
    raw_p = out_p.with_suffix(".raw.json")

    for p, res in ((raw_p, raw_res), (out_p, ref_res)):
        payload = {
            "split": args.split,
            "mode": "json",
            "model_id": runner.config["model"]["model_id"],
            "adapter_path": args.adapter_path,
            "sample_strategy": args.sample_strategy,
            "disable_tracks": args.disable_tracks,
            "num_clips": len(res),
            "avg_latency_sec": round(sum(r["latency_sec"] for r in res) / max(1, len(res)), 3),
            "max_peak_vram_gb": round(max((r["peak_vram_gb"] for r in res), default=0.0), 3),
            "results": res,
        }
        _atomic_write_json(p, payload)
    print(f"Saved raw Pass-1 -> {raw_p} and refined -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
