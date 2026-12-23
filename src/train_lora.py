"""QLoRA fine-tuning script for Qwen2.5-VL-3B-Instruct on Google Colab T4 (16 GB VRAM)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_parser import load_config


class SynWTSMultimodalDataset(Dataset):
    """Loads packaged JSONL samples and resolves 448x252 JPEG frame paths."""

    def __init__(self, jsonl_path: Path, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.samples: list[dict[str, Any]] = []
        skipped = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sample = json.loads(line)
                if all((self.data_dir / rel_path).is_file() for rel_path in sample["frames"]):
                    self.samples.append(sample)
                else:
                    skipped += 1
        if skipped > 0:
            print(
                f"[Dataset] Skipped {skipped} samples with missing frame files from {jsonl_path.name}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        pil_frames = [
            Image.open(self.data_dir / rel_path).convert("RGB")
            for rel_path in sample["frames"]
        ]
        # Replace relative path strings with loaded PIL Images in user message
        messages = []
        for msg in sample["messages"]:
            if msg["role"] == "user":
                new_content = []
                for item in msg["content"]:
                    if item.get("type") == "video":
                        new_content.append({"type": "video", "video": pil_frames})
                    else:
                        new_content.append(item)
                messages.append({"role": "user", "content": new_content})
            else:
                messages.append(msg)
        return {"messages": messages}


class Qwen25VLDataCollator:
    """Collator for batch_size=1 Qwen2.5-VL causal LM fine-tuning with prompt masking."""

    def __init__(self, processor: AutoProcessor) -> None:
        self.processor = processor

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        assert len(batch) == 1, "Qwen25VLDataCollator expects per_device_train_batch_size=1"
        messages = batch[0]["messages"]

        full_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        prompt_text = self.processor.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )

        image_inputs, video_inputs = process_vision_info(messages)
        full_inputs = self.processor(
            text=[full_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        prompt_inputs = self.processor(
            text=[prompt_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        prompt_len = prompt_inputs["input_ids"].shape[1]
        labels = full_inputs["input_ids"].clone()
        labels[:, :prompt_len] = -100
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        full_inputs["labels"] = labels
        return dict(full_inputs)


class SaveProcessorOnCheckpointCallback(TrainerCallback):
    """Ensure the processor is saved alongside the LoRA adapter at every checkpoint."""

    def __init__(self, processor: AutoProcessor) -> None:
        self.processor = processor

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if ckpt_dir.exists():
            self.processor.save_pretrained(ckpt_dir)


def load_qlora_model_and_processor(
    config: dict[str, Any],
) -> tuple[Any, AutoProcessor]:
    """Load Qwen2.5-VL-3B-Instruct in 4-bit NF4 (float16) with frozen vision tower."""
    model_cfg = config["model"]
    lora_cfg = config["lora"]
    model_id = model_cfg["model_id"]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
    )

    # Freeze vision tower explicitly
    if hasattr(model, "visual"):
        for param in model.visual.parameters():
            param.requires_grad = False

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        task_type=str(lora_cfg.get("task_type", "CAUSAL_LM")),
        target_modules=list(
            lora_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
        ),
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=int(model_cfg.get("min_pixels", 128 * 28 * 28)),
        max_pixels=int(model_cfg.get("max_pixels", 256 * 28 * 28)),
    )
    return model, processor


def resolve_resume_checkpoint(
    resume_arg: str | None, output_dir: Path
) -> str | bool | None:
    """Resolve explicit checkpoint path or 'auto' to latest checkpoint-* in output_dir."""
    if not resume_arg:
        return None
    if resume_arg.lower() == "auto":
        if not output_dir.exists():
            return None
        ckpts = sorted(
            output_dir.glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        return str(ckpts[-1]) if ckpts else None
    return resume_arg


def main() -> None:
    arg_parser = argparse.ArgumentParser(
        description="3-epoch QLoRA fine-tuning of Qwen2.5-VL-3B-Instruct on SynWTS"
    )
    arg_parser.add_argument("--config", type=str, default="configs/config.yaml")
    arg_parser.add_argument("--data_dir", type=str, default="data/colab_pack")
    arg_parser.add_argument(
        "--train_jsonl",
        type=str,
        default=None,
        help="Optional explicit train JSONL path (defaults to config paths.train_jsonl or <data_dir>/train.jsonl)",
    )
    arg_parser.add_argument(
        "--output_dir", type=str, default="checkpoints/qwen25vl_synwts_lora"
    )
    arg_parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint or 'auto' to resume from latest checkpoint in output_dir",
    )
    arg_parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run 1 forward+backward pass to verify VRAM without full training",
    )
    args = arg_parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_jsonl_path = Path(
        args.train_jsonl
        or cfg.get("paths", {}).get("train_jsonl")
        or (data_dir / "train.jsonl")
    )
    val_jsonl_path = Path(
        cfg.get("paths", {}).get("val_jsonl")
        or (data_dir / "val.jsonl")
    )
    train_dataset = SynWTSMultimodalDataset(train_jsonl_path, data_dir)
    val_dataset = SynWTSMultimodalDataset(val_jsonl_path, data_dir)
    print(f"Loaded train={len(train_dataset)} ({train_jsonl_path.name}), val={len(val_dataset)} ({val_jsonl_path.name}) from {data_dir}")

    model, processor = load_qlora_model_and_processor(cfg)
    collator = Qwen25VLDataCollator(processor)

    if args.dry_run:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model.train()
        batch = collator([train_dataset[0]])
        batch = {k: v.to(model.device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        peak_vram = (
            torch.cuda.max_memory_allocated() / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        print(f"[DRY RUN] Loss={loss.item():.4f} | Peak VRAM={peak_vram:.3f} GB")
        return

    train_cfg = cfg.get("training", {})
    load_best = bool(train_cfg.get("load_best_model_at_end", False))
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=int(train_cfg.get("num_train_epochs", 3)),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(train_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "cosine")),
        warmup_steps=float(train_cfg.get("warmup_steps", 0.05)),
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        save_strategy=str(train_cfg.get("save_strategy", "epoch")),
        eval_strategy=str(train_cfg.get("eval_strategy", "epoch")),
        save_total_limit=int(train_cfg.get("save_total_limit", 3)),
        load_best_model_at_end=load_best,
        metric_for_best_model=train_cfg.get("metric_for_best_model") if load_best else None,
        greater_is_better=train_cfg.get("greater_is_better") if load_best else None,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        report_to="none",
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        callbacks=[SaveProcessorOnCheckpointCallback(processor)],
    )

    resume_ckpt = resolve_resume_checkpoint(args.resume_from_checkpoint, output_dir)
    if resume_ckpt:
        print(f"Resuming training from checkpoint: {resume_ckpt}")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    final_dir = output_dir / "final_adapter"
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    print(f"Training complete. Final LoRA adapter and processor saved to {final_dir}")


if __name__ == "__main__":
    main()
