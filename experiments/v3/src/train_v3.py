"""T4-safe QLoRA v3 trainer with field-weighted token loss & sub-epoch checkpointing."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5_VLForConditionalGeneration,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_parser import load_config
from experiments.v3.src.visual_evidence import configure_processor_pixels, load_and_cap_frames
from experiments.v3.src.weighted_trainer import (
    FieldWeightedSFTTrainer,
    build_token_loss_weights,
)


class V3MultitaskDataset(Dataset):
    """Loads v3 multitask JSONL (balanced JSON rows + auxiliary VQA rows)."""

    def __init__(self, jsonl_path: Path, data_dir: Path, resize_wh: tuple[int, int]) -> None:
        self.data_dir = data_dir
        self.resize_wh = resize_wh
        self.samples: list[dict[str, Any]] = []
        skipped = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sample = json.loads(line)
                if all((self.data_dir / rel).is_file() for rel in sample["frames"]):
                    self.samples.append(sample)
                else:
                    skipped += 1
        if skipped > 0:
            print(f"[Dataset] Skipped {skipped} samples with missing frames from {jsonl_path.name}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        frame_paths = [self.data_dir / rel for rel in sample["frames"]]
        pil_frames = load_and_cap_frames(frame_paths, resize_wh=self.resize_wh, cap_pixels_per_frame=True)
        messages = []
        for msg in sample["messages"]:
            if msg["role"] == "user":
                new_content = [
                    {"type": "video", "video": pil_frames} if item.get("type") == "video" else item
                    for item in msg["content"]
                ]
                messages.append({"role": "user", "content": new_content})
            else:
                messages.append(msg)
        return {
            "messages": messages,
            "is_vqa_aux": bool(sample.get("task_type") == "vqa_aux"),
        }


class V3WeightedCollator:
    """Collator computing prompt-masked labels and per-token field loss weights."""

    def __init__(self, processor: AutoProcessor, field_weights: dict[str, float]) -> None:
        self.processor = processor
        self.field_weights = field_weights

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        assert len(batch) == 1, "V3WeightedCollator expects per_device_train_batch_size=1"
        messages = batch[0]["messages"]
        is_vqa_aux = batch[0]["is_vqa_aux"]
        assistant_text = messages[-1]["content"]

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

        loss_weights = build_token_loss_weights(
            tokenizer=self.processor.tokenizer,
            input_ids=full_inputs["input_ids"],
            prompt_len=prompt_len,
            assistant_text=assistant_text,
            is_vqa_aux=is_vqa_aux,
            field_weights=self.field_weights,
        )
        full_inputs["labels"] = labels
        full_inputs["loss_weights"] = loss_weights
        return dict(full_inputs)


class SubEpochSaveCallback(TrainerCallback):
    """Trigger checkpoint saves at exact epoch fractions (0.5, 0.75, 1.0, 1.25) + save processor."""

    def __init__(self, processor: AutoProcessor, target_steps: set[int]) -> None:
        self.processor = processor
        self.target_steps = target_steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.target_steps:
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if ckpt_dir.exists():
            self.processor.save_pretrained(ckpt_dir)


def load_v3_model_and_processor(config: dict[str, Any]) -> tuple[Any, AutoProcessor]:
    """Load Qwen2.5-VL-3B-Instruct in 4-bit NF4 float16 with explicit pixel caps."""
    mcfg = config["model"]
    lcfg = config["lora"]
    model_id = mcfg["model_id"]

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.float16,
        attn_implementation=mcfg.get("attn_implementation", "sdpa"),
    )
    if hasattr(model, "visual"):
        for p in model.visual.parameters():
            p.requires_grad = False

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    peft_cfg = LoraConfig(
        r=int(lcfg.get("r", 16)),
        lora_alpha=int(lcfg.get("lora_alpha", 32)),
        lora_dropout=float(lcfg.get("lora_dropout", 0.1)),
        bias=str(lcfg.get("bias", "none")),
        task_type=str(lcfg.get("task_type", "CAUSAL_LM")),
        target_modules=list(lcfg["target_modules"]),
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    processor = AutoProcessor.from_pretrained(model_id)
    configure_processor_pixels(
        processor,
        shortest_edge=int(mcfg.get("shortest_edge", 100352)),
        longest_edge=int(mcfg.get("longest_edge", 200704)),
    )
    return model, processor


def main() -> None:
    parser = argparse.ArgumentParser(description="EVI-VLA v3 Field-Weighted QLoRA Trainer")
    parser.add_argument("--config", type=str, default="experiments/v3/configs/train_v3.yaml")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--train_jsonl", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    pcfg = cfg["paths"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]
    data_dir = Path(args.data_dir or pcfg["data_dir"])
    train_jsonl = Path(args.train_jsonl or pcfg["train_jsonl"])
    output_dir = Path(args.output_dir or pcfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    resize_wh = (int(mcfg.get("resize_width", 448)), int(mcfg.get("resize_height", 252)))
    train_dataset = V3MultitaskDataset(train_jsonl, data_dir, resize_wh=resize_wh)
    print(f"Loaded v3 train={len(train_dataset)} samples from {train_jsonl}")

    model, processor = load_v3_model_and_processor(cfg)
    collator = V3WeightedCollator(processor, field_weights=cfg["loss_weights"])

    if args.dry_run:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model.train()
        batch = collator([train_dataset[0]])
        batch = {k: v.to(model.device) for k, v in batch.items()}
        outputs = model(**{k: v for k, v in batch.items() if k != "loss_weights"})
        # Use trainer's compute_loss directly
        trainer_tmp = FieldWeightedSFTTrainer(model=model)
        loss = trainer_tmp.compute_loss(model, batch)
        loss.backward()
        peak = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        print(f"[DRY RUN] Weighted Loss={loss.item():.4f} | Peak VRAM={peak:.3f} GB")
        return

    grad_accum = int(tcfg.get("gradient_accumulation_steps", 8))
    steps_per_epoch = math.ceil(len(train_dataset) / grad_accum)
    save_fractions = tcfg.get("save_fractions", [0.5, 0.75, 1.0, 1.25])
    target_steps = {max(1, int(round(frac * steps_per_epoch))) for frac in save_fractions}
    print(f"Steps/epoch={steps_per_epoch} | Target save steps={sorted(target_steps)}")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(tcfg.get("num_train_epochs", 1.25)),
        per_device_train_batch_size=int(tcfg.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(tcfg.get("learning_rate", 3.0e-5)),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
        lr_scheduler_type=str(tcfg.get("lr_scheduler_type", "cosine")),
        warmup_steps=float(tcfg.get("warmup_steps", 0.05)),
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=int(tcfg.get("logging_steps", 10)),
        save_strategy="no",
        eval_strategy="no",
        load_best_model_at_end=False,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        report_to="none",
        seed=seed,
    )

    trainer = FieldWeightedSFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        callbacks=[SubEpochSaveCallback(processor, target_steps)],
    )

    resume_ckpt = args.resume_from_checkpoint
    if resume_ckpt and resume_ckpt.lower() == "auto":
        ckpts = sorted(
            output_dir.glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        resume_ckpt = str(ckpts[-1]) if ckpts else None

    trainer.train(resume_from_checkpoint=resume_ckpt)
    final_dir = output_dir / "final_adapter"
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    print(f"Training complete. Saved final adapter & processor to {final_dir}")


if __name__ == "__main__":
    main()
