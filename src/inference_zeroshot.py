"""Zero-shot baseline (B2) and Structured Evidence inference using Qwen2.5-VL-3B-Instruct."""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Literal

import cv2
import torch
from PIL import Image
from peft import PeftModel
from pydantic import ValidationError
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5_VLForConditionalGeneration,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_parser import SynWTSParser, extract_frames, load_config
from src.schema import SharedEvidenceRecord

InferenceMode = Literal["free_text", "json"]

JSON_SYSTEM_PROMPT = (
    "You are an autonomous traffic safety perception agent. "
    "Analyze the provided 8 sequential video frames from a single camera view and output "
    "ONLY a single valid JSON object matching this exact schema (no markdown, no extra text):\n"
    "{\n"
    '  "incident_id": "<scenario_id>_phase_<phase_id>",\n'
    '  "dataset": "synwts",\n'
    '  "camera_id": "<camera_id>",\n'
    '  "t_start": <float>,\n'
    '  "t_end": <float>,\n'
    '  "incident_type": "<e.g. pedestrian_vehicle_conflict | near_miss | normal_traffic | collision>",\n'
    '  "observation": "<concise factual description of pedestrian, vehicle, location, attention, and behavior>",\n'
    '  "stance": "supports | contradicts | not_visible",\n'
    '  "objects": [{"track_id": -1, "class": "pedestrian | vehicle", "bbox": [x, y, w, h]}],\n'
    '  "confidence": <float between 0.0 and 1.0>,\n'
    '  "quality": {"blur": <float 0.0-1.0>, "occlusion": <float 0.0-1.0>},\n'
    '  "sensor_status": "ok | degraded | missing",\n'
    '  "model": "qwen2.5-vl-3b-instruct"\n'
    "}\n\n"
    "CRITICAL STANCE RULE:\n"
    '- Keep "not_visible" strictly separate from "contradicts":\n'
    '  * Use "supports" when this camera view shows evidence of the pedestrian-vehicle safety event.\n'
    '  * Use "contradicts" ONLY when the scene is clearly visible and actively disproves any conflict/incident.\n'
    '  * Use "not_visible" when the pedestrian, vehicle, or key interaction is blocked, occluded, out of frame, '
    "or too distant to determine (missing evidence is NOT evidence against an incident)."
)

FREE_TEXT_SYSTEM_PROMPT = (
    "You are an autonomous traffic safety perception agent. "
    "Analyze the 8 sequential frames from this single camera view and provide a concise, "
    "factual incident description covering: (1) pedestrian location, line of sight, and behavior; "
    "(2) vehicle position, speed/maneuver, and visibility; and (3) whether a safety-critical "
    "conflict or collision is visible from this camera angle."
)


def load_vlm_and_processor(
    config: dict[str, Any],
    adapter_path: str | Path | None = None,
) -> tuple[Any, AutoProcessor]:
    """Load Qwen2.5-VL in 4-bit NF4 quantization, optionally with a LoRA adapter."""
    model_cfg = config["model"]
    model_id = model_cfg["model_id"]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=int(model_cfg.get("min_pixels", 128 * 28 * 28)),
        max_pixels=int(model_cfg.get("max_pixels", 256 * 28 * 28)),
    )
    return model, processor


def prepare_pil_frames(
    video_path: Path,
    frame_indices: list[int],
    resize_wh: tuple[int, int] = (448, 252),
) -> list[Image.Image]:
    """Extract frames and resize them before VLM tokenization to stay within 6 GB VRAM."""
    rgb_frames = extract_frames(video_path, frame_indices)
    pil_frames: list[Image.Image] = []
    w, h = resize_wh
    for frame in rgb_frames:
        resized = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        pil_frames.append(Image.fromarray(resized))
    return pil_frames


def extract_and_repair_json(raw_text: str) -> dict[str, Any]:
    """Extract JSON object from raw LLM output and repair common formatting issues."""
    text = raw_text.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    elif start != -1:
        text = text[start:] + "}"

    # Common LLM JSON repairs: trailing commas, Python literals
    text = re.sub(r",\s*([}\]])", r"\1", text)
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = re.sub(r"\bNone\b", "null", text)

    return json.loads(text)


def build_user_prompt(
    mode: InferenceMode,
    incident_id: str,
    camera_id: str,
    view: str,
    phase_name: str,
    t_start: float,
    t_end: float,
) -> str:
    """Construct user prompt for a single camera clip."""
    if mode == "free_text":
        return (
            f"Scenario/Incident: {incident_id} | Camera: {camera_id} ({view}) | "
            f"Phase: {phase_name} ({t_start:.2f}s - {t_end:.2f}s).\n"
            "Describe what is happening in these 8 frames from this camera perspective."
        )
    return (
        f"Incident ID: {incident_id}\n"
        f"Camera ID: {camera_id} (view: {view})\n"
        f"Phase: {phase_name}\n"
        f"Time window: t_start={t_start:.3f}, t_end={t_end:.3f}\n"
        "Return ONLY the valid JSON object matching SharedEvidenceRecord."
    )


SampleStrategy = Literal["first", "one_per_scenario", "one_per_scenario_camera", "all"]


def filter_pack_samples(
    samples: list[dict[str, Any]],
    strategy: SampleStrategy,
    max_clips: int,
) -> list[dict[str, Any]]:
    """Deterministically select clips from packaged JSONL samples."""
    if strategy == "first":
        return samples[:max_clips]
    if strategy == "all":
        return samples
    selected: list[dict[str, Any]] = []
    seen: set[Any] = set()
    for s in samples:
        key = s["scenario_id"] if strategy == "one_per_scenario" else (s["scenario_id"], s["camera_id"])
        if key not in seen:
            seen.add(key)
            selected.append(s)
    return selected


class ZeroShotEvidenceRunner:
    """Runs zero-shot or LoRA-adapted Qwen2.5-VL inference per camera view."""

    def __init__(
        self,
        config_path: str | Path = "configs/config.yaml",
        adapter_path: str | Path | None = None,
    ) -> None:
        self.config = load_config(config_path)
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.parser = SynWTSParser(config_path)
        self.model, self.processor = load_vlm_and_processor(
            self.config, adapter_path=self.adapter_path
        )
        model_cfg = self.config["model"]
        self.max_new_tokens = int(model_cfg.get("max_new_tokens", 512))
        self.resize_wh = (
            int(model_cfg.get("resize_width", 448)),
            int(model_cfg.get("resize_height", 252)),
        )

    def _generate(
        self,
        system_prompt: str,
        user_prompt: str,
        pil_frames: list[Image.Image],
    ) -> str:
        """Run a single forward generation pass on 8 frames."""
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": pil_frames},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        trimmed_ids = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        del inputs, generated_ids, trimmed_ids
        return output_text

    def run_clip(
        self,
        mode: InferenceMode,
        incident_id: str,
        camera_id: str,
        view: str,
        phase_name: str,
        t_start: float,
        t_end: float,
        video_path: Path,
        frame_indices: list[int],
    ) -> dict[str, Any]:
        """Run inference on a single (scenario, phase, camera) clip."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        pil_frames = prepare_pil_frames(
            video_path, frame_indices, resize_wh=self.resize_wh
        )
        user_prompt = build_user_prompt(
            mode, incident_id, camera_id, view, phase_name, t_start, t_end
        )

        if mode == "free_text":
            raw_output = self._generate(FREE_TEXT_SYSTEM_PROMPT, user_prompt, pil_frames)
            latency = time.perf_counter() - t0
            peak_vram_gb = (
                torch.cuda.max_memory_allocated() / (1024**3)
                if torch.cuda.is_available()
                else 0.0
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            return {
                "incident_id": incident_id,
                "camera_id": camera_id,
                "view": view,
                "phase_name": phase_name,
                "t_start": t_start,
                "t_end": t_end,
                "mode": "free_text",
                "output_text": raw_output,
                "latency_sec": round(latency, 3),
                "peak_vram_gb": round(peak_vram_gb, 3),
            }

        # JSON mode with automatic repair + 1 retry on validation failure
        attempts = 0
        last_error: str | None = None
        raw_output = ""
        validated: SharedEvidenceRecord | None = None

        prompt_for_attempt = user_prompt
        while attempts < 2:
            attempts += 1
            raw_output = self._generate(JSON_SYSTEM_PROMPT, prompt_for_attempt, pil_frames)
            try:
                parsed = extract_and_repair_json(raw_output)
                # Ensure required metadata fields are anchored if omitted
                parsed.setdefault("incident_id", incident_id)
                parsed.setdefault("dataset", "synwts")
                parsed.setdefault("camera_id", camera_id)
                parsed.setdefault("t_start", t_start)
                parsed.setdefault("t_end", t_end)
                parsed.setdefault("model", "qwen2.5-vl-3b-instruct")
                validated = SharedEvidenceRecord.model_validate(parsed)
                break
            except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
                last_error = str(exc)
                prompt_for_attempt = (
                    f"{user_prompt}\n\n"
                    f"Your previous output failed JSON/schema validation with error:\n{last_error}\n"
                    "Fix the formatting and return ONLY a single valid JSON object matching SharedEvidenceRecord."
                )

        latency = time.perf_counter() - t0
        peak_vram_gb = (
            torch.cuda.max_memory_allocated() / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        return {
            "incident_id": incident_id,
            "camera_id": camera_id,
            "view": view,
            "phase_name": phase_name,
            "mode": "json",
            "attempts": attempts,
            "valid": validated is not None,
            "error": None if validated is not None else last_error,
            "record": validated.model_dump(by_alias=True) if validated else None,
            "raw_output": raw_output if validated is None else None,
            "latency_sec": round(latency, 3),
            "peak_vram_gb": round(peak_vram_gb, 3),
        }

    def run_clips_from_pack(
        self,
        mode: InferenceMode,
        data_dir: Path,
        split: Literal["train", "val"] = "val",
        max_clips: int = 5,
        sample_strategy: SampleStrategy = "first",
    ) -> list[dict[str, Any]]:
        """Run selected clips from a packaged colab_pack JSONL + JPEG directory."""
        jsonl_path = data_dir / f"{split}.jsonl"
        with open(jsonl_path, "r", encoding="utf-8") as f:
            all_samples = [json.loads(line) for line in f if line.strip()]
        selected_samples = filter_pack_samples(all_samples, sample_strategy, max_clips)
        total_target = len(selected_samples)
        results: list[dict[str, Any]] = []
        for sample in selected_samples:
                pil_frames = [
                    Image.open(data_dir / rel).convert("RGB") for rel in sample["frames"]
                ]
                assistant_meta = json.loads(sample["messages"][-1]["content"])
                incident_id = assistant_meta["incident_id"]
                camera_id = sample["camera_id"]
                view = sample["view"]
                t_start = float(assistant_meta["t_start"])
                t_end = float(assistant_meta["t_end"])
                phase_name = f"phase_{sample['phase_id']}"

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                user_prompt = build_user_prompt(
                    mode, incident_id, camera_id, view, phase_name, t_start, t_end
                )
                if mode == "free_text":
                    raw_output = self._generate(
                        FREE_TEXT_SYSTEM_PROMPT, user_prompt, pil_frames
                    )
                    res: dict[str, Any] = {
                        "incident_id": incident_id,
                        "camera_id": camera_id,
                        "view": view,
                        "phase_name": phase_name,
                        "t_start": t_start,
                        "t_end": t_end,
                        "mode": "free_text",
                        "output_text": raw_output,
                    }
                else:
                    attempts = 0
                    last_error: str | None = None
                    raw_output = ""
                    validated: SharedEvidenceRecord | None = None
                    prompt_for_attempt = user_prompt
                    while attempts < 2:
                        attempts += 1
                        raw_output = self._generate(
                            JSON_SYSTEM_PROMPT, prompt_for_attempt, pil_frames
                        )
                        try:
                            parsed = extract_and_repair_json(raw_output)
                            parsed.setdefault("incident_id", incident_id)
                            parsed.setdefault("dataset", "synwts")
                            parsed.setdefault("camera_id", camera_id)
                            parsed.setdefault("t_start", t_start)
                            parsed.setdefault("t_end", t_end)
                            parsed.setdefault("model", "qwen2.5-vl-3b-instruct")
                            validated = SharedEvidenceRecord.model_validate(parsed)
                            break
                        except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
                            last_error = str(exc)
                            prompt_for_attempt = (
                                f"{user_prompt}\n\n"
                                f"Your previous output failed JSON/schema validation with error:\n{last_error}\n"
                                "Fix the formatting and return ONLY a single valid JSON object matching SharedEvidenceRecord."
                            )
                    res = {
                        "incident_id": incident_id,
                        "camera_id": camera_id,
                        "view": view,
                        "phase_name": phase_name,
                        "mode": "json",
                        "attempts": attempts,
                        "valid": validated is not None,
                        "error": None if validated is not None else last_error,
                        "record": validated.model_dump(by_alias=True) if validated else None,
                        "raw_output": raw_output if validated is None else None,
                    }
                latency = time.perf_counter() - t0
                peak_vram_gb = (
                    torch.cuda.max_memory_allocated() / (1024**3)
                    if torch.cuda.is_available()
                    else 0.0
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                res["latency_sec"] = round(latency, 3)
                res["peak_vram_gb"] = round(peak_vram_gb, 3)
                results.append(res)
                print(
                    f"[{mode}] {len(results)}/{total_target} | {incident_id} | "
                    f"{view}/{camera_id} | {res['latency_sec']:.2f}s | "
                    f"VRAM={res['peak_vram_gb']:.2f} GB"
                    + (f" | valid={res['valid']} (attempts={res['attempts']})" if mode == "json" else "")
                )
        return results

    def run_clips_from_split(
        self,
        mode: InferenceMode,
        split: Literal["train", "val"] = "val",
        max_clips: int = 5,
    ) -> list[dict[str, Any]]:
        """Iterate over official split scenarios and run up to `max_clips` camera clips."""
        scenarios = self.parser.list_scenarios(split)
        results: list[dict[str, Any]] = []

        for sc_id in scenarios:
            if len(results) >= max_clips:
                break
            record = self.parser.parse_scenario(sc_id, split=split)
            for phase in record.phases:
                if len(results) >= max_clips:
                    break
                for cam in phase.camera_views:
                    if len(results) >= max_clips:
                        break
                    incident_id = f"{record.scenario_id}_phase_{phase.phase_id}"
                    res = self.run_clip(
                        mode=mode,
                        incident_id=incident_id,
                        camera_id=cam.camera_id,
                        view=cam.view,
                        phase_name=phase.phase_name,
                        t_start=phase.start_time,
                        t_end=phase.end_time,
                        video_path=Path(cam.video_path),
                        frame_indices=cam.sampled_frame_indices,
                    )
                    results.append(res)
                    print(
                        f"[{mode}] {len(results)}/{max_clips} | {incident_id} | "
                        f"{cam.view}/{cam.camera_id} | {res['latency_sec']:.2f}s | "
                        f"VRAM={res['peak_vram_gb']:.2f} GB"
                        + (f" | valid={res['valid']} (attempts={res['attempts']})" if mode == "json" else "")
                    )
        return results


def main() -> None:
    arg_parser = argparse.ArgumentParser(
        description="Zero-shot Qwen2.5-VL-3B-Instruct inference on SynWTS"
    )
    arg_parser.add_argument(
        "--config", type=str, default="configs/config.yaml", help="Path to config.yaml"
    )
    arg_parser.add_argument(
        "--split", type=str, default="val", choices=["train", "val"], help="Official SynWTS split"
    )
    arg_parser.add_argument(
        "--mode", type=str, required=True, choices=["free_text", "json"], help="Output mode"
    )
    arg_parser.add_argument(
        "--max_clips", type=int, default=5, help="Max camera-phase clips to evaluate"
    )
    arg_parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Optional packaged colab_pack directory (uses val.jsonl + frames/ instead of raw MP4s)",
    )
    arg_parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="Optional LoRA adapter directory (e.g. checkpoints/checkpoint-267)",
    )
    arg_parser.add_argument(
        "--sample_strategy",
        type=str,
        default="first",
        choices=["first", "one_per_scenario", "one_per_scenario_camera", "all"],
        help="Clip sampling strategy on packaged datasets",
    )
    arg_parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/zeroshot_sanity",
        help="Directory to save output JSON",
    )
    arg_parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Optional explicit output JSON file path (overrides --output_dir auto-naming)",
    )
    args = arg_parser.parse_args()

    runner = ZeroShotEvidenceRunner(args.config, adapter_path=args.adapter_path)
    if args.data_dir:
        results = runner.run_clips_from_pack(
            mode=args.mode,
            data_dir=Path(args.data_dir),
            split=args.split,
            max_clips=args.max_clips,
            sample_strategy=args.sample_strategy,
        )
    else:
        results = runner.run_clips_from_split(
            mode=args.mode, split=args.split, max_clips=args.max_clips
        )

    if args.output_path:
        out_path = Path(args.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = Path(args.adapter_path).name if args.adapter_path else "zeroshot"
        out_path = out_dir / f"{tag}_{args.split}_{args.mode}.json"

    peak_vram = max((r["peak_vram_gb"] for r in results), default=0.0)
    avg_latency = (
        sum(r["latency_sec"] for r in results) / len(results) if results else 0.0
    )
    summary = {
        "split": args.split,
        "mode": args.mode,
        "model_id": runner.config["model"]["model_id"],
        "adapter_path": args.adapter_path,
        "sample_strategy": args.sample_strategy,
        "num_clips": len(results),
        "avg_latency_sec": round(avg_latency, 3),
        "max_peak_vram_gb": round(peak_vram, 3),
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nSaved {len(results)} {args.mode} results to {out_path}\n"
        f"Avg latency: {avg_latency:.2f}s/clip | Max Peak VRAM: {peak_vram:.3f} GB"
    )


if __name__ == "__main__":
    main()
