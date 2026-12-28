"""CPU unit tests for EVI-VLA v3 pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.v3.src.semantic_refiner import SemanticRefiner
from experiments.v3.src.visual_evidence import (
    DEFAULT_LONGEST_EDGE,
    DEFAULT_SHORTEST_EDGE,
    configure_processor_pixels,
)
from experiments.v3.src.weighted_trainer import FieldWeightedSFTTrainer, build_token_loss_weights


def test_processor_pixel_caps() -> None:
    dummy_proc = SimpleNamespace(image_processor=SimpleNamespace(size={}, min_pixels=0, max_pixels=0))
    configure_processor_pixels(dummy_proc)
    assert dummy_proc.image_processor.size == {
        "shortest_edge": DEFAULT_SHORTEST_EDGE,
        "longest_edge": DEFAULT_LONGEST_EDGE,
    }
    assert dummy_proc.image_processor.min_pixels == 100352
    assert dummy_proc.image_processor.max_pixels == 200704


def test_weighted_loss_normalization_and_vqa_uniform() -> None:
    class DummyTok:
        pad_token_id = 0

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
            # 1 char per token for deterministic span mapping
            return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}

    tok = DummyTok()
    asst = '{"stance":"supports","incident_type":"collision","objects":[],"observation":"ok"}'
    prompt_len = 5
    seq_len = prompt_len + len(asst)
    input_ids = torch.ones((1, seq_len), dtype=torch.long)

    fw = {"stance": 6.0, "incident_type": 5.0, "objects": 2.0, "observation": 1.0, "json_syntax": 0.25, "vqa_uniform": 1.0}
    w_json = build_token_loss_weights(tok, input_ids, prompt_len, asst, is_vqa_aux=False, field_weights=fw)
    assert torch.all(w_json[0, :prompt_len] == 0.0)
    assert float(w_json.max().item()) == 6.0
    assert 5.0 in w_json[0].tolist()
    assert 0.25 in w_json[0].tolist()

    w_vqa = build_token_loss_weights(tok, input_ids, prompt_len, "stance=supports", is_vqa_aux=True, field_weights=fw)
    assert torch.all(w_vqa[0, prompt_len:] == 1.0)


def test_field_weighted_trainer_compute_loss() -> None:
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy_param = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids=None, labels=None, **kwargs):
            vocab = 10
            b, s = input_ids.shape
            logits = torch.zeros((b, s, vocab), dtype=torch.float32, device=input_ids.device, requires_grad=True)
            return SimpleNamespace(logits=logits, loss=torch.tensor(1.0))

    dummy = DummyModel()
    trainer = FieldWeightedSFTTrainer(model=dummy)
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "labels": torch.tensor([[-100, 2, 3, 4]]),
        "loss_weights": torch.tensor([[0.0, 6.0, 5.0, 1.0]]),
    }
    loss = trainer.compute_loss(dummy, inputs)
    assert torch.isfinite(loss)
    assert abs(loss.item() - 2.302585) < 1e-3  # -log(1/10) normalized by weight sum


def test_viterbi_gap_safe_and_fact_lock() -> None:
    refiner = SemanticRefiner().fit_from_jsonl(PROJECT_ROOT / "data/colab_pack/train.jsonl")
    # Single-clip fallback + gap-safe multi-phase sequence (phase_0 -> phase_4)
    sample_items = [
        {
            "valid": True,
            "record": {
                "incident_id": "SC1_phase_0",
                "dataset": "synwts",
                "camera_id": "cam1",
                "t_start": 0.0,
                "t_end": 1.0,
                "incident_type": "pedestrian_vehicle_conflict",
                "observation": "A pedestrian stands still.",
                "stance": "not_visible",
                "objects": [{"track_id": -1, "class": "pedestrian", "bbox": [0, 0, 10, 10]}],
                "confidence": 0.7,
                "quality": {"blur": 0.1, "occlusion": 0.1},
                "sensor_status": "ok",
                "model": "qwen2.5-vl-3b-instruct",
            },
        },
        {
            "valid": True,
            "record": {
                "incident_id": "SC1_phase_4",
                "dataset": "synwts",
                "camera_id": "cam1",
                "t_start": 5.0,
                "t_end": 8.0,
                "incident_type": "collision",
                "observation": "Vehicle collides with pedestrian.",
                "stance": "supports",
                "objects": [{"track_id": -1, "class": "pedestrian", "bbox": [0, 0, 10, 10]}, {"track_id": -1, "class": "vehicle", "bbox": [0, 0, 20, 20]}],
                "confidence": 0.9,
                "quality": {"blur": 0.1, "occlusion": 0.1},
                "sensor_status": "ok",
                "model": "qwen2.5-vl-3b-instruct",
            },
        },
    ]
    refined = refiner.refine_records(sample_items)
    assert len(refined) == 2
    assert refined[0]["record"]["stance"] == "contradicts"
    assert refined[0]["record"]["incident_type"] == "no_incident"
    assert refined[0]["record"]["observation"] == "A pedestrian stands still."
    assert refined[1]["record"]["stance"] == "supports"
    assert refined[1]["record"]["incident_type"] == "collision"
    assert refined[1]["record"]["observation"] == "Vehicle collides with pedestrian."

    # Verify not_visible clears stray objects and keeps original observation (no boilerplate overwrite)
    nv_item = [
        {
            "valid": True,
            "stance_probs": {"not_visible": 0.999, "contradicts": 0.0005, "supports": 0.0005},
            "record": {
                "incident_id": "SC2_phase_0",
                "dataset": "synwts",
                "camera_id": "vehicle_view",
                "t_start": 0.0,
                "t_end": 1.0,
                "incident_type": "pedestrian_vehicle_conflict",
                "observation": "Neither the pedestrian nor the vehicle is visible in camera vehicle_view during phase 0 (0.00s-1.00s),",
                "stance": "not_visible",
                "objects": [{"track_id": -1, "class": "vehicle", "bbox": [0, 0, 10, 10]}],
                "confidence": 0.99,
                "quality": {"blur": 0.1, "occlusion": 0.9},
                "sensor_status": "ok",
                "model": "qwen2.5-vl-3b-instruct",
            },
        }
    ]
    nv_ref = refiner.refine_records(nv_item)[0]["record"]
    assert nv_ref["stance"] == "not_visible"
    assert nv_ref["objects"] == []
    assert nv_ref["observation"] == "Neither the pedestrian nor the vehicle is visible in camera vehicle_view during phase 0 (0.00s-1.00s)."


def test_v3_dataset_built_and_zero_leakage() -> None:
    v3_p = PROJECT_ROOT / "data/colab_pack/train_v3_multitask.jsonl"
    val_p = PROJECT_ROOT / "data/colab_pack/val.jsonl"
    if not v3_p.is_file():
        return
    tr_sc = {json.loads(l)["scenario_id"] for l in v3_p.read_text(encoding="utf-8").splitlines() if l.strip()}
    va_sc = {json.loads(l)["scenario_id"] for l in val_p.read_text(encoding="utf-8").splitlines() if l.strip()}
    assert len(tr_sc & va_sc) == 0
