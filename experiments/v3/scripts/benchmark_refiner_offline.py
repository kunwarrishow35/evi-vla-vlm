"""Offline CPU proof gate: benchmark SemanticRefiner on v2_ep1_ckpt205.jsonl via src/evaluate.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import evaluate_run, load_ground_truth, render_markdown
from experiments.v3.src.semantic_refiner import SemanticRefiner


def main() -> None:
    raw_pred_path = PROJECT_ROOT / "experiments/v2/results/v2_ep1_ckpt205.jsonl"
    train_jsonl = PROJECT_ROOT / "data/colab_pack/train.jsonl"
    val_jsonl = PROJECT_ROOT / "data/colab_pack/val.jsonl"

    raw_payload = json.loads(raw_pred_path.read_text(encoding="utf-8"))
    refiner = SemanticRefiner().fit_from_jsonl(train_jsonl)
    refined_results = refiner.refine_records(raw_payload["results"])

    refined_path = V3_ROOT / "results/v2_ep1_refined_offline.json"
    refined_path.parent.mkdir(parents=True, exist_ok=True)
    refined_payload = dict(raw_payload)
    refined_payload["results"] = refined_results
    refined_path.write_text(json.dumps(refined_payload, indent=2), encoding="utf-8")

    gt_map, has_vqa = load_ground_truth(val_jsonl)
    raw_sum, _, _ = evaluate_run("v2_ep1_raw", raw_pred_path, gt_map, has_vqa)
    ref_sum, _, _ = evaluate_run("v2_ep1_refined", refined_path, gt_map, has_vqa)

    md = render_markdown([raw_sum, ref_sum])
    (V3_ROOT / "results/offline_refiner_benchmark.md").write_text(md, encoding="utf-8")
    (V3_ROOT / "results/offline_refiner_benchmark.json").write_text(
        json.dumps({"runs": [raw_sum, ref_sum]}, indent=2), encoding="utf-8"
    )
    print(md)


if __name__ == "__main__":
    main()
