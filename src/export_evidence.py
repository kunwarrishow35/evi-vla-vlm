"""Export schema-validated SharedEvidenceRecord JSONL for EVI-VLA fusion & action gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schema import SharedEvidenceRecord


def export_records(
    raw_results: list[dict[str, Any]],
    output_dir: Path,
    split: str,
    tag: str,
) -> dict[str, Any]:
    """Validate records against SharedEvidenceRecord and write JSONL + manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_out = output_dir / f"evidence_{tag}_{split}.jsonl"
    manifest_out = output_dir / f"manifest_{tag}_{split}.json"

    counts = {"total": 0, "valid": 0, "abstained_not_visible": 0, "failed_invalid": 0}
    with open(jsonl_out, "w", encoding="utf-8") as f:
        for item in raw_results:
            counts["total"] += 1
            rec = item.get("record")
            if rec is None:
                counts["failed_invalid"] += 1
                continue
            try:
                validated = SharedEvidenceRecord.model_validate(rec)
            except ValidationError:
                counts["failed_invalid"] += 1
                continue
            counts["valid"] += 1
            if validated.stance == "not_visible":
                counts["abstained_not_visible"] += 1
            f.write(validated.model_dump_json(by_alias=True) + "\n")

    manifest = {
        "tag": tag,
        "split": split,
        "jsonl_path": jsonl_out.as_posix(),
        "counts": counts,
    }
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported {counts['valid']}/{counts['total']} valid records to {jsonl_out}")
    print(f"Manifest saved to {manifest_out}: {counts}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export schema-validated EVI-VLA Evidence JSONL")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--adapter_path", type=str, default="checkpoints/checkpoint-267")
    parser.add_argument("--data_dir", type=str, default="data/colab_pack")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument(
        "--sample_strategy",
        type=str,
        default="all",
        choices=["first", "one_per_scenario", "one_per_scenario_camera", "all"],
    )
    parser.add_argument("--max_clips", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="outputs/evidence_records")
    parser.add_argument(
        "--dry_run_from_preds",
        type=str,
        default=None,
        help="Export directly from a saved prediction JSON without running GPU inference",
    )
    args = parser.parse_args()

    if args.dry_run_from_preds:
        pred_path = Path(args.dry_run_from_preds)
        payload = json.loads(pred_path.read_text(encoding="utf-8"))
        tag = pred_path.stem
        export_records(
            payload.get("results", []),
            Path(args.output_dir),
            split=payload.get("split", args.split),
            tag=tag,
        )
        return

    from src.inference_zeroshot import ZeroShotEvidenceRunner

    runner = ZeroShotEvidenceRunner(args.config, adapter_path=args.adapter_path)
    results = runner.run_clips_from_pack(
        mode="json",
        data_dir=Path(args.data_dir),
        split=args.split,
        max_clips=args.max_clips,
        sample_strategy=args.sample_strategy,
    )
    tag = Path(args.adapter_path).name if args.adapter_path else "zeroshot"
    export_records(results, Path(args.output_dir), split=args.split, tag=tag)


if __name__ == "__main__":
    main()
