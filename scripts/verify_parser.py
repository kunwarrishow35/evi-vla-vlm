"""Verification script for SynWTS data parser on 2 sample scenarios."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_parser import SynWTSParser, split_scenarios


def main() -> None:
    parser = SynWTSParser(PROJECT_ROOT / "configs" / "config.yaml")

    train_scenarios = parser.list_scenarios("train")
    val_scenarios = parser.list_scenarios("val")
    print(f"Discovered scenarios -> train: {len(train_scenarios)}, val: {len(val_scenarios)}")

    # Verify scenario-level splitting (never by frame)
    sub_train, sub_val = split_scenarios(
        train_scenarios,
        val_ratio=parser.config["data"]["val_ratio"],
        seed=parser.config["seed"],
    )
    assert set(sub_train).isdisjoint(set(sub_val)), "Scenario leakage detected!"
    print(
        f"Scenario-level split check passed: {len(sub_train)} train / {len(sub_val)} val (0 overlap)"
    )

    sample_scenarios = train_scenarios[:2]
    print(f"\nVerifying 2 sample scenarios: {sample_scenarios}\n")

    for sc_id in sample_scenarios:
        record = parser.parse_scenario(sc_id, split="train")
        frames_map = parser.load_scenario_frames(record)

        print(f"=== Scenario: {record.scenario_id} (dataset_id={record.dataset_id}) ===")
        print(f"  Phases parsed: {len(record.phases)}")
        for phase in record.phases:
            vqa_counts = {v: len(qs) for v, qs in phase.vqa_pairs.items()}
            print(
                f"  Phase {phase.phase_id} ({phase.phase_name}): "
                f"[{phase.start_time:.3f}s - {phase.end_time:.3f}s], "
                f"cameras={len(phase.camera_views)}, vqa={vqa_counts}"
            )
            for cam in phase.camera_views:
                loaded_frames = frames_map[phase.phase_id][cam.camera_id]
                assert len(loaded_frames) == parser.frames_per_phase, (
                    f"Expected {parser.frames_per_phase} frames, got {len(loaded_frames)}"
                )
                h, w, c = loaded_frames[0].shape
                print(
                    f"    - {cam.view}/{cam.camera_id}: "
                    f"{len(loaded_frames)} frames @ {w}x{h}x{c}, "
                    f"indices={cam.sampled_frame_indices}, "
                    f"ped_bboxes={len(cam.pedestrian_bboxes)}, "
                    f"veh_bboxes={len(cam.vehicle_bboxes)}"
                )

    # Print one compact sample JSON (first phase of first scenario, truncated bboxes)
    first_record = parser.parse_scenario(sample_scenarios[0], split="train")
    sample_dict = first_record.model_dump()
    # Keep only first phase and first 2 bboxes/vqa for readable display
    sample_dict["phases"] = sample_dict["phases"][:1]
    p0 = sample_dict["phases"][0]
    for view_name in list(p0["vqa_pairs"].keys()):
        p0["vqa_pairs"][view_name] = p0["vqa_pairs"][view_name][:2]
    for cam in p0["camera_views"]:
        cam["pedestrian_bboxes"] = cam["pedestrian_bboxes"][:2]
        cam["vehicle_bboxes"] = cam["vehicle_bboxes"][:2]

    print("\n=== Sample Parsed EvidenceRecord JSON (Phase 0 preview) ===")
    print(json.dumps(sample_dict, indent=2))


if __name__ == "__main__":
    main()
