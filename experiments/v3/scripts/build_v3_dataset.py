"""Build v3 multitask dataset: balanced JSON rows + ~500 VQA rows + 40% track dropout."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_parser import load_config
from experiments.v3.src.visual_evidence import summarize_tracks_from_bboxes


def main() -> None:
    cfg = load_config(V3_ROOT / "configs/train_v3.yaml")
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)

    data_dir = PROJECT_ROOT / cfg["paths"]["data_dir"]
    raw_train = PROJECT_ROOT / cfg["paths"]["raw_train_jsonl"]
    val_jsonl = PROJECT_ROOT / cfg["paths"]["val_jsonl"]
    bbox_root = PROJECT_ROOT / cfg["paths"]["bbox_dir"]
    out_jsonl = PROJECT_ROOT / cfg["paths"]["train_jsonl"]
    track_dropout_prob = float(cfg["data"].get("track_dropout_prob", 0.40))
    vqa_target = int(cfg["data"].get("vqa_aux_count", 500))

    raw_rows = [json.loads(l) for l in raw_train.read_text(encoding="utf-8").splitlines() if l.strip()]
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for s in raw_rows:
        if not all((data_dir / rel).is_file() for rel in s["frames"]):
            continue
        g = json.loads(s["messages"][-1]["content"])
        buckets[(g["stance"], g["incident_type"])].append(s)

    # Downsample majority ('supports', 'pedestrian_vehicle_conflict') to 360 round-robin
    by_sc = defaultdict(list)
    for s in buckets[("supports", "pedestrian_vehicle_conflict")]:
        by_sc[s["scenario_id"]].append(s)
    sc_keys = sorted(by_sc.keys())
    rng.shuffle(sc_keys)
    for sc in sc_keys:
        rng.shuffle(by_sc[sc])
    conflict_360 = []
    idx = 0
    while len(conflict_360) < 360:
        added = False
        for sc in sc_keys:
            if idx < len(by_sc[sc]):
                conflict_360.append(by_sc[sc][idx])
                added = True
                if len(conflict_360) == 360:
                    break
        if not added:
            break
        idx += 1

    # Balanced JSON rows (~1,460 rows; no over-upsampling of not_visible)
    json_pool = (
        conflict_360
        + buckets[("contradicts", "no_incident")]
        + buckets[("supports", "collision")]
        + buckets[("not_visible", "pedestrian_vehicle_conflict")]
        + buckets[("not_visible", "no_incident")] * 2
        + buckets[("supports", "near_miss")] * 3
    )

    final_rows: list[dict] = []
    dropped_tracks = 0
    joint_counts = Counter()

    for s in json_pool:
        s_copy = json.loads(json.dumps(s))
        g = json.loads(s_copy["messages"][-1]["content"])
        joint_counts[(g["stance"], g["incident_type"])] += 1

        use_dropout = rng.random() < track_dropout_prob
        if use_dropout:
            track_txt = "tracks_unavailable"
            dropped_tracks += 1
        else:
            track_txt = summarize_tracks_from_bboxes(
                bbox_root, "train", s_copy["scenario_id"], s_copy["view"], s_copy["camera_id"], s_copy["phase_id"]
            )

        # Inject StateBridge track summary into user prompt text
        for item in s_copy["messages"][1]["content"]:
            if item.get("type") == "text":
                item["text"] = f"{item['text']}\nTrack summary: {track_txt}"
                break
        s_copy["task_type"] = "json"
        s_copy["track_dropped"] = use_dropout
        final_rows.append(s_copy)

    # Add ~500 stratified auxiliary VQA rows (uniform token weight 1.0 in trainer)
    vqa_by_bucket = defaultdict(list)
    for row in final_rows:
        g = json.loads(row["messages"][-1]["content"])
        vqa_by_bucket[(g["stance"], g["incident_type"])].append(row)

    vqa_rows: list[dict] = []
    bkeys = sorted(vqa_by_bucket.keys())
    for bk in bkeys:
        rng.shuffle(vqa_by_bucket[bk])
    idx = 0
    while len(vqa_rows) < vqa_target:
        added = False
        for bk in bkeys:
            if idx < len(vqa_by_bucket[bk]):
                base = json.loads(json.dumps(vqa_by_bucket[bk][idx]))
                g = json.loads(base["messages"][-1]["content"])
                base["task_type"] = "vqa_aux"
                base["messages"] = [
                    {
                        "role": "system",
                        "content": "Answer with ONLY stance=<stance> | incident_type=<incident_type>.",
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": base["frames"]},
                            {
                                "type": "text",
                                "text": (
                                    f"Camera: {base['camera_id']} ({base['view']}) | "
                                    f"Time: {g['t_start']:.2f}s-{g['t_end']:.2f}s\n"
                                    "Classify stance and incident_type."
                                ),
                            },
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": f"stance={g['stance']} | incident_type={g['incident_type']}",
                    },
                ]
                vqa_rows.append(base)
                added = True
                if len(vqa_rows) == vqa_target:
                    break
        if not added:
            break
        idx += 1

    all_out = final_rows + vqa_rows
    rng.shuffle(all_out)
    out_jsonl.write_text("\n".join(json.dumps(r) for r in all_out) + "\n", encoding="utf-8")

    # Zero-leakage assertion against val.jsonl
    val_scenarios = {json.loads(l)["scenario_id"] for l in val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
    train_scenarios = {r["scenario_id"] for r in all_out}
    overlap = train_scenarios & val_scenarios
    assert len(overlap) == 0, f"Leakage detected: {overlap}"

    print(f"Built {out_jsonl.relative_to(PROJECT_ROOT).as_posix()}: total={len(all_out)} (json={len(final_rows)}, vqa_aux={len(vqa_rows)})")
    print(f"Joint JSON counts: {dict(sorted(joint_counts.items()))}")
    print(f"Track-summary dropout: {dropped_tracks}/{len(final_rows)} ({dropped_tracks*100/len(final_rows):.1f}%)")
    print(f"Zero-leakage assertion PASSED (scenario overlap with val.jsonl = {len(overlap)}).")

    # Export lightweight precomputed val_track_summaries.json so Colab doesn't need 2.5 GB data/synwts/
    val_rows = [json.loads(l) for l in val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_tracks: dict[str, str] = {}
    available_tracks = 0
    for s in val_rows:
        g = json.loads(s["messages"][-1]["content"])
        clip_key = f"{g['incident_id']}|{s['camera_id']}"
        summary = summarize_tracks_from_bboxes(
            bbox_root, "val", s["scenario_id"], s["view"], s["camera_id"], s["phase_id"]
        )
        val_tracks[clip_key] = summary
        if summary != "tracks_unavailable":
            available_tracks += 1

    val_tracks_path = PROJECT_ROOT / cfg["paths"].get(
        "val_track_summaries", "data/colab_pack/val_track_summaries.json"
    )
    val_tracks_path.write_text(json.dumps(val_tracks, indent=2), encoding="utf-8")
    size_kb = val_tracks_path.stat().st_size / 1024
    print(
        f"Exported {val_tracks_path.relative_to(PROJECT_ROOT).as_posix()}: "
        f"{len(val_tracks)} entries ({available_tracks} with tracks, {size_kb:.1f} KB)"
    )


if __name__ == "__main__":
    main()
