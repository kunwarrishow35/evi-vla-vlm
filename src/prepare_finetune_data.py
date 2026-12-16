"""Package SynWTS into 448x252 JPEG frames + Qwen2.5-VL JSONL for Google Colab QLoRA training."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Literal

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_parser import SynWTSParser, load_config
from src.inference_zeroshot import JSON_SYSTEM_PROMPT, build_user_prompt
from src.schema import (
    CameraViewEvidence,
    EvidenceObject,
    PhaseEvidence,
    QualityMetrics,
    SharedEvidenceRecord,
)


def _scale_bbox(
    bbox: list[float], src_w: int = 1920, src_h: int = 1080, dst_w: int = 448, dst_h: int = 252
) -> list[float]:
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    return [
        round(bbox[0] * sx, 1),
        round(bbox[1] * sy, 1),
        round(bbox[2] * sx, 1),
        round(bbox[3] * sy, 1),
    ]


def _pick_phase_objects(
    cam: CameraViewEvidence,
    resize_wh: tuple[int, int],
) -> list[EvidenceObject]:
    """Pick bounding boxes closest to the midpoint sampled frame, scaled to resize_wh."""
    if not cam.sampled_frame_indices:
        return []
    mid_idx = cam.sampled_frame_indices[len(cam.sampled_frame_indices) // 2]
    dst_w, dst_h = resize_wh
    objects: list[EvidenceObject] = []

    for cat, bbox_list in (
        ("pedestrian", cam.pedestrian_bboxes),
        ("vehicle", cam.vehicle_bboxes),
    ):
        if not bbox_list:
            continue
        nearest = min(bbox_list, key=lambda b: abs(b.image_id - mid_idx))
        if abs(nearest.image_id - mid_idx) <= 15:
            objects.append(
                EvidenceObject(
                    track_id=-1,
                    **{"class": cat},
                    bbox=_scale_bbox(nearest.bbox, dst_w=dst_w, dst_h=dst_h),
                )
            )
    return objects


def _build_grounded_record(
    scenario_id: str,
    phase: PhaseEvidence,
    cam: CameraViewEvidence,
    resize_wh: tuple[int, int],
) -> SharedEvidenceRecord:
    """Build a validated SharedEvidenceRecord with negative/not_visible handling."""
    incident_id = f"{scenario_id}_phase_{phase.phase_id}"
    has_ped = len(cam.pedestrian_bboxes) > 0
    has_veh = len(cam.vehicle_bboxes) > 0

    ped_cap = (phase.caption_pedestrian or "").strip()
    veh_cap = (phase.caption_vehicle or "").strip()
    combined_cap = " ".join(part for part in (ped_cap, veh_cap) if part)

    if not has_ped and not has_veh:
        # Occluded / out-of-frame camera view -> negative not_visible example
        incident_type = "no_incident" if phase.phase_id == "0" else "pedestrian_vehicle_conflict"
        stance = "not_visible"
        observation = (
            f"Neither the pedestrian nor the vehicle is visible in camera {cam.camera_id} "
            f"during {phase.phase_name} ({phase.start_time:.2f}s-{phase.end_time:.2f}s)."
        )
        confidence = 0.25
        occlusion = 0.85
        sensor_status = "ok"
    elif phase.phase_id == "0":
        # Pre-recognition baseline -> negative no_incident / contradicts example
        incident_type = "no_incident"
        stance = "contradicts"
        observation = (
            combined_cap
            or f"Normal pre-recognition traffic flow in camera {cam.camera_id}; no conflict observed."
        )
        confidence = 0.85
        occlusion = 0.1 if has_ped else 0.4
        sensor_status = "ok"
    elif not has_ped and cam.view == "overhead_view":
        # Overhead camera where pedestrian is occluded/absent
        incident_type = "pedestrian_vehicle_conflict"
        stance = "not_visible"
        observation = (
            f"Pedestrian is not visible in overhead camera {cam.camera_id} during "
            f"{phase.phase_name}; insufficient visual evidence to confirm conflict."
        )
        confidence = 0.35
        occlusion = 0.75
        sensor_status = "ok"
    else:
        # Active safety-critical phase (recognition, judgment, action, avoidance)
        lower_cap = combined_cap.lower()
        if "collid" in lower_cap or "collision" in lower_cap:
            incident_type = "collision"
        elif "avoid" in lower_cap or "braking" in lower_cap or "swerv" in lower_cap:
            incident_type = "near_miss"
        else:
            incident_type = "pedestrian_vehicle_conflict"
        stance = "supports"
        observation = combined_cap or f"Pedestrian-vehicle conflict observed in {phase.phase_name}."
        confidence = 0.9
        occlusion = 0.1
        sensor_status = "ok"

    objects = _pick_phase_objects(cam, resize_wh=resize_wh)
    return SharedEvidenceRecord(
        incident_id=incident_id,
        dataset="synwts",
        camera_id=cam.camera_id,
        t_start=phase.start_time,
        t_end=phase.end_time,
        incident_type=incident_type,
        observation=observation,
        stance=stance,
        objects=objects,
        confidence=confidence,
        quality=QualityMetrics(blur=0.05, occlusion=occlusion),
        sensor_status=sensor_status,
        model="qwen2.5-vl-3b-instruct",
    )


def _extract_and_save_camera_frames(
    video_path: Path,
    frame_requests: list[tuple[list[int], Path]],
    resize_wh: tuple[int, int],
    jpeg_quality: int,
) -> None:
    """Open a video once and extract all requested frames in a single sequential pass."""
    targets_by_idx: dict[int, list[Path]] = {}
    for indices, out_dir in frame_requests:
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, frame_idx in enumerate(indices):
            out_file = out_dir / f"frame_{i}.jpg"
            if not out_file.exists():
                targets_by_idx.setdefault(frame_idx, []).append(out_file)

    if not targets_by_idx:
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        max_idx = max(targets_by_idx.keys())
        frame_pos = 0
        while frame_pos <= max_idx:
            ok = cap.grab()
            if not ok:
                break
            if frame_pos in targets_by_idx:
                ok_ret, frame_bgr = cap.retrieve()
                if ok_ret and frame_bgr is not None:
                    resized = cv2.resize(
                        frame_bgr, resize_wh, interpolation=cv2.INTER_AREA
                    )
                    for out_file in targets_by_idx[frame_pos]:
                        cv2.imwrite(
                            str(out_file),
                            resized,
                            [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
                        )
            frame_pos += 1
    finally:
        cap.release()


def package_split(
    parser: SynWTSParser,
    split: Literal["train", "val"],
    pack_dir: Path,
    resize_wh: tuple[int, int],
    jpeg_quality: int,
    max_scenarios: int | None = None,
) -> dict[str, int]:
    """Extract frames and build JSONL samples for one official SynWTS split."""
    scenarios = parser.list_scenarios(split)
    if max_scenarios is not None:
        scenarios = scenarios[:max_scenarios]

    jsonl_path = pack_dir / f"{split}.jsonl"
    counts = {"total": 0, "supports": 0, "contradicts": 0, "not_visible": 0}

    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for idx, sc_id in enumerate(scenarios, start=1):
            record = parser.parse_scenario(sc_id, split=split)

            # Group frame extraction requests by video_path so each MP4 is opened once
            requests_by_video: dict[Path, list[tuple[list[int], Path]]] = {}
            for phase in record.phases:
                for cam in phase.camera_views:
                    rel_dir = (
                        Path("frames")
                        / split
                        / sc_id
                        / f"phase_{phase.phase_id}"
                        / cam.camera_id
                    )
                    requests_by_video.setdefault(Path(cam.video_path), []).append(
                        (cam.sampled_frame_indices, pack_dir / rel_dir)
                    )

            for vpath, reqs in requests_by_video.items():
                _extract_and_save_camera_frames(
                    vpath, reqs, resize_wh=resize_wh, jpeg_quality=jpeg_quality
                )

            # Write multimodal chat JSONL entries
            for phase in record.phases:
                for cam in phase.camera_views:
                    rel_frames = [
                        (
                            Path("frames")
                            / split
                            / sc_id
                            / f"phase_{phase.phase_id}"
                            / cam.camera_id
                            / f"frame_{i}.jpg"
                        ).as_posix()
                        for i in range(len(cam.sampled_frame_indices))
                    ]
                    target_record = _build_grounded_record(
                        sc_id, phase, cam, resize_wh=resize_wh
                    )
                    user_prompt = build_user_prompt(
                        mode="json",
                        incident_id=target_record.incident_id,
                        camera_id=cam.camera_id,
                        view=cam.view,
                        phase_name=phase.phase_name,
                        t_start=phase.start_time,
                        t_end=phase.end_time,
                    )
                    sample = {
                        "scenario_id": sc_id,
                        "split": split,
                        "phase_id": phase.phase_id,
                        "camera_id": cam.camera_id,
                        "view": cam.view,
                        "frames": rel_frames,
                        "messages": [
                            {"role": "system", "content": JSON_SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "video", "video": rel_frames},
                                    {"type": "text", "text": user_prompt},
                                ],
                            },
                            {
                                "role": "assistant",
                                "content": target_record.model_dump_json(by_alias=True),
                            },
                        ],
                    }
                    jf.write(json.dumps(sample) + "\n")
                    counts["total"] += 1
                    counts[target_record.stance] += 1

            if idx % 10 == 0 or idx == len(scenarios):
                print(f"[{split}] Packaged {idx}/{len(scenarios)} scenarios ({counts['total']} clips)")

    return counts


def zip_colab_pack(pack_dir: Path, zip_path: Path) -> None:
    """Compress `pack_dir` into `zip_path`."""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for file_path in sorted(pack_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(pack_dir).as_posix())


def main() -> None:
    arg_parser = argparse.ArgumentParser(
        description="Package SynWTS frames and JSONL for Google Colab QLoRA training"
    )
    arg_parser.add_argument("--config", type=str, default="configs/config.yaml")
    arg_parser.add_argument("--pack_dir", type=str, default="data/colab_pack")
    arg_parser.add_argument("--zip_path", type=str, default="synwts_colab_pack.zip")
    arg_parser.add_argument("--jpeg_quality", type=int, default=85)
    arg_parser.add_argument(
        "--max_scenarios",
        type=int,
        default=None,
        help="Optional cap per split for debugging",
    )
    args = arg_parser.parse_args()

    cfg = load_config(args.config)
    resize_wh = (
        int(cfg["model"].get("resize_width", 448)),
        int(cfg["model"].get("resize_height", 252)),
    )

    parser = SynWTSParser(args.config)
    pack_dir = Path(args.pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    train_counts = package_split(
        parser, "train", pack_dir, resize_wh, args.jpeg_quality, args.max_scenarios
    )
    val_counts = package_split(
        parser, "val", pack_dir, resize_wh, args.jpeg_quality, args.max_scenarios
    )

    zip_path = Path(args.zip_path)
    print(f"Creating {zip_path} from {pack_dir}...")
    zip_colab_pack(pack_dir, zip_path)
    size_mb = zip_path.stat().st_size / (1024 * 1024)

    print("\n=== Packaging Complete ===")
    print(f"Zip file: {zip_path} ({size_mb:.2f} MB)")
    print(f"Train samples: {train_counts}")
    print(f"Val samples:   {val_counts}")


if __name__ == "__main__":
    main()
