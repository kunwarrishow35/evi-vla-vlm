"""SynWTS dataset parser and scenario-level splitter for EVI-VLA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml
from sklearn.model_selection import train_test_split

from src.schema import (
    BoundingBoxRecord,
    CameraViewEvidence,
    EvidenceRecord,
    PhaseEvidence,
    PhaseName,
    VQARecord,
    ViewName,
)

PHASE_ID_TO_NAME: dict[str, PhaseName] = {
    "0": "pre_recognition",
    "1": "recognition",
    "2": "judgment",
    "3": "action",
    "4": "avoidance",
}

PHASE_LABEL_ALIASES: dict[str, str] = {
    "0": "0",
    "1": "1",
    "2": "2",
    "3": "3",
    "4": "4",
    "prerecognition": "0",
    "pre_recognition": "0",
    "pre-recognition": "0",
    "recognition": "1",
    "judgement": "2",
    "judgment": "2",
    "action": "3",
    "avoidance": "4",
}


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_phase_id(raw_label: str) -> str:
    """Map numeric or text phase labels (e.g. 'prerecognition', 'judgement') to '0'..'4'."""
    key = str(raw_label).strip().lower()
    if key not in PHASE_LABEL_ALIASES:
        raise ValueError(f"Unknown SynWTS phase label: {raw_label!r}")
    return PHASE_LABEL_ALIASES[key]


def uniform_sample_indices(
    start_frame: int, end_frame: int, num_frames: int = 8
) -> list[int]:
    """Uniformly sample `num_frames` integer indices from [start_frame, end_frame]."""
    if end_frame < start_frame:
        end_frame = start_frame
    indices = np.linspace(start_frame, end_frame, num=num_frames)
    return [int(round(idx)) for idx in indices]


def split_scenarios(
    scenario_ids: list[str],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Split scenario IDs into train/val strictly by scenario (never by frame)."""
    if len(scenario_ids) < 2:
        return scenario_ids, []
    train_ids, val_ids = train_test_split(
        sorted(scenario_ids),
        test_size=val_ratio,
        random_state=seed,
        shuffle=True,
    )
    return list(train_ids), list(val_ids)


def get_video_metadata(video_path: Path) -> tuple[float, int]:
    """Return (fps, total_frames) for an MP4 file using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return fps, total_frames
    finally:
        cap.release()


def extract_frames(video_path: Path, frame_indices: list[int]) -> list[np.ndarray]:
    """Extract RGB frames at `frame_indices` from `video_path`."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame_bgr = cap.read()
            if not ok:
                raise RuntimeError(
                    f"Failed to read frame {idx} from {video_path}"
                )
            frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


class SynWTSParser:
    """Parses SynWTS multi-view videos, captions, VQA pairs, and bounding boxes."""

    def __init__(self, config_path: str | Path = "configs/config.yaml") -> None:
        self.config = load_config(config_path)
        paths = self.config["paths"]
        self.dataset_root = Path(paths["dataset_root"])
        self.videos_dir = Path(paths["videos_dir"])
        self.annotations_dir = Path(paths["annotations_dir"])
        self.frames_per_phase: int = int(self.config["data"]["frames_per_phase"])
        self.views: list[ViewName] = list(self.config["data"]["views"])

    def list_scenarios(self, split: Literal["train", "val"] = "train") -> list[str]:
        """List all scenario IDs present in the given split."""
        split_dir = self.videos_dir / split
        if not split_dir.exists():
            return []
        return sorted(d.name for d in split_dir.iterdir() if d.is_dir())

    def _load_captions(
        self, scenario_id: str, split: str
    ) -> tuple[int | None, dict[str, dict[str, Any]]]:
        """Load caption phase dicts keyed by phase_id ('0'..'4')."""
        phases_by_id: dict[str, dict[str, Any]] = {}
        dataset_id: int | None = None

        for view in self.views:
            cap_path = (
                self.annotations_dir
                / "caption"
                / split
                / scenario_id
                / view
                / f"{scenario_id}_caption.json"
            )
            if not cap_path.exists():
                continue
            with open(cap_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if dataset_id is None and "id" in data:
                dataset_id = int(data["id"])
            for ep in data.get("event_phase", []):
                labels = ep.get("labels", [])
                if not labels:
                    continue
                pid = normalize_phase_id(labels[0])
                if pid not in phases_by_id:
                    phases_by_id[pid] = {
                        "start_time": float(ep["start_time"]),
                        "end_time": float(ep["end_time"]),
                        "caption_pedestrian": ep.get("caption_pedestrian"),
                        "caption_vehicle": ep.get("caption_vehicle"),
                    }
        return dataset_id, phases_by_id

    def _load_vqa(
        self, scenario_id: str, split: str
    ) -> dict[str, dict[ViewName, list[VQARecord]]]:
        """Load VQA records keyed by phase_id -> view."""
        vqa_by_phase: dict[str, dict[ViewName, list[VQARecord]]] = {}
        for view in self.views:
            vqa_path = (
                self.annotations_dir
                / "vqa"
                / split
                / scenario_id
                / view
                / f"{scenario_id}.json"
            )
            if not vqa_path.exists():
                continue
            with open(vqa_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            entries = raw if isinstance(raw, list) else [raw]
            for entry in entries:
                for ep in entry.get("event_phase", []):
                    labels = ep.get("labels", [])
                    if not labels:
                        continue
                    pid = normalize_phase_id(labels[0])
                    records: list[VQARecord] = []
                    for conv in ep.get("conversations", []):
                        options = {
                            k: v
                            for k, v in conv.items()
                            if k in {"a", "b", "c", "d", "e"}
                        }
                        records.append(
                            VQARecord(
                                question=conv["question"],
                                options=options,
                                correct=conv["correct"],
                            )
                        )
                    vqa_by_phase.setdefault(pid, {})[view] = records
        return vqa_by_phase

    def _load_bboxes(
        self,
        category: Literal["pedestrian", "vehicle"],
        scenario_id: str,
        split: str,
        view: ViewName,
        camera_id: str,
    ) -> dict[str, list[BoundingBoxRecord]]:
        """Load bounding boxes for one camera, grouped by phase_number ('0'..'4')."""
        bbox_dir = (
            self.annotations_dir
            / "bbox_annotated"
            / category
            / split
            / scenario_id
            / view
        )
        bbox_path = bbox_dir / f"{scenario_id}_{camera_id}_bbox.json"
        if not bbox_path.exists():
            return {}
        with open(bbox_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        grouped: dict[str, list[BoundingBoxRecord]] = {}
        for ann in data.get("annotations", []):
            pid = normalize_phase_id(ann["phase_number"])
            grouped.setdefault(pid, []).append(
                BoundingBoxRecord(
                    image_id=int(ann["image_id"]),
                    bbox=[float(x) for x in ann["bbox"]],
                    category=category,
                    phase_number=pid,
                    auto_generated=bool(ann.get("auto-generated", False)),
                )
            )
        return grouped

    def _discover_videos(
        self, scenario_id: str, split: str
    ) -> list[tuple[ViewName, str, Path]]:
        """Return list of (view, camera_id, video_path) for a scenario."""
        found: list[tuple[ViewName, str, Path]] = []
        prefix = f"{scenario_id}_"
        for view in self.views:
            view_dir = self.videos_dir / split / scenario_id / view
            if not view_dir.exists():
                continue
            for mp4_path in sorted(view_dir.glob("*.mp4")):
                stem = mp4_path.stem
                camera_id = stem[len(prefix) :] if stem.startswith(prefix) else stem
                found.append((view, camera_id, mp4_path))
        return found

    def parse_scenario(
        self, scenario_id: str, split: Literal["train", "val"] = "train"
    ) -> EvidenceRecord:
        """Parse all annotations and sample 8 frames/phase/camera for one scenario."""
        dataset_id, caption_phases = self._load_captions(scenario_id, split)
        vqa_by_phase = self._load_vqa(scenario_id, split)
        videos = self._discover_videos(scenario_id, split)

        # Precompute video metadata and bounding boxes once per camera
        video_meta: dict[Path, tuple[float, int]] = {}
        cam_ped_bboxes: dict[Path, dict[str, list[BoundingBoxRecord]]] = {}
        cam_veh_bboxes: dict[Path, dict[str, list[BoundingBoxRecord]]] = {}
        for view, camera_id, mp4_path in videos:
            video_meta[mp4_path] = get_video_metadata(mp4_path)
            cam_ped_bboxes[mp4_path] = self._load_bboxes(
                "pedestrian", scenario_id, split, view, camera_id
            )
            cam_veh_bboxes[mp4_path] = (
                self._load_bboxes("vehicle", scenario_id, split, view, camera_id)
                if view == "overhead_view"
                else {}
            )

        phases: list[PhaseEvidence] = []
        for pid in sorted(caption_phases.keys()):
            cap_info = caption_phases[pid]
            start_t = cap_info["start_time"]
            end_t = cap_info["end_time"]

            camera_views: list[CameraViewEvidence] = []
            for view, camera_id, mp4_path in videos:
                fps, total_frames = video_meta[mp4_path]
                start_f = max(0, int(round(start_t * fps)))
                end_f = min(max(total_frames - 1, 0), int(round(end_t * fps)))
                indices = uniform_sample_indices(
                    start_f, end_f, num_frames=self.frames_per_phase
                )
                timestamps = [round(idx / fps, 4) for idx in indices]

                camera_views.append(
                    CameraViewEvidence(
                        view=view,
                        camera_id=camera_id,
                        video_path=mp4_path.as_posix(),
                        fps=fps,
                        total_frames=total_frames,
                        sampled_frame_indices=indices,
                        sampled_timestamps_sec=timestamps,
                        pedestrian_bboxes=cam_ped_bboxes[mp4_path].get(pid, []),
                        vehicle_bboxes=cam_veh_bboxes[mp4_path].get(pid, []),
                    )
                )

            phases.append(
                PhaseEvidence(
                    phase_id=pid,
                    phase_name=PHASE_ID_TO_NAME[pid],
                    start_time=start_t,
                    end_time=end_t,
                    caption_pedestrian=cap_info.get("caption_pedestrian"),
                    caption_vehicle=cap_info.get("caption_vehicle"),
                    vqa_pairs=vqa_by_phase.get(pid, {}),
                    camera_views=camera_views,
                )
            )

        return EvidenceRecord(
            scenario_id=scenario_id,
            split=split,
            dataset_id=dataset_id,
            frames_per_phase=self.frames_per_phase,
            phases=phases,
            metadata={
                "num_cameras": len(videos),
                "views_present": sorted({v for v, _, _ in videos}),
            },
        )

    def load_scenario_frames(
        self, record: EvidenceRecord
    ) -> dict[str, dict[str, list[np.ndarray]]]:
        """Extract RGB frame arrays for all phases and cameras in an EvidenceRecord.

        Returns:
            Mapping of phase_id -> camera_id -> list of RGB numpy arrays (H, W, 3).
        """
        frames_by_phase: dict[str, dict[str, list[np.ndarray]]] = {}
        for phase in record.phases:
            cam_frames: dict[str, list[np.ndarray]] = {}
            for cam in phase.camera_views:
                cam_frames[cam.camera_id] = extract_frames(
                    Path(cam.video_path), cam.sampled_frame_indices
                )
            frames_by_phase[phase.phase_id] = cam_frames
        return frames_by_phase
