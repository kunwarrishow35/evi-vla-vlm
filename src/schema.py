"""Pydantic schema for the shared EVI-VLA Evidence Record JSON."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

PhaseName = Literal[
    "pre_recognition",
    "recognition",
    "judgment",
    "action",
    "avoidance",
]

ViewName = Literal["overhead_view", "vehicle_view"]


class BoundingBoxRecord(BaseModel):
    """Single object bounding box annotation for a video frame."""

    image_id: int = Field(..., description="0-based frame index in the video")
    bbox: list[float] = Field(
        ..., min_length=4, max_length=4, description="[x, y, width, height] in pixels"
    )
    category: Literal["pedestrian", "vehicle"]
    phase_number: str = Field(..., description="Phase ID '0' through '4'")
    auto_generated: bool = False


class VQARecord(BaseModel):
    """Multiple-choice Visual Question Answering item."""

    question: str
    options: dict[str, str] = Field(
        ..., description="Mapping from option key ('a', 'b', 'c', 'd') to text"
    )
    correct: str = Field(..., description="Correct option key")


class CameraViewEvidence(BaseModel):
    """Frame sampling and bounding-box evidence for one camera view in a phase."""

    view: ViewName
    camera_id: str = Field(
        ..., description="Camera identifier (e.g. '192.168.0.11_1' or 'vehicle_view')"
    )
    video_path: str
    fps: float
    total_frames: int
    sampled_frame_indices: list[int] = Field(
        ..., description="Uniformly sampled frame indices for this phase"
    )
    sampled_timestamps_sec: list[float] = Field(
        ..., description="Timestamps (seconds) corresponding to sampled frames"
    )
    pedestrian_bboxes: list[BoundingBoxRecord] = Field(default_factory=list)
    vehicle_bboxes: list[BoundingBoxRecord] = Field(default_factory=list)


class PhaseEvidence(BaseModel):
    """Structured evidence for one safety-critical temporal phase."""

    phase_id: str = Field(..., description="Numeric phase ID ('0' to '4')")
    phase_name: PhaseName
    start_time: float = Field(..., description="Phase start timestamp in seconds")
    end_time: float = Field(..., description="Phase end timestamp in seconds")
    caption_pedestrian: Optional[str] = None
    caption_vehicle: Optional[str] = None
    vqa_pairs: dict[ViewName, list[VQARecord]] = Field(
        default_factory=dict,
        description="VQA questions grouped by camera view",
    )
    camera_views: list[CameraViewEvidence] = Field(default_factory=list)


class EvidenceRecord(BaseModel):
    """Top-level shared EVI-VLA Evidence Record for a single scenario."""

    scenario_id: str
    split: Literal["train", "val", "test"]
    dataset_id: Optional[int] = None
    frames_per_phase: int = 8
    phases: list[PhaseEvidence] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


StanceType = Literal["supports", "contradicts", "not_visible"]
SensorStatusType = Literal["ok", "degraded", "missing"]


class EvidenceObject(BaseModel):
    """Detected object entry in a SharedEvidenceRecord."""

    model_config = ConfigDict(populate_by_name=True)

    track_id: int = -1
    object_class: str = Field(..., alias="class")
    bbox: list[float] = Field(
        ..., min_length=4, max_length=4, description="[x, y, width, height]"
    )


class QualityMetrics(BaseModel):
    """Visual quality scores in [0.0, 1.0]."""

    blur: float = Field(..., ge=0.0, le=1.0)
    occlusion: float = Field(..., ge=0.0, le=1.0)


class SharedEvidenceRecord(BaseModel):
    """Shared EVI-VLA team integration JSON schema for single-camera evidence."""

    incident_id: str
    dataset: Literal["synwts"] = "synwts"
    camera_id: str
    t_start: float
    t_end: float
    incident_type: str
    observation: str
    stance: StanceType
    objects: list[EvidenceObject] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    quality: QualityMetrics
    sensor_status: SensorStatusType
    model: str = "qwen2.5-vl-3b-instruct"
