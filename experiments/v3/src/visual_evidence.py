"""Visual evidence preparation: explicit pixel caps & StateBridge normalized track summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

DEFAULT_SHORTEST_EDGE = 100352  # 128 * 28 * 28
DEFAULT_LONGEST_EDGE = 200704   # 256 * 28 * 28


def configure_processor_pixels(
    processor: Any,
    shortest_edge: int = DEFAULT_SHORTEST_EDGE,
    longest_edge: int = DEFAULT_LONGEST_EDGE,
) -> Any:
    """Explicitly enforce processor.image_processor.size bounds for T4 VRAM safety."""
    img_proc = getattr(processor, "image_processor", processor)
    img_proc.size = {
        "shortest_edge": int(shortest_edge),
        "longest_edge": int(longest_edge),
    }
    if hasattr(img_proc, "min_pixels"):
        img_proc.min_pixels = int(shortest_edge)
    if hasattr(img_proc, "max_pixels"):
        img_proc.max_pixels = int(longest_edge)
    return processor


def load_and_cap_frames(
    frame_paths: list[Path],
    resize_wh: tuple[int, int] = (448, 252),
    cap_pixels_per_frame: bool = True,
) -> list[Image.Image]:
    """Load JPEG frames as RGB PIL images, optionally capping dimensions."""
    w, h = resize_wh
    frames: list[Image.Image] = []
    for p in frame_paths:
        img = Image.open(p).convert("RGB")
        if cap_pixels_per_frame and img.size != (w, h):
            img = img.resize((w, h), Image.Resampling.BILINEAR)
        frames.append(img)
    return frames


def summarize_tracks_from_bboxes(
    bbox_root: Path,
    split: str,
    scenario_id: str,
    view: str,
    camera_id: str,
    phase_id: str,
    src_wh: tuple[int, int] = (1920, 1080),
) -> str:
    """Build a compact StateBridge normalized track summary string for one clip."""
    if not bbox_root.exists():
        return "tracks_unavailable"

    src_w, src_h = src_wh
    parts: list[str] = []
    for cat in ("pedestrian", "vehicle"):
        bpath = bbox_root / cat / split / scenario_id / view / f"{scenario_id}_{camera_id}_bbox.json"
        if not bpath.is_file():
            continue
        try:
            data = json.loads(bpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        anns = [
            a for a in data.get("annotations", [])
            if str(a.get("phase_number")) == str(phase_id)
        ]
        if not anns:
            parts.append(f"{cat}:absent")
            continue
        anns.sort(key=lambda a: int(a.get("image_id", 0)))
        b0 = anns[0]["bbox"]
        b1 = anns[-1]["bbox"]
        cx0 = (b0[0] + b0[2] * 0.5) / src_w
        cy0 = (b0[1] + b0[3] * 0.5) / src_h
        cx1 = (b1[0] + b1[2] * 0.5) / src_w
        cy1 = (b1[1] + b1[3] * 0.5) / src_h
        dx = cx1 - cx0
        dy = cy1 - cy0
        parts.append(
            f"{cat}:present(n={len(anns)},start=[{cx0:.2f},{cy0:.2f}],end=[{cx1:.2f},{cy1:.2f}],disp=[{dx:+.2f},{dy:+.2f}])"
        )

    return "; ".join(parts) if parts else "tracks_unavailable"
