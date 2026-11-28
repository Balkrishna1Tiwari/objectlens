"""Configuration.

Two models, two jobs. The detector finds *where* things are; CLIP decides *what*
they match. Keeping them separate is the whole point of the design - see
README - so they are configured separately too.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "data" / "images"
INDEX = ROOT / "data" / "index"
WEIGHTS = ROOT / "weights"


@dataclass(frozen=True)
class Settings:
    detector_weights: str
    segmenter_weights: str
    onnx_path: Path
    clip_model: str
    backend: str          # "torch" or "onnx"
    image_size: int
    conf_threshold: float
    iou_threshold: float
    max_detections: int
    crop_padding: float   # fraction of box size added as context
    min_crop_pixels: int
    device: str

    @property
    def use_onnx(self) -> bool:
        return self.backend == "onnx"


def load_settings() -> Settings:
    return Settings(
        detector_weights=os.getenv("DETECTOR_WEIGHTS", "yolo11n.pt"),
        segmenter_weights=os.getenv("SEGMENTER_WEIGHTS", "yolo11n-seg.pt"),
        onnx_path=WEIGHTS / os.getenv("ONNX_NAME", "yolo11n.onnx"),
        clip_model=os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32"),
        backend=os.getenv("DETECT_BACKEND", "torch"),
        image_size=int(os.getenv("IMAGE_SIZE", "640")),
        conf_threshold=float(os.getenv("CONF_THRESHOLD", "0.25")),
        iou_threshold=float(os.getenv("IOU_THRESHOLD", "0.45")),
        max_detections=int(os.getenv("MAX_DETECTIONS", "60")),
        # A tight crop strips the context CLIP needs: a cropped bag with no
        # person around it stops matching "person carrying a bag". 12% back
        # measurably helps retrieval without pulling in neighbouring objects.
        crop_padding=float(os.getenv("CROP_PADDING", "0.12")),
        min_crop_pixels=int(os.getenv("MIN_CROP_PIXELS", "24")),
        device=os.getenv("DEVICE", "cpu"),
    )


SETTINGS = load_settings()
