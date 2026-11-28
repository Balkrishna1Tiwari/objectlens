"""Region proposal.

The detector is used as a *class-agnostic region proposer*. Its 80 COCO classes
are kept as a weak prior and shown in the UI, but they are deliberately not what
search matches on - that is CLIP's job. This is what makes the system
open-vocabulary: a query like "man in a red jacket" has no COCO class, and does
not need one.

Two backends are supported, torch and ONNX Runtime, behind one interface so the
benchmark compares like with like.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SETTINGS, WEIGHTS

log = logging.getLogger(__name__)


@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in original image pixels
    score: float
    class_id: int
    class_name: str
    mask_area: int | None = None

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize preserving aspect ratio and pad to a square.

    Returned alongside the scale and padding because undoing this exactly is
    what keeps ONNX boxes on top of the same pixels as torch boxes. Getting the
    inverse wrong produces boxes that are plausibly placed and consistently
    shifted, which is the hardest kind of bug to notice.
    """
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_height, new_width = round(height * scale), round(width * scale)

    import cv2

    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - new_height) // 2
    left = (size - new_width) // 2
    canvas[top : top + new_height, left : left + new_width] = resized
    return canvas, scale, (left, top)


def undo_letterbox(boxes: np.ndarray, scale: float, pad: tuple[int, int], shape) -> np.ndarray:
    left, top = pad
    out = boxes.copy().astype(np.float32)
    out[:, [0, 2]] -= left
    out[:, [1, 3]] -= top
    out /= scale
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, shape[1])
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, shape[0])
    return out


class TorchDetector:
    """Ultralytics YOLO, optionally with segmentation masks."""

    def __init__(self, weights: str | None = None, segment: bool = False):
        from ultralytics import YOLO

        name = weights or (SETTINGS.segmenter_weights if segment else SETTINGS.detector_weights)
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        self.segment = segment
        self.model = YOLO(str(WEIGHTS / name) if (WEIGHTS / name).exists() else name)
        self.names = self.model.names
        log.info("torch detector ready: %s (%s classes)", name, len(self.names))

    def __call__(self, image: np.ndarray) -> list[Detection]:
        result = self.model.predict(
            image,
            imgsz=SETTINGS.image_size,
            conf=SETTINGS.conf_threshold,
            iou=SETTINGS.iou_threshold,
            max_det=SETTINGS.max_detections,
            device=SETTINGS.device,
            verbose=False,
        )[0]

        detections: list[Detection] = []
        boxes = result.boxes
        masks = getattr(result, "masks", None)
        for index in range(len(boxes)):
            x1, y1, x2, y2 = boxes.xyxy[index].tolist()
            class_id = int(boxes.cls[index].item())
            area = None
            if masks is not None and masks.data is not None and index < len(masks.data):
                area = int(masks.data[index].sum().item())
            detections.append(
                Detection(
                    box=(int(x1), int(y1), int(x2), int(y2)),
                    score=float(boxes.conf[index].item()),
                    class_id=class_id,
                    class_name=self.names.get(class_id, str(class_id)),
                    mask_area=area,
                )
            )
        return detections


class OnnxDetector:
    """ONNX Runtime, with pre- and post-processing written out explicitly.

    Ultralytics hides letterboxing and NMS inside predict(). Exporting to ONNX
    means owning both, which is the point: the preprocessing is now identical
    and auditable on both paths, so the latency comparison measures inference
    rather than two different pipelines.
    """

    def __init__(
        self,
        onnx_path: Path | None = None,
        names: dict | None = None,
        providers: list[str] | None = None,
    ):
        import onnxruntime as ort

        path = Path(onnx_path or SETTINGS.onnx_path)
        if not path.exists():
            raise FileNotFoundError(f"no ONNX model at {path}; run scripts/export_onnx.py")

        if providers is None:
            requested = os.getenv("ONNX_PROVIDERS", "CPUExecutionProvider").split(",")
            available = set(ort.get_available_providers())
            providers = [p.strip() for p in requested if p.strip() in available]
            if not providers:
                providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(path), providers=providers)
        self.providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.names = names or _parse_names(metadata.get("names", ""))
        log.info("onnx detector ready: %s via %s", path.name, self.providers)

    def infer(self, image: np.ndarray) -> np.ndarray:
        """Raw session output. Separated from __call__ so a benchmark can time
        inference alone without the pre- and post-processing around it - mixing
        the two is how a 2.3x inference win gets reported as an end-to-end one."""
        padded, scale, pad = letterbox(image, SETTINGS.image_size)
        self._last_transform = (scale, pad)
        tensor = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return self.session.run(None, {self.input_name: tensor})[0]

    def __call__(self, image: np.ndarray) -> list[Detection]:
        raw = self.infer(image)
        scale, pad = self._last_transform

        # YOLO11 exports (1, 4 + classes, anchors); transpose to per-anchor rows.
        predictions = np.squeeze(raw, 0).T
        scores = predictions[:, 4:]
        best = scores.max(axis=1)
        keep = best >= SETTINGS.conf_threshold
        if not keep.any():
            return []

        predictions, best = predictions[keep], best[keep]
        class_ids = scores[keep].argmax(axis=1)

        centre = predictions[:, :4]
        boxes = np.stack(
            [
                centre[:, 0] - centre[:, 2] / 2,
                centre[:, 1] - centre[:, 3] / 2,
                centre[:, 0] + centre[:, 2] / 2,
                centre[:, 1] + centre[:, 3] / 2,
            ],
            axis=1,
        )

        import cv2

        indices = cv2.dnn.NMSBoxes(
            np.stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], axis=1).tolist(),
            best.astype(float).tolist(),
            SETTINGS.conf_threshold,
            SETTINGS.iou_threshold,
        )
        if len(indices) == 0:
            return []
        indices = np.asarray(indices).reshape(-1)[: SETTINGS.max_detections]

        boxes = undo_letterbox(boxes[indices], scale, pad, image.shape[:2])
        return [
            Detection(
                box=(int(b[0]), int(b[1]), int(b[2]), int(b[3])),
                score=float(best[i]),
                class_id=int(class_ids[i]),
                class_name=self.names.get(int(class_ids[i]), str(class_ids[i])),
            )
            for b, i in zip(boxes, indices)
        ]


def _parse_names(raw: str) -> dict[int, str]:
    if not raw:
        return {}
    try:
        import ast

        return {int(k): v for k, v in ast.literal_eval(raw).items()}
    except (ValueError, SyntaxError):
        return {}


def build_detector(backend: str | None = None, segment: bool = False):
    backend = backend or SETTINGS.backend
    if backend == "onnx":
        return OnnxDetector()
    return TorchDetector(segment=segment)


def timed(detector, image: np.ndarray, runs: int = 10, warmup: int = 2) -> dict:
    for _ in range(warmup):
        detector(image)
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        detections = detector(image)
        timings.append((time.perf_counter() - started) * 1000)
    timings.sort()
    return {
        "runs": runs,
        "detections": len(detections),
        "p50_ms": round(timings[len(timings) // 2], 1),
        "p90_ms": round(timings[int(len(timings) * 0.9) - 1], 1),
        "mean_ms": round(sum(timings) / len(timings), 1),
        "min_ms": round(timings[0], 1),
    }
