"""Overlays. OpenCV only - a result a reviewer cannot see is hard to trust."""
from __future__ import annotations

import cv2
import numpy as np

HIGHLIGHT = (122, 162, 247)  # BGR, matches the UI accent
DIM = (140, 140, 140)


def draw_results(image: np.ndarray, boxes: list[list[int]], labels: list[str],
                 highlight: int = 0) -> np.ndarray:
    """Draw every box, emphasising the first `highlight` of them.

    Ranked results need the ranking to be visible, so the best matches are drawn
    bright and thick and the rest are dimmed rather than hidden - hiding them
    makes a false negative invisible.
    """
    canvas = image.copy()
    for rank, (box, label) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = (int(v) for v in box)
        strong = rank < highlight
        colour = HIGHLIGHT if strong else DIM
        thickness = 3 if strong else 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, thickness)

        if not strong:
            continue
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        top = max(0, y1 - text_height - baseline - 4)
        cv2.rectangle(
            canvas, (x1, top), (x1 + text_width + 6, top + text_height + baseline + 4), colour, -1
        )
        cv2.putText(
            canvas, label, (x1 + 3, top + text_height + 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 24), 1, cv2.LINE_AA,
        )
    return canvas


def overlay_masks(image: np.ndarray, masks: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend segmentation masks. Masks arrive at model resolution and are
    resized to the image, not the other way round."""
    canvas = image.copy()
    if masks is None or not len(masks):
        return canvas
    height, width = image.shape[:2]
    rng = np.random.default_rng(0)  # stable colours across runs
    for mask in masks:
        resized = cv2.resize(mask.astype(np.float32), (width, height)) > 0.5
        colour = rng.integers(60, 255, size=3).tolist()
        canvas[resized] = (
            np.array(colour) * alpha + canvas[resized] * (1 - alpha)
        ).astype(np.uint8)
    return canvas


def crop_thumbnail(image: np.ndarray, box: list[int], size: int = 160) -> np.ndarray:
    x1, y1, x2, y2 = (int(v) for v in box)
    patch = image[max(0, y1) : y2, max(0, x1) : x2]
    if patch.size == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    scale = size / max(patch.shape[:2])
    return cv2.resize(patch, (max(1, int(patch.shape[1] * scale)), max(1, int(patch.shape[0] * scale))))
