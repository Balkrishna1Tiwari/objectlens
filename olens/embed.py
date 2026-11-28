"""CLIP embeddings for object crops and text queries.

CLIP puts images and text in one space, so a text query can be compared directly
against an image crop. That is what makes the vocabulary open: nothing has to be
trained on the words a user will type.

Crops are padded before embedding. A tight crop removes the context CLIP relies
on, and a cropped handbag with no person around it stops matching "person
carrying a bag".
"""
from __future__ import annotations

import logging

import numpy as np
import torch
from PIL import Image

from .config import SETTINGS
from .detect import Detection

log = logging.getLogger(__name__)

_model = None
_processor = None


def _load():
    global _model, _processor
    if _model is None:
        from transformers import CLIPModel, CLIPProcessor

        log.info("loading %s", SETTINGS.clip_model)
        _model = CLIPModel.from_pretrained(SETTINGS.clip_model).eval().to(SETTINGS.device)
        _processor = CLIPProcessor.from_pretrained(SETTINGS.clip_model)
    return _model, _processor


def dimension() -> int:
    model, _ = _load()
    return int(model.config.projection_dim)


def pad_box(box: tuple[int, int, int, int], shape, padding: float | None = None):
    """Expand a box by a fraction of its own size, clipped to the image."""
    padding = SETTINGS.crop_padding if padding is None else padding
    x1, y1, x2, y2 = box
    dx = (x2 - x1) * padding
    dy = (y2 - y1) * padding
    return (
        int(max(0, x1 - dx)),
        int(max(0, y1 - dy)),
        int(min(shape[1], x2 + dx)),
        int(min(shape[0], y2 + dy)),
    )


def crops(image: np.ndarray, detections: list[Detection]) -> tuple[list[Image.Image], list[Detection]]:
    """Crop every detection large enough to carry information.

    Tiny boxes are dropped rather than embedded: a 12x9 crop upsampled to CLIP's
    224x224 input is mostly interpolation artefact, and it pollutes search
    results with confident nonsense.
    """
    images: list[Image.Image] = []
    kept: list[Detection] = []
    for detection in detections:
        if min(detection.width, detection.height) < SETTINGS.min_crop_pixels:
            continue
        x1, y1, x2, y2 = pad_box(detection.box, image.shape[:2])
        if x2 <= x1 or y2 <= y1:
            continue
        patch = image[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        images.append(Image.fromarray(patch[:, :, ::-1]))  # BGR -> RGB
        kept.append(detection)
    return images, kept


def _normalise(matrix: np.ndarray) -> np.ndarray:
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    return np.ascontiguousarray(matrix / norms, dtype=np.float32)


@torch.inference_mode()
def embed_images(images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
    """Unit-normalised image embeddings, so a FAISS inner product is a cosine.

    The no-grad context is a decorator rather than a global set at load time.
    torch.set_grad_enabled is thread-local, and FastAPI runs handlers in a
    worker threadpool, so a flag set on the loading thread does not apply to
    the thread serving the request - the tensor still requires grad and
    .numpy() raises. It worked in scripts and failed only once served.
    """
    if not images:
        return np.zeros((0, dimension()), dtype=np.float32)
    model, processor = _load()
    vectors = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        inputs = processor(images=batch, return_tensors="pt").to(SETTINGS.device)
        vectors.append(model.get_image_features(**inputs).cpu().numpy())
    return _normalise(np.concatenate(vectors, axis=0))


@torch.inference_mode()
def embed_text(queries: list[str]) -> np.ndarray:
    """Text embeddings, prompt-wrapped.

    CLIP was trained on captions, not bare nouns, so "a photo of a red truck"
    sits closer to the image distribution than "red truck" does. The wrapper is
    applied here, once, rather than asking users to phrase queries like captions.
    """
    if not queries:
        return np.zeros((0, dimension()), dtype=np.float32)
    model, processor = _load()
    prompts = [q if q.lower().startswith(("a photo", "a picture")) else f"a photo of {q}" for q in queries]
    inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(
        SETTINGS.device
    )
    return _normalise(model.get_text_features(**inputs).cpu().numpy())
