"""Indexing and search.

    index:   image -> detect regions -> pad + crop -> CLIP embed -> FAISS
    search:  text  -> CLIP embed -> FAISS -> object crops, ranked

The detector's class labels never enter the ranking. They are carried through
for display and for filtering, so a query can be narrowed to a COCO class when
that is useful, but the ordering is pure CLIP similarity.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from .config import IMAGES, SETTINGS
from .detect import Detection, build_detector
from .embed import crops, dimension, embed_images, embed_text
from .store import ObjectRecord, ObjectStore

log = logging.getLogger(__name__)

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(directory: Path | None = None) -> list[Path]:
    directory = Path(directory or IMAGES)
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file())


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"could not read {path}")
    return image


class Objectlens:
    def __init__(self, store: ObjectStore | None = None, detector=None, segment: bool = False):
        self.detector = detector or build_detector(segment=segment)
        self.store = store or ObjectStore(dimension())

    # ---------- indexing ----------

    def index_image(self, path: Path) -> dict:
        started = time.perf_counter()
        image = read_image(path)
        detections: list[Detection] = self.detector(image)
        patches, kept = crops(image, detections)
        vectors = embed_images(patches)

        offset = len(self.store)
        records = [
            ObjectRecord(
                object_id=offset + i,
                image_path=str(path),
                box=list(detection.box),
                score=round(detection.score, 4),
                class_name=detection.class_name,
                width=detection.width,
                height=detection.height,
            )
            for i, detection in enumerate(kept)
        ]
        self.store.add(vectors, records)

        return {
            "image": path.name,
            "detected": len(detections),
            "indexed": len(records),
            "dropped_too_small": len(detections) - len(kept),
            "ms": int((time.perf_counter() - started) * 1000),
        }

    def index_directory(self, directory: Path | None = None) -> dict:
        paths = list_images(directory)
        if not paths:
            raise ValueError(f"no images found in {directory or IMAGES}")
        rows = [self.index_image(path) for path in paths]
        for row in rows:
            log.info(
                "%-28s %2d detected, %2d indexed, %4d ms",
                row["image"], row["detected"], row["indexed"], row["ms"],
            )
        return {
            "images": len(rows),
            "objects_indexed": sum(r["indexed"] for r in rows),
            "objects_dropped": sum(r["dropped_too_small"] for r in rows),
            "total_ms": sum(r["ms"] for r in rows),
            "per_image": rows,
        }

    # ---------- search ----------

    def search(self, query: str, k: int = 12, class_filter: str | None = None) -> dict:
        started = time.perf_counter()
        vector = embed_text([query])
        if not len(vector):
            return {"query": query, "results": [], "ms": 0}

        # Over-fetch when filtering, so a class filter cannot empty the result
        # set just because the top-k happened to be another class.
        fetch = k * 6 if class_filter else k
        hits = self.store.search(vector[0], k=fetch)
        if class_filter:
            hits = [(r, s) for r, s in hits if r.class_name == class_filter][:k]

        return {
            "query": query,
            "indexed_objects": len(self.store),
            "results": [
                {
                    "object_id": record.object_id,
                    "image": Path(record.image_path).name,
                    "image_path": record.image_path,
                    "box": record.box,
                    "similarity": round(score, 4),
                    "detector_class": record.class_name,
                    "detector_score": record.score,
                }
                for record, score in hits
            ],
            "ms": int((time.perf_counter() - started) * 1000),
        }

    # ---------- stats ----------

    def stats(self) -> dict:
        return {
            "images": len(self.store.images()),
            "objects": len(self.store),
            "embedding_dimension": self.store.dimension,
            "detector_backend": SETTINGS.backend,
            "clip_model": SETTINGS.clip_model,
            "top_classes": dict(list(self.store.class_counts().items())[:10]),
        }
