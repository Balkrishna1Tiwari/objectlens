"""FAISS index over object crops, with the metadata needed to show a result.

Inner product on unit-normalised vectors is cosine similarity, so
IndexFlatIP is exact cosine search. Flat is the right choice here: exact,
no training step, and at a few thousand crops the brute-force scan is
microseconds. An approximate index would be a premature optimisation that
also makes results non-reproducible.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import INDEX

log = logging.getLogger(__name__)


@dataclass
class ObjectRecord:
    object_id: int
    image_path: str
    box: list[int]
    score: float
    class_name: str
    width: int
    height: int


class ObjectStore:
    def __init__(self, dimension: int):
        import faiss

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.records: list[ObjectRecord] = []

    def __len__(self) -> int:
        return len(self.records)

    def add(self, vectors: np.ndarray, records: list[ObjectRecord]) -> None:
        if len(vectors) != len(records):
            raise ValueError(f"{len(vectors)} vectors for {len(records)} records")
        if not len(vectors):
            return
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"embedding dimension {vectors.shape[1]} does not match index {self.dimension}"
            )
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.records.extend(records)

    def search(self, query: np.ndarray, k: int = 12) -> list[tuple[ObjectRecord, float]]:
        if not len(self.records):
            return []
        k = min(k, len(self.records))
        scores, indices = self.index.search(
            np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32), k
        )
        return [
            (self.records[int(i)], float(s))
            for s, i in zip(scores[0], indices[0])
            if i >= 0
        ]

    def images(self) -> list[str]:
        return sorted({record.image_path for record in self.records})

    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self.records:
            counts[record.class_name] = counts.get(record.class_name, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))

    # ---------- persistence ----------

    def save(self, directory: Path | None = None) -> Path:
        import faiss

        directory = Path(directory or INDEX)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "objects.faiss"))
        (directory / "records.json").write_text(
            json.dumps({"dimension": self.dimension,
                        "records": [asdict(r) for r in self.records]}, indent=0)
        )
        return directory

    @classmethod
    def load(cls, directory: Path | None = None) -> "ObjectStore":
        import faiss

        directory = Path(directory or INDEX)
        payload_path = directory / "records.json"
        if not payload_path.exists():
            raise FileNotFoundError(f"no index at {directory}; run scripts/build_index.py")
        payload = json.loads(payload_path.read_text())
        store = cls(int(payload["dimension"]))
        store.index = faiss.read_index(str(directory / "objects.faiss"))
        store.records = [ObjectRecord(**r) for r in payload["records"]]
        if store.index.ntotal != len(store.records):
            raise ValueError(
                f"index holds {store.index.ntotal} vectors but {len(store.records)} records"
            )
        return store
