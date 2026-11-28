#!/usr/bin/env python3
"""Detect, crop, embed and index every image in the corpus."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from olens.config import INDEX  # noqa: E402
from olens.pipeline import Objectlens  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main() -> int:
    lens = Objectlens()
    summary = lens.index_directory()
    lens.store.save(INDEX)

    print(
        f"\nimages           {summary['images']}"
        f"\nobjects indexed  {summary['objects_indexed']}"
        f"\ndropped (small)  {summary['objects_dropped']}"
        f"\ntotal time       {summary['total_ms'] / 1000:.1f}s"
        f"\nsaved to         {INDEX}"
    )
    print("\n" + json.dumps(lens.stats(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
