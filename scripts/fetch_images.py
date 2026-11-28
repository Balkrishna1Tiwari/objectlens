#!/usr/bin/env python3
"""Fetch a small, fixed set of COCO val2017 images for the demo corpus.

Images are not committed - they belong to their photographers, and a repository
should say how to obtain data rather than redistribute it. The ids are fixed so
the demo corpus is reproducible rather than whatever happened to be downloaded.
"""
from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from olens.config import IMAGES  # noqa: E402

BASE = "http://images.cocodataset.org/val2017/"

# Chosen for scene variety: street scenes, interiors, food, animals, sport.
IMAGE_IDS = [
    "000000039769", "000000000139", "000000000285", "000000000632", "000000000724",
    "000000000776", "000000000785", "000000000802", "000000000872", "000000000885",
    "000000001000", "000000001268", "000000001296", "000000001353", "000000001425",
    "000000001490", "000000001532", "000000001584", "000000001675", "000000001761",
    "000000001818", "000000001993", "000000002149", "000000002153", "000000002157",
    "000000002261", "000000002299", "000000002431", "000000002473", "000000002532",
]


def main() -> int:
    IMAGES.mkdir(parents=True, exist_ok=True)
    fetched = skipped = failed = 0

    for image_id in IMAGE_IDS:
        target = IMAGES / f"{image_id}.jpg"
        if target.exists() and target.stat().st_size > 1024:
            skipped += 1
            continue
        try:
            urllib.request.urlretrieve(f"{BASE}{image_id}.jpg", target)  # noqa: S310
            fetched += 1
            print(f"  fetched {target.name} ({target.stat().st_size // 1024} KB)")
        except (urllib.error.URLError, OSError) as exc:
            failed += 1
            print(f"  failed  {image_id}: {exc}")
            target.unlink(missing_ok=True)

    print(f"\n{fetched} fetched, {skipped} already present, {failed} failed -> {IMAGES}")
    if not any(IMAGES.glob("*.jpg")):
        print("no images available; cannot build an index", file=sys.stderr)
        return 1
    print("\nnext: python scripts/build_index.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
