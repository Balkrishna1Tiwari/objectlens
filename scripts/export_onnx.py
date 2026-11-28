#!/usr/bin/env python3
"""Export the detector to ONNX for the CPU serving path."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from olens.config import SETTINGS, WEIGHTS  # noqa: E402


def main() -> int:
    from ultralytics import YOLO

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    model = YOLO(SETTINGS.detector_weights)
    print(f"exporting {SETTINGS.detector_weights} at {SETTINGS.image_size}px, opset 12")

    produced = Path(
        model.export(format="onnx", imgsz=SETTINGS.image_size, opset=12, simplify=False, dynamic=False)
    )
    if produced.resolve() != SETTINGS.onnx_path.resolve():
        shutil.move(str(produced), SETTINGS.onnx_path)

    size_mb = SETTINGS.onnx_path.stat().st_size / 1e6
    print(f"wrote {SETTINGS.onnx_path} ({size_mb:.1f} MB)")
    print("\nnext: python scripts/benchmark.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
