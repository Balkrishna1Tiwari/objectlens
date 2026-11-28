#!/usr/bin/env python3
"""Torch vs ONNX Runtime: latency, and whether they agree.

Latency alone is a half-measured claim. A faster backend that finds different
objects is not faster, it is different, so parity is checked first and the
numbers only mean anything if it holds.

Parity here means: comparable detection counts, and every torch box matched to
an ONNX box above an IoU floor with the same class.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from olens.detect import Detection, OnnxDetector, TorchDetector  # noqa: E402
from olens.pipeline import list_images, read_image  # noqa: E402

IOU_FLOOR = 0.70


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_y = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_x * inter_y
    if intersection == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return intersection / float(area_a + area_b - intersection)


def compare(torch_dets: list[Detection], onnx_dets: list[Detection]) -> dict:
    """Greedy best-IoU matching, same class required."""
    unmatched = list(onnx_dets)
    matched_ious: list[float] = []
    class_mismatches = 0

    for detection in torch_dets:
        best_index, best_iou = -1, 0.0
        for index, candidate in enumerate(unmatched):
            value = iou(detection.box, candidate.box)
            if value > best_iou:
                best_index, best_iou = index, value
        if best_index >= 0 and best_iou >= IOU_FLOOR:
            if unmatched[best_index].class_id != detection.class_id:
                class_mismatches += 1
            matched_ious.append(best_iou)
            unmatched.pop(best_index)

    return {
        "torch_detections": len(torch_dets),
        "onnx_detections": len(onnx_dets),
        "matched": len(matched_ious),
        "unmatched_onnx": len(unmatched),
        "class_mismatches": class_mismatches,
        "mean_matched_iou": round(statistics.fmean(matched_ious), 4) if matched_ious else 0.0,
    }


def time_backend(detector, images: list[np.ndarray], runs: int = 5) -> dict:
    for image in images[:2]:  # warm up weights, allocators and threads
        detector(image)
    timings: list[float] = []
    for _ in range(runs):
        for image in images:
            started = time.perf_counter()
            detector(image)
            timings.append((time.perf_counter() - started) * 1000)
    timings.sort()
    return {
        "calls": len(timings),
        "p50_ms": round(timings[len(timings) // 2], 1),
        "p90_ms": round(timings[int(len(timings) * 0.9) - 1], 1),
        "mean_ms": round(statistics.fmean(timings), 1),
        "min_ms": round(timings[0], 1),
    }


def time_inference_only(detector, images: list[np.ndarray], runs: int = 5) -> dict:
    """Session time alone, no letterbox and no NMS. Reported separately from the
    end-to-end figure so the two are never confused."""
    for image in images[:2]:
        detector.infer(image)
    timings: list[float] = []
    for _ in range(runs):
        for image in images:
            started = time.perf_counter()
            detector.infer(image)
            timings.append((time.perf_counter() - started) * 1000)
    timings.sort()
    return {
        "p50_ms": round(timings[len(timings) // 2], 1),
        "mean_ms": round(statistics.fmean(timings), 1),
        "min_ms": round(timings[0], 1),
    }


def main() -> int:
    paths = list_images()[:10]
    if not paths:
        print("no images; run scripts/fetch_images.py", file=sys.stderr)
        return 1
    images = [read_image(path) for path in paths]
    print(f"benchmarking over {len(images)} images\n")

    torch_detector = TorchDetector()
    try:
        onnx_detector = OnnxDetector()
    except FileNotFoundError as exc:
        print(f"{exc}", file=sys.stderr)
        return 1

    print("=== parity ===")
    rows = []
    for path, image in zip(paths, images):
        row = compare(torch_detector(image), onnx_detector(image))
        row["image"] = path.name
        rows.append(row)
        print(
            f"  {path.name}  torch {row['torch_detections']:>2}  onnx {row['onnx_detections']:>2}"
            f"  matched {row['matched']:>2}  mean IoU {row['mean_matched_iou']:.3f}"
            f"  class mismatches {row['class_mismatches']}"
        )

    total_torch = sum(r["torch_detections"] for r in rows)
    total_matched = sum(r["matched"] for r in rows)
    mismatches = sum(r["class_mismatches"] for r in rows)
    match_rate = total_matched / total_torch if total_torch else 0.0
    ious = [r["mean_matched_iou"] for r in rows if r["mean_matched_iou"]]
    print(
        f"\n  matched {total_matched}/{total_torch} torch detections ({match_rate:.1%})"
        f", class mismatches {mismatches}, mean IoU {statistics.fmean(ious):.4f}"
    )

    print("\n=== end-to-end latency (preprocess + inference + NMS) ===")
    torch_timing = time_backend(torch_detector, images)
    onnx_timing = time_backend(onnx_detector, images)
    speedup = torch_timing["p50_ms"] / onnx_timing["p50_ms"] if onnx_timing["p50_ms"] else 0

    header = f"  {'backend':<22}{'p50':>9}{'p90':>9}{'mean':>9}{'min':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, timing in (("torch", torch_timing), ("onnx (CPU provider)", onnx_timing)):
        print(
            f"  {name:<22}{timing['p50_ms']:>8.1f}{timing['p90_ms']:>9.1f}"
            f"{timing['mean_ms']:>9.1f}{timing['min_ms']:>9.1f}"
        )
    print(f"\n  ONNX Runtime end-to-end is {speedup:.2f}x the torch p50")

    print("\n=== inference only, by execution provider ===")
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    provider_rows: dict[str, dict] = {}
    for provider in ("CPUExecutionProvider", "CoreMLExecutionProvider", "CUDAExecutionProvider"):
        if provider not in available:
            continue
        chain = [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]
        detector = OnnxDetector(providers=chain)
        timing = time_inference_only(detector, images)
        provider_rows[provider] = timing
        print(f"  {provider:<28} p50 {timing['p50_ms']:>6.1f} ms   mean {timing['mean_ms']:>6.1f} ms")

    cpu = provider_rows.get("CPUExecutionProvider", {}).get("p50_ms")
    for provider, timing in provider_rows.items():
        if provider != "CPUExecutionProvider" and cpu:
            print(f"\n  {provider} is {cpu / timing['p50_ms']:.2f}x the CPU provider on inference alone")

    reports = Path(__file__).resolve().parent.parent / "reports"
    reports.mkdir(exist_ok=True)
    payload = {
        "parity": {
            "iou_floor": IOU_FLOOR,
            "torch_detections": total_torch,
            "matched": total_matched,
            "match_rate": round(match_rate, 4),
            "class_mismatches": mismatches,
            "mean_matched_iou": round(statistics.fmean(ious), 4) if ious else 0.0,
            "per_image": rows,
        },
        "latency_end_to_end": {
            "torch": torch_timing,
            "onnx_cpu": onnx_timing,
            "speedup_p50": round(speedup, 3),
        },
        "latency_inference_only_by_provider": provider_rows,
    }
    (reports / "benchmark.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {reports / 'benchmark.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
