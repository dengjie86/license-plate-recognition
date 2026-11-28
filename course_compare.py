"""Time the direct and rectified readers on the same images and weights."""
import argparse
import csv
import statistics
from pathlib import Path
from time import perf_counter

from recognize import ROOT, PlateReader
import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="UTF-8 CSV with image, group and ground_truth")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/ccpd_yolov8n.pt")
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        cases = list(csv.DictReader(f))
    if not cases:
        parser.error("The manifest contains no samples.")
    model = PlateReader(args.weights)
    warmup = read_image(args.manifest.parent / cases[0]["image"])
    for aligned in (False, True):
        model.recognize(warmup, align=aligned, device="cpu")
    results = []
    for index, case in enumerate(cases):
        image = read_image(args.manifest.parent / case["image"])
        row = dict(case)
        # Alternate order to spread warm-cache effects over both conditions.
        for aligned in ((False, True) if index % 2 == 0 else (True, False)):
            start = perf_counter()
            prediction = model.recognize(image, align=aligned, device="cpu")
            elapsed = (perf_counter() - start) * 1000
            prefix = "B" if aligned else "A"
            row[prefix+"_number"] = prediction["number"]
            row[prefix+"_ms"] = round(elapsed, 3)
            row[prefix+"_correct"] = int(prediction["number"] == case["ground_truth"])
            if aligned:
                row["box"] = prediction["box"]
                row["used_rectified_crop"] = prediction["aligned"]
        results.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for key in ("A", "B"):
        correct = sum(row[key+"_correct"] for row in results)
        median = statistics.median(row[key+"_ms"] for row in results)
        print(f"{key}: {correct}/{len(results)}; median = {median:.1f} ms/image")


if __name__ == "__main__":
    main()
