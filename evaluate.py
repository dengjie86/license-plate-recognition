"""Paired comparison on distinct CCPD plates from both local archives."""
import argparse
import csv
from pathlib import Path

from prepare_course_samples import ROOT, annotation, samples
from recognize import PlateReader, box_iou
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    baseline = PlateReader(ROOT / "models/baseline.pt")
    improved = PlateReader(ROOT / "models/ccpd_yolov8n.pt")
    rows = []
    for group, split, name, data in samples():
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        before = baseline.recognize(image, size=640, threshold=0.25, align=False, device=args.device)
        after = improved.recognize(image, device=args.device)
        raw_number = ""
        if after["box"]:
            raw_crop, _ = improved.crop(image, after["box"], False)
            raw_number = improved.reader(raw_crop)[0]
        truth, gt_box = annotation(name)
        row = dict(group=group, split=split, image=name, ground_truth=truth,
                   baseline=before["number"], new_detector_raw=raw_number, improved=after["number"],
                   baseline_box=before["box"], improved_box=after["box"], aligned=after["aligned"])
        for label, box in [("baseline_iou", before["box"]), ("improved_iou", after["box"])]:
            row[label] = round(box_iou(box, gt_box), 6) if box else 0
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for split in ("validation", "test", "original"):
        for group in ("CCPD-FN", "CCPD-Green"):
            subset = [r for r in rows if r["split"] == split and r["group"] == group]
            counts = [sum(r[key] == r["ground_truth"] for r in subset)
                      for key in ("baseline", "new_detector_raw", "improved")]
            print(split, group, len(subset), *counts, flush=True)


if __name__ == "__main__":
    main()
