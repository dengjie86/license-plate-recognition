"""Fine-tune the existing YOLOv8n detector and compare it with its starting weights."""
import argparse
import csv
import json
import os
from copy import deepcopy
from pathlib import Path

from evaluate import ROOT, PlateReader, annotation, box_iou, samples
from prepare_finetune import WORK, SEED
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
import cv2
import numpy as np
import torch


INITIAL = ROOT / "models/ccpd_yolov8n.pt"


class CheckpointTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        # Rebuilding this one-class checkpoint from its YAML shrinks its classification branch.
        if weights is None or weights.model[-1].nc != self.data["nc"]:
            raise ValueError("Expected a pretrained detector with the same class count.")
        model = deepcopy(weights).float()
        copied = model.state_dict()
        for name, source in weights.state_dict().items():
            if not torch.equal(source, copied[name]):
                raise ValueError(f"Initial tensor mismatch: {name}")
        print(f"Verified full checkpoint initialization: {len(copied)} state tensors.", flush=True)
        return model


def train(run, device):
    if run.exists():
        raise FileExistsError(f"Training run already exists: {run}. Choose a new --name.")
    if not (WORK / "plate.yaml").is_file():
        raise FileNotFoundError("Run prepare_finetune.py first.")
    print("Training device:", device, "PID", os.getpid(), flush=True)
    YOLO(INITIAL).train(trainer=CheckpointTrainer,
        data=str(WORK / "plate.yaml"), project=str(WORK), name=run.name,
        epochs=5, imgsz=416, batch=8, device=device, workers=0, seed=SEED, deterministic=True,
        freeze=10, optimizer="AdamW", lr0=0.00015, lrf=0.2, warmup_epochs=0.5, nbs=16,
        amp=False, fliplr=0.0, flipud=0.0, mosaic=0.0, mixup=0.0,
        degrees=3.0, scale=0.15, translate=0.04, hsv_h=0.01, hsv_s=0.25, hsv_v=0.25,
        plots=False, save=True, verbose=False,
    )


def validation_map(weights, run, name, device):
    metrics = YOLO(weights).val(data=str(WORK / "plate.yaml"), imgsz=416, batch=8,
                                device=device, workers=0, rect=True, half=False, conf=0.001, iou=0.7,
                                max_det=300, plots=False, verbose=False,
                                project=str(run / "validation"), name=name)
    return {"mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map)}


def changed_parameters(first, second):
    before = dict(YOLO(first).model.named_parameters())
    after = dict(YOLO(second).model.named_parameters())
    if before.keys() != after.keys():
        raise ValueError("Model structure changed.")
    if any(before[name].shape != after[name].shape for name in before):
        raise ValueError("Layer shape changed.")
    return [name for name in before if not torch.equal(before[name].float(), after[name].float())]


def compare(run, device):
    best = run / "weights/best.pt"
    checkpoints = {"initial": INITIAL, "tuned": best}
    maps = {name: validation_map(path, run, name, device) for name, path in checkpoints.items()}
    changes = changed_parameters(INITIAL, best)
    if not changes:
        raise RuntimeError("No learned parameters changed.")
    reader = PlateReader(INITIAL)
    detectors = {"initial": reader.yolo, "tuned": YOLO(best)}
    rows = []
    for group, split, member, data in samples():
        if split not in ("validation", "test"):
            continue
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        truth, target = annotation(member)
        row = dict(group=group, split=split, image=member, ground_truth=truth)
        for key, detector in detectors.items():
            reader.yolo = detector
            result = reader.recognize(frame, device="cpu")
            box = result["box"]
            row[key+"_box"] = box
            row[key+"_iou"] = box_iou(box, target) if box else 0.0
            row[key+"_number"] = result["number"]
            row[key+"_correct"] = int(result["number"] == truth)
        rows.append(row)
        if len(rows) % 24 == 0:
            print("Paired inference:", len(rows), "/ 144", flush=True)
    if len(rows) != 144 or len({r["ground_truth"] for r in rows}) != len(rows):
        raise ValueError("Unexpected evaluation cohort.")
    with (run / "paired.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    groups = []
    for split in ("validation", "test"):
        for group in ("CCPD-FN", "CCPD-Green", "ALL"):
            selection = [r for r in rows if r["split"] == split and (group == "ALL" or r["group"] == group)]
            summary = dict(split=split, group=group, images=len(selection))
            for key in checkpoints:
                summary[key+"_localized"] = sum(r[key+"_iou"] > 0.70 for r in selection)
                summary[key+"_correct"] = sum(r[key+"_correct"] for r in selection)
            summary["fixed"] = sum(r["tuned_correct"] > r["initial_correct"] for r in selection)
            summary["lost"] = sum(r["tuned_correct"] < r["initial_correct"] for r in selection)
            groups.append(summary)
    result = dict(validation_detection=maps, changed_parameter_tensors=len(changes),
                  changed_parameter_names=changes, paired_results=groups)
    (run / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in groups:
        print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "compare"))
    parser.add_argument("--name", default="yolov8n_full_transfer")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu",
                        help="Device for detector training and validation, e.g. cpu or 0.")
    args = parser.parse_args()
    if args.name in ("", ".", "..") or Path(args.name).name != args.name:
        parser.error("--name must be one directory name")
    run = WORK / args.name
    if args.stage == "train":
        train(run, args.device)
    else:
        compare(run, args.device)
