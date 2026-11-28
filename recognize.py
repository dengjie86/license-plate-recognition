"""Recognize a single-line Chinese license plate in a vehicle image."""
import argparse
import json
import math
import os
import re
import sys
from functools import cache
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
local_packages = ROOT / ".local" / "packages"
if local_packages.is_dir():
    sys.path.insert(0, str(local_packages))

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

@cache
def load_hyperlpr():
    if not (Path.home() / ".hyperlpr3/20230229/onnx").is_dir():
        raise FileNotFoundError("HyperLPR3 models are missing. Run: python prepare_models.py")
    # Version 0.1.3 checks for models on import and uses HOMEPATH alone on Windows.
    cache_env = {"HOMEPATH": str(Path.home())} if os.name == "nt" else {}
    with patch.dict(os.environ, cache_env):
        import hyperlpr3
    return hyperlpr3


def get_rotate_crop_image(image, corners):
    load_hyperlpr()
    from hyperlpr3.common.tools_process import get_rotate_crop_image as rotate
    return rotate(image, corners)


def box_iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return overlap / union if union > 0 else 0


class PlateReader:
    def __init__(self, weights, ocr_weights=None):
        load_hyperlpr()
        from hyperlpr3.inference.multitask_detect import MultiTaskDetectorORT
        from hyperlpr3.inference.recognition import PPRCNNRecognitionORT

        ort.set_default_logger_severity(3)
        cache = Path.home() / ".hyperlpr3" / "20230229" / "onnx"
        self.yolo = YOLO(str(weights))
        self.reader = PPRCNNRecognitionORT(str(ocr_weights or cache / "rpv3_mdict_160_r3.onnx"))
        self.landmarks = MultiTaskDetectorORT(str(cache / "y5fu_320x_sim.onnx"), input_size=(320, 320))

    def locate(self, image, size, threshold, device):
        result = self.yolo.predict(image, imgsz=size, conf=threshold, device=device, verbose=False)[0]
        if not len(result.boxes):
            return None
        best = int(result.boxes.conf.argmax())
        x1, y1, x2, y2 = result.boxes.xyxy[best].tolist()
        h, w = image.shape[:2]
        box = [max(0, math.floor(x1)), max(0, math.floor(y1)), min(w, math.ceil(x2)), min(h, math.ceil(y2))]
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        return box, float(result.boxes.conf[best])

    def crop(self, image, box, align, padding=0.5):
        x1, y1, x2, y2 = box
        raw = image[y1:y2, x1:x2]
        if not align:
            return raw, False
        dx, dy = int((x2 - x1) * padding), int((y2 - y1) * padding * 2)
        left, top = max(0, x1 - dx), max(0, y1 - dy)
        region = image[top:y2 + dy, left:x2 + dx]
        target = [x1-left, y1-top, x2-left, y2-top]
        candidates = self.landmarks(region)
        if len(candidates):
            closest = max(candidates, key=lambda det: box_iou(det[:4], target))
            points = closest[5:13].reshape(4, 2).astype(np.float32)
            if box_iou(closest[:4], target) >= 0.3 and cv2.isContourConvex(points) and cv2.contourArea(points) > 16:
                if np.min(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)) >= 2:
                    return get_rotate_crop_image(region, points), True
        return raw, False

    def candidate_crops(self, image, box, align):
        yield self.crop(image, box, False)
        if align:
            for padding in (0.5, 1.5):
                crop, aligned = self.crop(image, box, True, padding)
                if aligned:
                    yield crop, True

    def recognize(self, image, size=416, threshold=0.25, align=True, device="cpu", artifacts=None):
        detection = self.locate(image, size, threshold, device)
        if detection is None:
            return dict(number="", box=None, aligned=False)
        box, confidence = detection
        candidates = []
        for crop, aligned in self.candidate_crops(image, box, align):
            number, score = self.reader(crop)
            candidates.append((number, float(score) if number else 0.0, aligned, crop))
        # Standard seven-character and new-energy eight-character single-line plates.
        number, score, aligned, selected = max(candidates, key=candidate_rank)
        if artifacts is not None:
            artifacts.update(raw=candidates[0][3], selected=selected, raw_number=candidates[0][0])
        return dict(number=number, box=box, aligned=aligned, detection_confidence=confidence,
                    recognition_confidence=float(score) if number else 0.0)


def candidate_rank(item):
    return bool(re.fullmatch(r"[\u4e00-\u9fff][A-Z][A-Z0-9]{5,6}", item[0])), item[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "ccpd_yolov8n.pt")
    parser.add_argument("--ocr-weights", type=Path, help="Use a fine-tuned HyperLPR3 recognizer ONNX file.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not args.weights.is_file() or not args.image.is_file():
        parser.error("Image and detector weights must both exist.")
    if args.ocr_weights is not None and not args.ocr_weights.is_file():
        parser.error("OCR weights must exist.")
    frame = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        parser.error("Could not decode the image.")
    print(json.dumps(PlateReader(args.weights, args.ocr_weights).recognize(frame, device=args.device), ensure_ascii=False))
