"""Read the most confident single plate in each video or camera frame."""
import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from recognize import ROOT, PlateReader
import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--camera", type=int, metavar="INDEX")
    parser.add_argument("--weights", type=Path, default=ROOT / "models/ccpd_yolov8n.pt")
    parser.add_argument("--ocr-weights", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-frames", type=int, help="Stop after this many frames.")
    parser.add_argument("--output", type=Path, help="Write UTF-8 JSON Lines; default is stdout.")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive.")
    if args.video is not None and args.output and args.video.resolve() == args.output.resolve():
        parser.error("Choose an output path different from the video.")
    capture = cv2.VideoCapture(str(args.video) if args.video is not None else args.camera)
    try:
        if not capture.isOpened():
            parser.error("Could not open the video or camera.")
        ok, frame = capture.read()
        if not ok:
            parser.error("Could not read the first frame.")
        model = PlateReader(args.weights, args.ocr_weights)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        with (args.output.open("w", encoding="utf-8") if args.output else nullcontext(sys.stdout)) as out:
            index = 0
            while ok:
                result = model.recognize(frame, device=args.device)
                print(json.dumps({"frame": index, **result}, ensure_ascii=False), file=out, flush=True)
                index += 1
                if index == args.max_frames:
                    break
                ok, frame = capture.read()
                if not ok and args.camera is not None:
                    raise RuntimeError("Camera stopped returning frames.")
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()


if __name__ == "__main__":
    main()
