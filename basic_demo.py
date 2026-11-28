"""Course baseline using HyperLPR3's complete image-to-plate pipeline."""
import argparse
import json
from pathlib import Path

from course_compare import read_image
from recognize import load_hyperlpr
import onnxruntime as ort


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    ort.set_default_logger_severity(3)
    result = load_hyperlpr().LicensePlateCatcher()(read_image(args.image))
    print(json.dumps(result, ensure_ascii=False, default=lambda value: value.item()))
