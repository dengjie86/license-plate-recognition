"""Prepare the pretrained models used in the course, checking their SHA-256 hashes."""
import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

MODELS = Path(__file__).resolve().parent / "models"
CACHE = Path.home() / ".hyperlpr3/20230229/onnx"
DETECTOR_URL = "https://github.com/xl580/vehicle-recognition/releases/download/v1.0.0/plate_detector.pt"
DETECTOR_SHA = "c969c696fb6372664b9cd0ed740e8bfb516172d6b007dbbfc0c585412015c617"
# HyperLPR3 0.1.3 publishes its 20230229 package at this HTTP endpoint.
# Check the archive against the pinned digest before opening any of its members.
HYPERLPR_URL = "http://hyperlpr.tunm.top/raw/20230229.zip"
HYPERLPR_SHA = "ce1cb895dc754a1bf6b50f99f4d745c0a8e1bcd5fecd02ca9b66ad7c24dae15e"
BASELINE_URL = ("https://huggingface.co/Koushim/yolov8-license-plate-detection/"
                "resolve/9aaa5cd490abe0c165882ba87f4f62658ab54d01/best.pt")
BASELINE_SHA = "2d95861825bb4184404344c9cf809f40fd31dba785fe54e8ba5b9a3583789822"
ONNX_HASHES = {
    "y5fu_320x_sim.onnx": "2a985dc63a5cc947ec36d18503d6fc0fd54525b9dba17f2fe29a71e86b44456d",
    "y5fu_640x_sim.onnx": "0306de937471b87f56eb3f5620815e7e7058f8ab7428e0734fc64627cc4d716c",
    "rpv3_mdict_160_r3.onnx": "8fb08b5db2adeccf43b05006bbbf409e4659d08d72e46a62631c00ff751eaeb3",
    "litemodel_cls_96x_r1.onnx": "fe123688d3bf08b9ef029fcd57f3ac4644ac2e5ef8b9e7a676aacd5fad152142",
}


def verify(data, expected, source):
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {source}")


def ready(path, expected):
    if not path.exists():
        return False
    verify(path.read_bytes(), expected, path)
    return True


def fetch(path, url, expected, size):
    if path is not None:
        data = path.read_bytes()
    else:
        import requests
        print("Downloading", url, flush=True)
        with requests.get(url, timeout=(10, 60), stream=True) as response:
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_content(chunk_size=1024 * 128):
                data.extend(chunk)
                if len(data) > size:
                    raise ValueError(f"Unexpected download size: {url}")
    verify(data, expected, path or url)
    return data


def install(path, data, expected):
    verify(data, expected, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        try:
            # Publish a complete file without replacing an existing checkpoint.
            if os.name == "nt":
                temp.rename(path)
            else:
                os.link(temp, path)
        except FileExistsError:
            if not ready(path, expected):
                raise
    finally:
        temp.unlink(missing_ok=True)


def prepare_models(detector_source=None, hyperlpr_zip=None):
    detector = MODELS / "ccpd_yolov8n.pt"
    if not ready(detector, DETECTOR_SHA):
        install(detector, fetch(detector_source, DETECTOR_URL, DETECTOR_SHA, 6481059), DETECTOR_SHA)
    missing = [name for name, digest in ONNX_HASHES.items() if not ready(CACHE / name, digest)]
    if missing:
        package = hyperlpr_zip
        if package is None and (MODELS / "hyperlpr3_20230229.zip").is_file():
            package = MODELS / "hyperlpr3_20230229.zip"
        data = fetch(package, HYPERLPR_URL, HYPERLPR_SHA, 12435868)
        with ZipFile(BytesIO(data)) as archive:
            for name in missing:
                install(CACHE / name, archive.read("20230229/onnx/" + name), ONNX_HASHES[name])
    return detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path, help="Use a local upstream plate_detector.pt.")
    parser.add_argument("--hyperlpr-zip", type=Path, help="Use a local upstream 20230229.zip.")
    parser.add_argument("--include-baseline", action="store_true", help="Also prepare best.pt for evaluate.py.")
    parser.add_argument("--baseline", type=Path, help="Use a local upstream best.pt for evaluate.py.")
    args = parser.parse_args()
    detector = prepare_models(args.detector, args.hyperlpr_zip)
    if args.include_baseline or args.baseline is not None:
        baseline = MODELS / "baseline.pt"
        if not ready(baseline, BASELINE_SHA):
            install(baseline, fetch(args.baseline, BASELINE_URL, BASELINE_SHA, 6248291), BASELINE_SHA)
        print("Legacy comparison detector ready:", baseline)
    print("CCPD detector ready:", detector)
    print("HyperLPR3 models ready:", CACHE)


if __name__ == "__main__":
    main()
