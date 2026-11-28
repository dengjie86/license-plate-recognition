"""Make a small, plate-disjoint YOLO detection training set from CCPD."""
import csv
import hashlib
import io
import random
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from PIL import Image
import yaml

from prepare_course_samples import ROOT, annotation, samples

WORK = ROOT / "runs/detector_finetune"
SPLIT_COMMIT = "02aaea15137c4d2fe662e57d257c6822356e9304"
SPLIT_BLOB = "3bd5ce18ccb2ec9108886aed8f6d11bc5f58cf12"
COUNT_PER_GROUP = 250
SEED = 20261122


def official_blue_train():
    path = WORK / "ccpd2019-train.txt"
    if not path.exists():
        url = f"https://raw.githubusercontent.com/detectRecog/CCPD/{SPLIT_COMMIT}/split/train.txt"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    blob = b"blob " + str(len(data)).encode("ascii") + b"\0" + data
    if hashlib.sha1(blob).hexdigest() != SPLIT_BLOB:
        raise ValueError("Unexpected CCPD2019 train.txt content.")
    if not path.exists():
        path.write_bytes(data)
    return set(data.decode("utf-8-sig").splitlines())


@contextmanager
def open_blue_tar():
    source = ROOT / "CCPD2019.tar.xz"
    decoder = shutil.which("7z") or Path("C:/Program Files/7-Zip/7z.exe")
    if not Path(decoder).is_file():
        with tarfile.open(source, "r|xz") as tar:
            yield tar
        return
    proc = subprocess.Popen([str(decoder), "x", "-so", "-bsp0", str(source)], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1 << 20) as tar:
            yield tar
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.stdout.close()
        proc.wait()


def blue_pool(official):
    pool = {}
    previous = None
    with open_blue_tar() as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.suffix.lower() != ".jpg":
                continue
            folder = name.parent.name
            if folder != previous:
                print("Reading", folder, flush=True)
                previous = folder
            if folder == "ccpd_base" and f"{folder}/{name.name}" in official:
                pool[member.name] = archive.extractfile(member).read()
                if len(pool) == 1200:
                    break
    if len(pool) < COUNT_PER_GROUP:
        raise ValueError("Too few blue training candidates.")
    return pool


def select(names, seen):
    candidates = sorted(names)
    random.Random(SEED).shuffle(candidates)
    chosen = []
    for name in candidates:
        number, _ = annotation(name)
        if number in seen:
            continue
        seen.add(number)
        chosen.append(name)
        if len(chosen) == COUNT_PER_GROUP:
            return chosen
    raise ValueError("Too few unique training plates after excluding held-out numbers.")


def write_example(rows, split, group, member, data):
    number, box = annotation(member)
    with Image.open(io.BytesIO(data)) as image:
        w, h = image.size
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"Invalid annotation: {member}")
    stem = f"{group}-{len(rows):04d}"
    values = [(x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h]
    (WORK / "images" / split / (stem + ".jpg")).write_bytes(data)
    (WORK / "labels" / split / (stem + ".txt")).write_text(
        "0 " + " ".join(f"{value:.8f}" for value in values) + "\n", encoding="ascii")
    rows.append(dict(split=split, group=group, source=member, number=number,
                     image=f"images/{split}/{stem}.jpg", sha256=hashlib.sha256(data).hexdigest()))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (WORK / kind / split).mkdir(parents=True, exist_ok=True)
    rows, seen, reserved_hashes = [], set(), set()
    for group, split, member, data in samples():
        seen.add(annotation(member)[0])
        reserved_hashes.add(hashlib.sha256(data).hexdigest())
        if split == "validation":
            write_example(rows, "val", group, member, data)
    if len(seen) != 150 or len(rows) != 48:
        raise ValueError("Unexpected validation/test/initial cohort.")
    blue = blue_pool(official_blue_train())
    with zipfile.ZipFile(ROOT / "CCPD2020.zip") as archive:
        green = [n for n in archive.namelist() if "/ccpd_green/train/" in n and n.endswith(".jpg")]
        for group, names, read in (("CCPD-Base", blue, blue.__getitem__), ("CCPD-Green", green, archive.read)):
            for member in select(names, seen):
                write_example(rows, "train", group, member, read(member))
    training = [r for r in rows if r["split"] == "train"]
    hashes = {r["sha256"] for r in training}
    if len(hashes) != 2 * COUNT_PER_GROUP or hashes & reserved_hashes:
        raise ValueError("Duplicate training image or overlap with reserved images.")
    with (WORK / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    cfg = dict(path=WORK.as_posix(), train="images/train", val="images/val", names={0:"plate"})
    (WORK / "plate.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    print(f"Ready: {len(training)} training images, 48 validation, no overlap with 150 reserved plates.", flush=True)


if __name__ == "__main__":
    main()
