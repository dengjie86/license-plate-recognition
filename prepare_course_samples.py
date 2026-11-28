"""Recover the course's 96 test images and six original plate records from CCPD."""
import argparse
import csv
import io
import random
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COURSE = ROOT / "runs/课程实践/测试样本"


def plate_code(name):
    return Path(name).stem.split("-")[4]


def select_distinct(names, seen, count, seed):
    candidates = sorted(names)
    random.Random(seed).shuffle(candidates)
    selected = []
    for name in candidates:
        code = plate_code(name)
        if code not in seen:
            seen.add(code)
            selected.append(name)
            if len(selected) == count:
                return selected
    raise ValueError(f"Only {len(selected)} distinct plates available.")


def samples(archive_dir=ROOT):
    blue = {}
    with tarfile.open(archive_dir / "CCPD2019.tar.xz", "r|xz") as archive:
        for member in archive:
            if member.isfile() and "/ccpd_fn/" in member.name and member.name.endswith(".jpg"):
                blue[member.name] = archive.extractfile(member).read()
                if len(blue) == 400:
                    break
    if len(blue) != 400:
        raise ValueError("Expected 400 blue-plate sampling candidates.")

    with zipfile.ZipFile(archive_dir / "CCPD2020.zip") as archive:
        green_test = sorted(n for n in archive.namelist() if "/ccpd_green/test/" in n and n.endswith(".jpg"))
        green_val = [n for n in archive.namelist() if "/ccpd_green/val/" in n and n.endswith(".jpg")]
        old_blue = list(blue)[:3]
        old_green = random.Random(42).sample(green_test, 3)
        seen = set(map(plate_code, old_blue + old_green))
        for group, original, val, test, read in [
            ("CCPD-FN", old_blue, blue, blue, blue.__getitem__),
            ("CCPD-Green", old_green, green_val, green_test, archive.read),
        ]:
            for split, names in [("original", original), ("validation", select_distinct(val, seen, 24, 103)),
                                 ("test", select_distinct(test, seen, 48, 104))]:
                for name in names:
                    yield group, split, name, read(name)


def annotation(name):
    fields = Path(name).stem.split("-")
    province, city, *rest = map(int, fields[4].split("_"))
    provinces = "皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新警学O"
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    code = provinces[province] + (letters + "O")[city] + "".join((letters + "0123456789O")[i] for i in rest)
    box = [int(n) for pair in fields[2].split("_") for n in pair.split("&")]
    return code, box


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def prepare(output=COURSE, archive_dir=ROOT):
    files, test, original = {}, [], []
    seen = set()
    counts = Counter()
    for group, split, source, data in samples(archive_dir):
        number, _ = annotation(source)
        if number in seen:
            raise ValueError(f"Duplicate plate in sampled splits: {source}")
        seen.add(number)
        counts[group, split] += 1
        record = dict(group=group, ground_truth=number, source=source)
        if split == "original":
            original.append(record)
        elif split == "test":
            filename = f"case_{len(test)+1:03d}.jpg"
            files[filename] = data
            test.append(dict(image=filename, **record))
    expected = {(group, split): n for group in ("CCPD-FN", "CCPD-Green")
                for split, n in (("test", 48), ("validation", 24), ("original", 3))}
    if counts != expected:
        raise ValueError(f"Unexpected course sample counts: {counts}")
    files["manifest.csv"] = csv_bytes(test)
    files["original_plates.csv"] = csv_bytes(original)
    output.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, content in files.items():
        path = output / name
        if not path.exists():
            missing.append((path, content))
        elif path.read_bytes() != content:
            raise FileExistsError(f"File differs from the expected sample. Use another --output: {path}")
    for path, content in missing:
        with path.open("xb") as stream:
            stream.write(content)
    print(f"Verified {len(test)} test images and {len(original)} original plate records in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=COURSE, help="Course sample directory.")
    parser.add_argument("--archive-dir", type=Path, default=ROOT, help="Directory containing both CCPD archives.")
    args = parser.parse_args()
    prepare(args.output, args.archive_dir)
