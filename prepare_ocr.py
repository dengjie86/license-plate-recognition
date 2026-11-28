"""Prepare plate-disjoint crops and evaluation photos for OCR head adaptation."""
import csv
import hashlib
import random
import zipfile
from collections import Counter
from pathlib import Path

from prepare_course_samples import COURSE, ROOT, annotation, prepare as prepare_course_samples
from prepare_finetune import WORK, official_blue_train, open_blue_tar

OUT = ROOT / "runs/ocr_finetune"
SEED = 20261123


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    photos = OUT / "photos"
    photos.mkdir(exist_ok=True)
    rows, seen, hashes = [], set(), set()

    def add(split, group, source, path=None, data=None):
        number, _ = annotation(source)
        if number in seen:
            return False
        if data is None:
            data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest in hashes:
            raise ValueError(f"Duplicate photo: {source}")
        if path is None:
            path = photos / (digest + ".jpg")
            path.write_bytes(data)
        seen.add(number)
        hashes.add(digest)
        rows.append(dict(split=split, group=group, source=source, number=number,
                         image=path.relative_to(ROOT).as_posix(), sha256=digest))
        return True

    if not (COURSE / "original_plates.csv").is_file() or not (COURSE / "manifest.csv").is_file():
        prepare_course_samples()
    for row in read_csv(COURSE / "manifest.csv"):
        add("previous_test", row["group"], row["source"], COURSE / row["image"])
    for row in read_csv(WORK / "manifest.csv"):
        split = "validation" if row["split"] == "val" else "train"
        add(split, row["group"], row["source"], WORK / row["image"])
    original = read_csv(COURSE / "original_plates.csv")
    reserved = {row["ground_truth"] for row in original}
    if len(original) != 6 or len(reserved) != 6 or reserved & seen:
        raise ValueError("Unexpected original six plates or overlap with another split.")
    seen.update(reserved)
    rng = random.Random(SEED)
    with zipfile.ZipFile(ROOT / "CCPD2020.zip") as green:
        for fold, split, quotas in [
            ("val", "other_validation", {False: 16, True: 0}),
            ("test", "fresh_test", {False: 12, True: 36}),
            ("train", "train", {False: 160, True: 0}),
        ]:
            names = sorted(n for n in green.namelist() if "/ccpd_green/"+fold+"/" in n and n.endswith(".jpg"))
            rng.shuffle(names)
            for name in names:
                number, _ = annotation(name)
                anhui = number.startswith("皖")
                if quotas[anhui] and number not in seen and add(split, "CCPD-Green", name, data=green.read(name)):
                    quotas[anhui] -= 1
                if not any(quotas.values()):
                    break
            if split != "train" and any(quotas.values()):
                raise ValueError(f"Unfilled green evaluation quota: {quotas}")

    quotas = {False: 12, True: 36}
    official = official_blue_train()
    base_count, blue_counts = 0, Counter()
    with open_blue_tar() as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".jpg"):
                continue
            name = Path(member.name)
            group = name.parent.name
            if group == "ccpd_fn" and any(quotas.values()):
                number, _ = annotation(name)
                anhui = number.startswith("皖")
                if quotas[anhui] and number not in seen:
                    add("fresh_test", "CCPD-FN", member.name, data=tar.extractfile(member).read())
                    quotas[anhui] -= 1
            if group == "ccpd_base" and base_count < 8000 and f"{group}/{name.name}" in official:
                base_count += 1
                number, _ = annotation(name)
                if number[0] != "皖" and number not in seen and blue_counts[number[0]] < 50:
                    add("train", "CCPD-Base", member.name, data=tar.extractfile(member).read())
                    blue_counts[number[0]] += 1
            if not any(quotas.values()) and base_count == 8000:
                break
    if any(quotas.values()) or base_count != 8000:
        raise ValueError(f"Unexpected blue sampling pool: {quotas}, {base_count}")
    counts = Counter(row["split"] for row in rows)
    if [counts[k] for k in ("validation", "other_validation", "previous_test", "fresh_test")] != [48, 16, 96, 96]:
        raise ValueError(f"Unexpected cohort sizes: {counts}")
    with (OUT / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(counts, flush=True)
    print("Train provinces:", Counter(r["number"][0] for r in rows if r["split"] == "train"), flush=True)


if __name__ == "__main__":
    prepare()
