"""Extend the 20 assigned course cases to a fixed 60-case CPU evaluation."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from datetime import date
from pathlib import Path

from prepare_course_samples import COURSE, ROOT, csv_bytes

SEED = 20261128
GROUPS = ("CCPD-FN", "CCPD-Green")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select_cases(groups, previous):
    """Use only image IDs, group labels, and the existing member assignments."""
    if Counter(groups.values()) != {group: 48 for group in GROUPS}:
        raise ValueError("Expected the original 96-case course manifest.")
    plan = []
    used = set()
    for member, image in previous:
        if image in used or image not in groups:
            raise ValueError(f"Invalid previous case: {image}")
        plan.append(dict(member=member, image=image, group=groups[image], batch="previous"))
        used.add(image)
    counts = Counter(member for member, _ in previous)
    if len(counts) != 4 or set(counts.values()) != {5}:
        raise ValueError("Expected four prior member assignments of five cases each.")
    rng = random.Random(SEED)
    extra = []
    for group in GROUPS:
        remaining = sorted(image for image in groups if groups[image] == group and image not in used)
        needed = 30 - sum(groups[image] == group for image in used)
        extra.extend(rng.sample(remaining, needed))
    rng.shuffle(extra)
    for i, member in enumerate(counts):
        for image in extra[10*i:10*(i+1)]:
            plan.append(dict(member=member, image=image, group=groups[image], batch="added"))
    return plan


def evaluate(plan, cases, directory):
    from course_compare import read_image
    from recognize import PlateReader

    model = PlateReader(ROOT / "models/ccpd_yolov8n.pt", ROOT / "models/hyperlpr3_ctc.onnx")
    results = []
    for index, item in enumerate(plan, 1):
        path = directory / item["image"]
        result = model.recognize(read_image(path), device="cpu")
        results.append(dict(**item, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            prediction=result["number"], box=json.dumps(result["box"]),
                            aligned=int(result["aligned"]), device="cpu", tested_on=date.today().isoformat()))
        if index % 10 == 0:
            print(f"Inference: {index}/{len(plan)}", flush=True)
    for row in results:
        case = cases[row["image"]]
        row.update(source=case["source"], ground_truth=case["ground_truth"],
                   exact_match=int(row["prediction"] == case["ground_truth"]))
    return results


def summarize(rows):
    def stat(part):
        correct = sum(r["exact_match"] for r in part)
        return dict(tested=len(part), correct=correct, wrong=len(part)-correct,
                    accuracy_percent=round(100 * correct / len(part), 2))

    result = [dict(scope="all", label="all", **stat(rows))]
    for field in ("member", "batch", "group"):
        for value in dict.fromkeys(r[field] for r in rows):
            result.append(dict(scope=field, label=value, **stat([r for r in rows if r[field] == value])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=COURSE / "manifest.csv")
    parser.add_argument("--previous", type=Path, default=ROOT / "results/member_retest.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/member_retest_expanded")
    parser.add_argument("--select-only", action="store_true", help="Save the fixed selection and skip inference.")
    args = parser.parse_args()
    manifest = read_rows(args.manifest)
    groups = {r["image"]: r["group"] for r in manifest}
    if len(groups) != len(manifest):
        parser.error("Duplicate image IDs in course manifest.")
    previous = [(r["member"], r["image"]) for r in read_rows(args.previous)]
    plan = select_cases(groups, previous)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "selection.csv").write_bytes(csv_bytes(plan))
    print(f"Selected {len(plan)} cases with seed {SEED}.", flush=True)
    if args.select_only:
        return
    results = evaluate(plan, {r["image"]: r for r in manifest}, args.manifest.parent)
    summary = summarize(results)
    (args.output / "member_retest_expanded.csv").write_bytes(csv_bytes(results))
    (args.output / "summary.csv").write_bytes(csv_bytes(summary))
    for row in summary:
        print(f'{row["scope"]} {row["label"]}: {row["correct"]}/{row["tested"]}', flush=True)


if __name__ == "__main__":
    main()
