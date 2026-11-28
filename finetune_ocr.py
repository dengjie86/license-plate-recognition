"""Adapt the final HyperLPR3 CTC projection on frozen image features."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from evaluate import ROOT, annotation
from prepare_ocr import OUT, SEED, read_csv
from recognize import PlateReader, candidate_rank, get_rotate_crop_image, load_hyperlpr
import cv2
import numpy as np
import onnxruntime as ort
import torch
from torch.nn import functional as F

BASE = Path.home() / ".hyperlpr3/20230229/onnx/rpv3_mdict_160_r3.onnx"
DETECTOR = ROOT / "models/ccpd_yolov8n.pt"
TUNED = OUT / "hyperlpr3_ctc.onnx"
EPOCHS = (1, 3, 6, 12)


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def frame(row):
    data = (ROOT / row["image"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Image hash mismatch: " + row["image"])
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def train_crops(row, image, rng):
    fields = Path(row["source"]).stem.split("-")
    number, (x1, y1, x2, y2) = annotation(row["source"])
    if number != row["number"]:
        raise ValueError("Inconsistent plate label.")
    corners = np.array([list(map(int, p.split("&"))) for p in fields[3].split("_")], np.float32)
    corners = corners[[2, 3, 0, 1]]
    yield image[y1:y2, x1:x2]
    yield get_rotate_crop_image(image, corners)
    noise = rng.uniform(-0.04, 0.04, size=(4, 2)) * [x2-x1, y2-y1]
    yield get_rotate_crop_image(image, (corners + noise).astype(np.float32))


def score(reader, probs, spans, rows):
    correct = Counter()
    for (start, stop), row in zip(spans, rows):
        candidates = [reader._postprocess([p[None, :, :]]) for p in probs[start:stop]]
        number = max(candidates, key=candidate_rank)[0] if candidates else ""
        correct[row["split"]] += int(number == row["number"])
    return correct


def train():
    if TUNED.exists():
        raise FileExistsError(f"Trained model already exists: {TUNED}")
    load_hyperlpr()
    from hyperlpr3.common.tokenize import token
    sys.path.insert(0, str(ROOT / ".local/ocr-tools"))
    import onnx
    from onnx import helper, numpy_helper

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)
    model = onnx.load(str(BASE))
    matmul, add, softmax = model.graph.node[-3:]
    if [n.op_type for n in (matmul, add, softmax)] != ["MatMul", "Add", "Softmax"]:
        raise ValueError("Unexpected HyperLPR3 recognition head.")
    params = {p.name: p for p in model.graph.initializer}
    weight = params[matmul.input[1]]
    bias = params[next(k for k in add.input if k in params)]
    w0, b0 = [torch.from_numpy(numpy_helper.to_array(p).copy()) for p in (weight, bias)]
    # The distributed ONNX has one trailing class without a label in HyperLPR3 0.1.3.
    if w0.shape != (64, len(token) + 1) or b0.numel() != w0.size(1):
        raise ValueError("Unexpected feature width or alphabet.")
    # Expose the head input and the original probabilities to verify exact reconstruction.
    model.graph.output.append(helper.make_tensor_value_info(matmul.input[0], onnx.TensorProto.FLOAT, [1, 20, 64]))
    encoder = session(model.SerializeToString())
    del model.graph.output[-1]
    pipeline = PlateReader(DETECTOR)
    reader = pipeline.reader
    verified = False

    def features(crop):
        nonlocal verified
        data = reader._preprocess(crop)
        probs, feat = encoder.run(None, {encoder.get_inputs()[0].name: data})
        if not verified:
            reconstructed = (torch.from_numpy(feat) @ w0 + b0).softmax(-1).numpy()
            np.testing.assert_allclose(reconstructed, probs, rtol=1e-4, atol=2e-6)
            verified = True
        return feat[0]

    rows = read_csv(OUT / "manifest.csv")
    validation = [r for r in rows if r["split"] in ("validation", "other_validation")]
    training = [r for r in rows if r["split"] == "train"]
    vf, spans = [], []
    for row in validation:
        image = frame(row)
        detection = pipeline.locate(image, 416, 0.25, "cpu")
        start = len(vf)
        if detection:
            vf.extend(features(crop) for crop, _ in pipeline.candidate_crops(image, detection[0], True))
        spans.append((start, len(vf)))
    val = torch.from_numpy(np.stack(vf))
    data, labels, provinces = [], [], []
    alphabet = {ch: i for i, ch in enumerate(token)}
    for i, row in enumerate(training, 1):
        for crop in train_crops(row, frame(row), rng):
            data.append(features(crop))
            labels.append([alphabet[ch] for ch in row["number"]])
            provinces.append(row["number"][0])
        if i % 250 == 0:
            print(f"Training features: {i}/{len(training)}", flush=True)
    x = torch.from_numpy(np.stack(data))
    target = torch.nn.utils.rnn.pad_sequence([torch.tensor(seq) for seq in labels], batch_first=True)
    lengths = torch.tensor(list(map(len, labels)))
    freq = Counter(provinces)
    sampling = torch.tensor([freq[ch] ** -0.5 for ch in provinces], dtype=torch.float)
    w = torch.nn.Parameter(w0.clone())
    opt = torch.optim.Adam([w], lr=0.001)
    base_probs = (x @ w0 + b0).softmax(-1)
    trials = []
    best_w, best_key = None, None
    for epoch in range(max(EPOCHS) + 1):
        if epoch:
            batches = torch.multinomial(sampling, len(data), replacement=True).split(64)
            for ids in batches:
                logp = (x[ids] @ w + b0).log_softmax(-1)
                ctc = F.ctc_loss(logp.transpose(0, 1), target[ids], torch.full((len(ids),), x.size(1)),
                                 lengths[ids], blank=0)
                kl = F.kl_div(logp, base_probs[ids], reduction="sum") / (len(ids) * x.size(1))
                loss = ctc + 0.2 * kl
                opt.zero_grad()
                loss.backward()
                w.grad[:, len(token):].zero_()
                torch.nn.utils.clip_grad_norm_([w], 2.0)
                opt.step()
        if epoch == 0 or epoch in EPOCHS:
            with torch.no_grad():
                probs = (val @ w + b0).softmax(-1).numpy()
            metrics = score(reader, probs, spans, validation)
            trials.append(dict(epoch=epoch, **metrics))
            print("Validation:", trials[-1], flush=True)
            if epoch == 0:
                base_score = metrics
                continue
            # Prioritize checkpoints without a loss in either validation cohort, then total correct.
            key = (all(metrics[k] >= base_score[k] for k in base_score), sum(metrics.values()),
                   metrics["other_validation"], -epoch)
            if best_key is None or key > best_key:
                best_key, best_w, best_epoch = key, w.detach().clone(), epoch
    weight.CopyFrom(numpy_helper.from_array(best_w.numpy(), name=weight.name))
    onnx.checker.check_model(model)
    out = model.SerializeToString()
    test_input = reader._preprocess(next(train_crops(training[0], frame(training[0]), rng)))
    feat = encoder.run(None, {encoder.get_inputs()[0].name: test_input})[1]
    expected = (torch.from_numpy(feat) @ best_w + b0).softmax(-1).numpy()
    result = session(out).run(None, {reader.input_config.name: test_input})[0]
    np.testing.assert_allclose(result, expected, rtol=0.0001, atol=2e-6)
    TUNED.write_bytes(out)
    info = dict(epochs=trials, selected_epoch=best_epoch, seed=SEED, training_plates=len(training),
                trainable_parameters=w0.size(0)*len(token), changed_parameters=int((best_w != w0).sum()),
                base_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(), sha256=hashlib.sha256(out).hexdigest())
    (OUT / "selection.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Selected epoch", best_epoch, flush=True)


def compare():
    pipeline = PlateReader(DETECTOR)
    from hyperlpr3.inference.recognition import PPRCNNRecognitionORT
    readers = {"original": pipeline.reader, "tuned": PPRCNNRecognitionORT(str(TUNED))}
    for reader, path in zip(readers.values(), [BASE, TUNED]):
        reader.session = session(str(path))
    rows = []
    for row in read_csv(OUT / "manifest.csv"):
        if row["split"] == "train":
            continue
        image = frame(row)
        detection = pipeline.locate(image, 416, 0.25, "cpu")
        crops = list(pipeline.candidate_crops(image, detection[0], True)) if detection else []
        result = {key: row[key] for key in ("split", "group", "image", "number")}
        for name, reader in readers.items():
            candidates = [reader(crop) for crop, _ in crops]
            result[name] = max(candidates, key=candidate_rank)[0] if candidates else ""
        rows.append(result)
        if len(rows) % 64 == 0:
            print("Compared", len(rows), flush=True)
    with (OUT / "paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for split in sorted({r["split"] for r in rows}):
        part = [r for r in rows if r["split"] == split]
        print(split, len(part), {name: sum(r[name] == r["number"] for r in part) for name in readers}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "compare"])
    action = parser.parse_args().stage
    train() if action == "train" else compare()
