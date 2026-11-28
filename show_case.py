"""Save a self-contained result page showing the exact images passed to OCR."""
import argparse
import base64
import html
from pathlib import Path

from course_compare import read_image
from recognize import ROOT, PlateReader
import cv2


def image_tag(image, label):
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode image.")
    data = base64.b64encode(buf).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{label}">'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--truth", default="", help="Optional reference for display only")
    parser.add_argument("--ocr-weights", type=Path, help="Use a fine-tuned HyperLPR3 ONNX recognizer.")
    args = parser.parse_args()
    frame = read_image(args.image)
    evidence = {}
    result = PlateReader(ROOT / "models/ccpd_yolov8n.pt", args.ocr_weights).recognize(frame, artifacts=evidence)
    marked = frame.copy()
    if result["box"]:
        x1, y1, x2, y2 = result["box"]
        cv2.rectangle(marked, (x1,y1), (x2-1,y2-1), (60,230,80), 4)
    cards = ""
    for title, value, image in [
        ("车辆原图", args.image.name, frame), ("YOLOv8n 定位", str(result["box"] or "未检出"), marked),
        ("直接裁剪", evidence.get("raw_number") or "无输出", evidence.get("raw")),
        ("最终读号", result["number"] or "无输出", evidence.get("selected"))]:
        picture = image_tag(image,title) if image is not None else ""
        cards += f'<section><h2>{title}</h2>{picture}<p>{html.escape(value)}</p></section>'
    ref = f"　标注号码　{html.escape(args.truth)}" if args.truth else ""
    markup = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>单图识别结果</title>
    <style>*{{box-sizing:border-box}}body{{margin:0;background:#f3f6f7;color:#132b36;font:22px "Microsoft YaHei",sans-serif;padding:32px 40px}}header{{display:flex;align-items:baseline;gap:30px;margin-bottom:24px}}h1{{font-size:34px;margin:0}}small{{color:#305f65}}main{{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:14px}}section{{background:white;padding:16px;border-top:4px solid #13786d}}h2{{font-size:21px;margin:0 0 14px}}img{{width:100%;height:305px;object-fit:contain;background:#eff3f3}}p{{font-size:19px;overflow-wrap:anywhere}}</style>
    <header><h1>单图识别结果</h1><small>YOLOv8n + HyperLPR3{ref}</small></header><main>{cards}</main></html>'''
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markup, encoding="utf-8")
    print(args.image.name, result)


if __name__ == "__main__":
    main()
