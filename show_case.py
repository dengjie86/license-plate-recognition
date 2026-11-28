"""Save a self-contained result page showing the exact images passed to OCR."""
import argparse
import base64
import html
from pathlib import Path

from course_compare import read_image
from recognize import ROOT, PlateReader
import cv2


def image_tag(image, label, image_format):
    ok, buf = cv2.imencode("." + image_format, image)
    if not ok:
        raise ValueError("Could not encode image.")
    data = base64.b64encode(buf).decode("ascii")
    return f'<img src="data:image/{image_format};base64,{data}" alt="{label}">'


def write_case(frame, filename, output, ocr_weights=None, truth=""):
    evidence = {}
    result = PlateReader(ROOT / "models/ccpd_yolov8n.pt", ocr_weights).recognize(frame, artifacts=evidence)
    marked = frame.copy()
    if result["box"]:
        x1, y1, x2, y2 = result["box"]
        thickness = max(4, round(max(frame.shape[:2]) / 180))
        cv2.rectangle(marked, (x1, y1), (x2-1, y2-1), (60, 230, 80), thickness)
    cards = ""
    for title, value, image, image_format in [
        ("车辆原图", filename, frame, "jpeg"),
        ("YOLOv8n 定位", str(result["box"] or "未检出"), marked, "jpeg"),
        ("直接裁剪", evidence.get("raw_number") or "无输出", evidence.get("raw"), "png"),
        ("最终读号", result["number"] or "无输出", evidence.get("selected"), "png")]:
        picture = image_tag(image, title, image_format) if image is not None else ""
        cards += f'<section><h2>{title}</h2>{picture}<p>{html.escape(value)}</p></section>'
    ref = f"　标注号码　{html.escape(truth)}" if truth else ""
    number = result["number"] or ("未读出号码" if result["box"] else "未检出车牌")
    markup = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>单图识别结果</title>
    <style>
    *{{box-sizing:border-box}} body{{margin:0;background:#f3f6f7;color:#132b36;font:22px "Microsoft YaHei",sans-serif;padding:32px 40px}}
    header{{display:flex;flex-wrap:wrap;align-items:baseline;gap:10px 28px;margin-bottom:24px}} h1{{font-size:30px;margin:0}} strong{{color:#075e54}} small{{color:#305f65}}
    main{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}} section{{background:white;padding:16px;border-top:4px solid #13786d}}
    h2{{font-size:21px;margin:0 0 14px}} img{{width:100%;height:305px;object-fit:contain;background:#eff3f3}} p{{font-size:19px;overflow-wrap:anywhere}}
    @media(max-width:960px){{main{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
    @media(max-width:600px){{body{{padding:16px}} main{{grid-template-columns:1fr}}}}
    </style>
    <header><h1>识别结果　<strong>{html.escape(number)}</strong></h1><small>YOLOv8n + HyperLPR3{ref}</small></header>
    <main>{cards}</main></html>'''
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markup, encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--truth", default="", help="Optional reference for display only")
    parser.add_argument("--ocr-weights", type=Path, help="Use a fine-tuned HyperLPR3 ONNX recognizer.")
    args = parser.parse_args()
    result = write_case(read_image(args.image), args.image.name, args.output, args.ocr_weights, args.truth)
    print(args.image.name, result)


if __name__ == "__main__":
    main()
