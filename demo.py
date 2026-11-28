"""在车辆全图上定位车牌，输出最终模型的识别号码和结果页。"""
import argparse
import webbrowser
from pathlib import Path

from prepare_models import prepare_models

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=ROOT / "examples/case_001.jpg",
                        help="车辆照片路径，省略时使用仓库自带的蓝牌示例")
    parser.add_argument("--open-result", action="store_true", help="识别后用浏览器打开结果页")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"找不到图片 {args.image}")

    from course_compare import read_image
    from show_case import write_case
    import cv2

    try:
        frame = read_image(args.image)
    except (ValueError, cv2.error):
        parser.error(f"无法读取图片 {args.image}，请使用有效的 JPG 或 PNG 照片")
    prepare_models()
    output = ROOT / "runs/demo" / (args.image.stem + ".html")
    result = write_case(frame, args.image.name, output, ROOT / "models/hyperlpr3_ctc.onnx")
    print("车牌号码", result["number"] or "未识别")
    print("车牌位置", result["box"] or "未检出")
    print("结果页面", output)
    if args.open_result and not webbrowser.open(output.as_uri()):
        parser.exit(1, f"无法自动打开浏览器，请手动打开 {output}\n")


if __name__ == "__main__":
    main()
