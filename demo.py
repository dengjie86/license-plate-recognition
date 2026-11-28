"""在车辆全图上定位车牌，输出最终模型的识别号码和结果页。"""
import argparse
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

from prepare_models import prepare_models

ROOT = Path(__file__).resolve().parent


def open_result_page(page):
    """Open this run's completed HTML file, preferring Chrome on Windows."""
    if os.name == "nt":
        import winreg

        app_key = r"Software\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe"
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                chrome = Path(os.path.expandvars(winreg.QueryValue(hive, app_key)))
            except OSError:
                continue
            if chrome.is_absolute() and chrome.is_file():
                subprocess.Popen([str(chrome), page.as_uri()], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
        os.startfile(str(page))
    elif not webbrowser.open(page.as_uri()):
        raise OSError("系统没有可用的浏览器")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=ROOT / "examples/case_001.jpg",
                        help="车辆照片路径，省略时使用仓库自带的蓝牌示例")
    parser.add_argument("--no-browser", action="store_true", help="仅在终端显示结果，仍保存带框结果页")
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
    print("结果已保存", output, flush=True)
    if not args.no_browser:
        try:
            open_result_page(output)
        except OSError as error:
            print(f"浏览器打开失败（{error}），可手动打开上面的文件。", file=sys.stderr)


if __name__ == "__main__":
    main()
