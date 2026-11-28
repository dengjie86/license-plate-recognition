# 多媒体技术实践 · 车牌识别

输入一张车辆照片，YOLOv8n 定位一块车牌，HyperLPR3 预测四角，OpenCV 做透视校正，最后用微调过的 HyperLPR3 读出完整车号。项目面向普通七位蓝牌和新能源八位绿牌。最终方案在原测试组读对 **76/96**，在另行留出的测试组读对 **82/96**。

[实验报告（Word）](docs/车牌识别实验报告.docx) · [项目展示（PowerPoint）](docs/车牌识别项目展示.pptx) · [实验结果与错例](docs/实验结果.md) · [逐图记录](results/) · [权重来源与校验值](models/README.md)

![车牌识别示例：从车辆原图、定位框到两种裁片和输出号码](docs/screenshots/case_001.png)

## 从一张图片开始

在 Windows 10/11 x64 上，下载并解压项目，双击根目录的 `run_demo.cmd`。在弹出的窗口中选择一张车辆照片，点击“打开”。窗口默认显示 `examples` 中的示例，也可以浏览到桌面或其他文件夹选择自己的图片。

识别完成后，终端会打印车牌号码、定位框坐标（左、上、右、下）和结果文件的路径，同时打开本次图片的结果页。Windows 优先使用已注册的 Chrome，其余情况使用系统默认程序。网页顶部显示车号，下方显示原图、检测框和裁片。选图模式下，终端会保留结果，按 Enter 键结束。首次运行会联网准备 Python 3.11、CPU 推理依赖和缺少的模型，之后复用项目目录下的环境。

如果移动或重命名了项目文件夹，照常运行 `run_demo.cmd` 即可。启动器会检查 Python 是否指向当前目录，必要时重新绑定并复用已有依赖。

在 PowerShell 中可以直接运行，也可以指定自己的照片。

```powershell
.\run_demo.cmd
.\run_demo.cmd "D:\照片\车辆.jpg"
```

例如，选择 `case_001.jpg` 后，最终读号为 **皖AC3H07**，对应的结果页是 `runs/demo/case_001.html`。命令行测试时可加 `--no-browser` 只看终端输出。三张示例的参考车号见[标注清单](examples/manifest.csv)。

**已有 Python 3.11 环境**（例如本机的 `cv311`）可直接运行：

```powershell
python demo.py
python demo.py "D:\照片\车辆.jpg"
```

手动配置 Python 环境时，用 `python -m pip install -r requirements.txt` 安装依赖。如果新装的 Windows 在加载 ONNX Runtime 时提示缺少 Visual C++ DLL，请安装 [Microsoft Visual C++ x64 运行库](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)。[ONNX Runtime 的 Windows 要求](https://onnxruntime.ai/docs/install/#requirements)

### 其他课程测试

```powershell
# 基础复现：用 HyperLPR3 的完整预训练流程识别一张图
python basic_demo.py examples/case_001.jpg

# 获取最终模型的 JSON 输出，含号码、定位框和置信度
python recognize.py examples/case_001.jpg --ocr-weights models/hyperlpr3_ctc.onnx

# 课程 A/B：同一组图、同一组原始权重，记录识别结果和 CPU 耗时
python course_compare.py examples/manifest.csv --output runs/demo_ab.csv
```

如果已在本地保存上游权重，可用 `python prepare_models.py --help` 查看离线导入参数。视频文件和摄像头也可使用同一套权重逐帧识别。每帧结果写为一行 UTF-8 JSON，`frame` 从 0 开始。

```powershell
python recognize_stream.py --video demo.mp4 --ocr-weights models/hyperlpr3_ctc.onnx --output runs/video.jsonl
python recognize_stream.py --camera 0 --max-frames 100 --ocr-weights models/hyperlpr3_ctc.onnx --output runs/camera.jsonl
```

## 课程 A/B 与微调结果

A 直接识别 YOLO 检测框；B 增加四角校正，在原裁片及校正裁片中按车牌格式和识别置信度选择输出。展示 PPT 和课程截图记录这次 A/B 实验。报告还包括两次微调的对照结果，以及 3 张自摄车辆原图的独立测试，整牌读对 3/3。所有准确率均按整牌完全匹配计算，漏检、空输出和单字符错误均计错。

| 测试内容 | 数据 | 对照 | 改动后 |
| --- | --- | ---: | ---: |
| 课程 A/B，原裁片 → 校正与候选选择 | 原 96 张 | 51/96（53.13%） | 75/96（78.13%） |
| 只微调 YOLO 检测器 | 原 96 张 | 75/96 | 73/96 |
| 固定原检测器，微调 OCR 字符识别层 | 原 96 张 | 75/96 | **76/96（79.17%）** |
| 同一组 OCR 权重 | 新留出 96 张 | 77/96 | **82/96（85.42%）** |

两组各含 48 张蓝牌、48 张绿牌。新组的 24 张非皖牌中，原识别器读对 20 张，微调后为 19 张。历史 A/B 的单图 CPU 耗时中位数为 A 535.8 ms、B 461.1 ms，计时对应当次设备与运行条件。[A/B 的 96 条原始记录](results/course_ab.csv) · [OCR 逐图预测](results/ocr_comparison.csv)

## 恢复完整测试集与训练

从 [CCPD 官方数据页](https://github.com/detectRecog/CCPD) 获取 `CCPD2019.tar.xz` 和 `CCPD2020.zip`，放在仓库根目录。以下命令从压缩包恢复课程实验的同一批样本，清单保留来源和标注。

```powershell
python prepare_course_samples.py
python course_compare.py "runs/课程实践/测试样本/manifest.csv" --output runs/course_ab.csv
```

两项微调均以训练集拟合参数、验证集选权重，整牌结果用留出的测试组计算。复现训练才需要下面的命令，最终 OCR 权重已随仓库提供。

```powershell
# 检测器：500 个训练车牌、5 轮；使用 CPU 时可加 --device cpu
python prepare_finetune.py
python finetune_detector.py train
python finetune_detector.py compare

# OCR：823 个训练车牌，只更新字符识别的末层投影
python -m pip install --no-deps --target .local/ocr-tools onnx==1.17.0
python prepare_ocr.py
python finetune_ocr.py train
python finetune_ocr.py compare
```

OCR 数据准备复用 `prepare_finetune.py` 生成的训练清单，可以跳过检测器训练。原识别器可通过省略 `--ocr-weights` 调用；固定检测权重的课程 A/B 一直使用原识别器。早期检测权重对比可依次运行 `python prepare_models.py --include-baseline` 和 `python evaluate.py --output runs/historic.csv`。

## 代码入口

| 文件 | 实现内容 |
| --- | --- |
| [demo.py](demo.py) | 使用最终模型试跑示例或自己的照片，并保存带定位框的结果页 |
| [recognize.py](recognize.py) | 图像解码、单车牌定位、裁剪、四角校正、字符识别及结果选择 |
| [basic_demo.py](basic_demo.py) / [show_case.py](show_case.py) / [recognize_stream.py](recognize_stream.py) | 基础示例、可视化和视频输入 |
| [course_compare.py](course_compare.py) / [prepare_course_samples.py](prepare_course_samples.py) | 同图同权重的配对计时、测试样本与标注恢复 |
| [finetune_detector.py](finetune_detector.py) / [finetune_ocr.py](finetune_ocr.py) | 检测器与字符识别层的训练、验证、测试 |
| [AGENTS.md](AGENTS.md) | 采样范围、识别参数、训练和验证细节 |
