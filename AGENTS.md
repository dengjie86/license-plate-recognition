# 车牌识别实验

- 本机使用 Miniforge 的 `cv311` 环境。项目目录 `.local/packages` 提供 `ultralytics==8.3.179` 和 `hyperlpr3==0.1.3` 两个本地包；PyTorch、OpenCV 和 ONNX Runtime 使用该环境已有的版本。
- 在 `cv311` 中运行 `python demo.py` 测试随仓示例，或运行 `python demo.py "图片路径"` 测试自己的照片。演示使用最终 OCR 权重，自动准备依赖的模型，在终端显示车号和框坐标，并将带框结果页保存到 `runs/demo/`。
- Windows x64 的 `run_demo.cmd` 在无参数时先弹出选图窗口，选定后调用 `demo.py` 在终端打印号码、定位框与文件路径，并优先用已注册的 Chrome 显示刚保存的 HTML。选图模式下按 Enter 键结束。传入图片路径可直接测试，`--no-browser` 可用于纯终端或批处理。
- 单图识别实现在 `recognize.py`。YOLOv8n 在全图定位单块车牌，HyperLPR3 在候选区域内寻找四角，OpenCV 做透视变换，HyperLPR3 的 `PPRCNNRecognitionORT` 读取字符。角点不可靠时使用原始车牌框。
- 检测输入尺寸为 416，置信度阈值为 0.25。在原框及两种边距的四角校正图上读号，优先选符合普通七位或新能源八位格式且识别置信度较高的结果。这些设置按验证样本的整牌正确数选择。
- [CCPD 车牌检测权重](https://github.com/xl580/vehicle-recognition/releases/tag/v1.0.0) 中的 `plate_detector.pt` 对应 `models/ccpd_yolov8n.pt`。只有做对照实验时才需要把 [旧版检测权重](https://huggingface.co/Koushim/yolov8-license-plate-detection/tree/main) 的 `best.pt` 存为 `models/baseline.pt`。HyperLPR3 的 ONNX 模型在用户目录 `.hyperlpr3/20230229/onnx` 中。也可用 `python prepare_models.py` 单独获取并校验权重，离线导入参数见 `--help`。
- 将 `CCPD2019.tar.xz` 和 `CCPD2020.zip` 放在项目根目录。`evaluate.py` 从压缩包抽取样本，按真实号码去重。CCPD2019 的抽样范围为归档顺序下的前 400 张 `ccpd_fn` 图片。CCPD2020 使用官方绿牌验证和测试目录。两个子集分别保留 24 张验证图、48 张测试图，首次抽测的 6 个号码单列。
- 在项目目录运行 `& 'D:\Environment\Miniforge3\envs\cv311\python.exe' .\evaluate.py --output '.\runs\分步方案对照\逐图结果.csv'` 复核。整牌所有字符相同计为正确，漏检和空输出均计入分母。评估时只在预测完成后读取真实车号、计算框 IoU。
- 课程 A/B 实验在同一套 CCPD 检测权重、416 输入尺寸和 0.25 阈值下运行。A 直接识别原框，B 增加校正与候选选择。`course_compare.py` 对每张图交替运行 A/B，热身后记录单图 CPU 耗时。`show_case.py` 输出真实原图、模型框、原裁片及最终选用裁片的本地结果页。
- YOLOv8n 检测微调使用 CCPD2019 官方 train.txt 内的 250 张 CCPD-Base 图和 CCPD2020 官方 train 内的 250 张绿牌图。蓝牌候选来自归档中前 1,200 张符合官方训练清单的图，两组均按种子 20261122 抽取。排除全部 150 个已保留号码并核对图像 SHA-256。沿用原 48 张验证图选择权重，原 96 张测试图仅用于最终比较。
- 在 `cv311` 下依次运行 `python prepare_finetune.py`、`python finetune_detector.py train`、`python finetune_detector.py compare`。训练继承检测模型的完整结构和权重，冻结前 10 个模块，使用 AdamW、初始学习率 0.00015、416 输入、batch 8、5 轮和 GPU 0。按验证集的 Ultralytics 检测 fitness 选择 best.pt，HyperLPR3 权重和读号规则固定。输出位于 `runs/detector_finetune/yolov8n_full_transfer/`。重复训练时传入新的 `--name`，并在比较时使用同名参数。
- 字符识别微调使用原 CCPD 检测权重。先准备上述检测数据与课程测试清单，再依次运行 `python prepare_ocr.py`、`python finetune_ocr.py train`、`python finetune_ocr.py compare`。训练脚本读取 ONNX 图需要 `onnx==1.17.0`，可通过 `python -m pip install --no-deps --target .local/ocr-tools onnx==1.17.0` 安装到项目目录。推理只需要已有的 ONNX Runtime。
- OCR 使用 823 张不同车牌的官方训练图。按省份样本数的平方根倒数加权抽样，对原识别器末层字符投影做 CTC 微调，固定特征提取网络和类别偏置。训练时使用标注框和四角构造裁片，验证和测试只使用预测框及预测角点。以原 48 张和新增 16 张非皖牌验证图选择轮次。两组测试各 96 张，新组按蓝牌、绿牌各取 36 张皖牌和 12 张其他省份车牌。照片哈希、车号及划分保存在 `runs/ocr_finetune/manifest.csv`。

- 仓库发布版的最终模型组合为原检测权重和 `models/hyperlpr3_ctc.onnx`。在 `recognize.py`、`show_case.py` 或 `recognize_stream.py` 传入 `--ocr-weights models/hyperlpr3_ctc.onnx`；原课程对照继续使用原 OCR。
- 全新克隆可用 `examples/manifest.csv` 试跑 3 图 A/B。将两份原始压缩包放在根目录后，`python prepare_course_samples.py` 可独立恢复课程 96 图和 6 个初测号码。检测器训练与验证接受 `--device cpu` 或 `--device 0`。已发布的历史指标位于 `results/`，报告和展示位于 `docs/`。
