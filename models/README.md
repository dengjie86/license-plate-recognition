# 权重与来源

| 用途 | 文件 | 来源 |
| --- | --- | --- |
| 最终方案，定位车牌 | `ccpd_yolov8n.pt` | 从 [vehicle-recognition v1.0.0](https://github.com/xl580/vehicle-recognition/releases/tag/v1.0.0) 获取 `plate_detector.pt`，按本项目文件名保存。 |
| 角点、原版 OCR 和基础演示 | HyperLPR3 的四个 ONNX 文件 | [HyperLPR3](https://github.com/szad670401/HyperLPR) 的 `20230229` 模型包；用仓库根目录的 `python prepare_models.py` 准备。 |
| 最终方案，识别字符 | [hyperlpr3_ctc.onnx](hyperlpr3_ctc.onnx) | 以 HyperLPR3 的 `rpv3_mdict_160_r3.onnx` 为初始模型，本项目在 823 个不同号码的 CCPD 训练样本上更新末层 4,928 个参数；保留原模型的特征提取层及偏置。 |
| 早期检测器对照 | `baseline.pt` | [Koushim 的检测模型](https://huggingface.co/Koushim/yolov8-license-plate-detection/tree/main) 中的 `best.pt`，仅 `evaluate.py` 的历史实验需要。 |

最终识别权重在第 3 轮取得原验证组 45/48、补充非皖牌验证组 16/16。轮次由验证结果确定。两组测试使用同一个导出的 ONNX 文件。[选择记录](../results/ocr_selection.json)

| 文件 | SHA-256 |
| --- | --- |
| CCPD YOLOv8n 检测器 | `c969c696fb6372664b9cd0ed740e8bfb516172d6b007dbbfc0c585412015c617` |
| 微调前的 HyperLPR3 字符识别器 | `8fb08b5db2adeccf43b05006bbbf409e4659d08d72e46a62631c00ff751eaeb3` |
| 本项目微调的字符识别器 | `af53e519e1763b8714acd3a8d515739b1e1d56c7b63c433ecd7d315e28c6ea9e` |

HyperLPR 项目的协议为 [Apache-2.0](../third_party/HyperLPR-LICENSE.txt)。示例图、原始标注与用于训练的数据来自 [CCPD](https://github.com/detectRecog/CCPD)，项目附带其 [MIT 许可](../third_party/CCPD-LICENSE.txt)。YOLO 的训练和推理代码来自 [Ultralytics v8.3.179](https://github.com/ultralytics/ultralytics/tree/v8.3.179)，该版本的源码协议见 [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/v8.3.179/LICENSE)。检测权重的发布信息以表中作者页面为准。
