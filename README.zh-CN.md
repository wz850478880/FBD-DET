# FBD-DET：面向遥感小目标检测的前景—背景解耦检测器

本仓库为 **FBD-DET** 的开源实现。该方法基于 Ultralytics YOLO 代码框架和 YOLO12n 风格基线，面向复杂遥感场景中的小目标、弱纹理目标和背景干扰问题设计。

FBD-DET 主要包含三个模块：

- **TBDS**：强化小目标边界与细粒度响应；
- **DSI / SSDI**：利用跨层语义差异进行多尺度交互；
- **FBDR**：通过前景—背景解耦重校准抑制复杂背景误响应。

核心模型配置文件为：

```text
ultralytics/cfg/models/12/yolo12-FBD-DET.yaml
```

## 目录结构

```text
FBD-DET/
├── ultralytics/
│   ├── cfg/models/12/yolo12-FBD-DET.yaml    # FBD-DET 网络结构
│   ├── nn/extra_modules/                    # TBDS、DSI/SSDI、FBDR 模块
│   └── nn/tasks.py                          # 自定义模块注册与解析
├── dataset/                                 # 数据集 YAML 模板
├── train.py                                 # 训练入口
├── val.py                                   # 验证与论文指标统计
├── detect.py                                # 推理入口
├── requirements.txt                         # 额外依赖
└── LICENSE                                  # AGPL-3.0
```

## 环境安装

建议使用独立 Conda 环境：

```bash
conda create -n fbddet python=3.10 -y
conda activate fbddet

# 根据 CUDA 版本安装 PyTorch：
# https://pytorch.org/get-started/locally/

pip install -e .
pip install -r requirements.txt
```

论文实验使用的输入尺寸为 `640 x 640`。复现实验结果时，请保持数据划分、训练轮数和评价协议一致。

## 数据集准备

论文实验使用：

- AI-TOD
- DIOR
- VisDrone2019-DET

由于数据集版权限制，本仓库不直接提供数据。请从官方渠道下载数据集，并转换为 YOLO 检测格式：

```text
DATASET_ROOT/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

然后修改 `dataset/` 目录下的 YAML 文件：

```text
dataset/AI-TOD-local.yaml
dataset/dior.yaml
dataset/myVisDrone.yaml
```

将其中的 `/path/to/...` 替换为本机数据集路径即可。

## 训练

```bash
python train.py ^
  --model ultralytics/cfg/models/12/yolo12-FBD-DET.yaml ^
  --data dataset/AI-TOD-local.yaml ^
  --imgsz 640 ^
  --epochs 500 ^
  --batch 16 ^
  --device 0
```

Linux/macOS 可将换行符 `^` 替换为 `\`。

## 验证

```bash
python val.py ^
  --weights runs/train/exp/weights/best.pt ^
  --data dataset/AI-TOD-local.yaml ^
  --imgsz 640 ^
  --batch 1 ^
  --device 0
```

验证脚本会输出参数量、FLOPs、推理速度、类别 AP 和平均精度，并在验证结果目录下保存 `paper_data.txt`。

## 推理

```bash
python detect.py ^
  --weights runs/train/exp/weights/best.pt ^
  --source path/to/images_or_video ^
  --imgsz 640 ^
  --conf 0.30 ^
  --device 0
```

## 权重与实验日志

`.pt` 权重、数据集、`runs/` 日志和大体积预测文件未纳入 Git 仓库。若需要公开训练权重，建议通过 GitHub Releases、Zenodo 或其他长期可访问平台发布，并在 README 中补充下载链接。

## 引用

论文正式发表后，请更新并使用如下引用格式：

```bibtex
@article{wang2026fbddet,
  title   = {FBD-DET: Foreground--Background Decoupled Detector for Remote Sensing Small Object Detection},
  author  = {Wang, Zi},
  journal = {To appear},
  year    = {2026}
}
```

## 许可

本项目基于 Ultralytics YOLO 框架开发，继承原项目的 GNU Affero General Public License v3.0。详细信息见 `LICENSE`。
