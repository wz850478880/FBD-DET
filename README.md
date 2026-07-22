# FBD-DET: Foreground--Background Decoupled Detector for Remote Sensing Small Objects

This repository contains the official implementation of **FBD-DET**, a lightweight remote-sensing small-object detector built on the Ultralytics YOLO codebase and a YOLO12n-style baseline.

FBD-DET is designed for dense, low-contrast, and cluttered remote-sensing scenes. The model introduces three modules:

- **TBDS**: target-aware boundary detail strengthening for tiny-object cues.
- **DSI / SSDI**: semantic difference interaction for multi-scale feature refinement.
- **FBDR**: foreground--background decoupled recalibration for suppressing confusing background responses.

The main model configuration is:

```text
ultralytics/cfg/models/12/yolo12-FBD-DET.yaml
```

## Repository structure

```text
FBD-DET/
├── ultralytics/
│   ├── cfg/models/12/yolo12-FBD-DET.yaml    # FBD-DET model definition
│   ├── nn/extra_modules/                    # TBDS, DSI/SSDI, and FBDR modules
│   └── nn/tasks.py                          # model parser registration for custom modules
├── dataset/                                 # dataset YAML templates
├── train.py                                 # training entry
├── val.py                                   # validation and paper-metric summary
├── detect.py                                # inference entry
├── requirements.txt                         # additional dependencies
└── LICENSE                                  # AGPL-3.0 inherited from Ultralytics
```

## Installation

We recommend creating a fresh Python environment.

```bash
conda create -n fbddet python=3.10 -y
conda activate fbddet

# Install PyTorch according to your CUDA version:
# https://pytorch.org/get-started/locally/

pip install -e .
pip install -r requirements.txt
```

The experiments in the paper were conducted with input size `640 x 640`. Please keep the dataset split and evaluation protocol consistent when reproducing the reported results.

## Datasets

The paper evaluates FBD-DET on:

- AI-TOD
- DIOR
- VisDrone2019-DET

For copyright and licensing reasons, datasets are not redistributed in this repository. Download them from the official dataset providers and organize them in YOLO detection format:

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

Then edit the corresponding YAML files in `dataset/`:

```text
dataset/AI-TOD-local.yaml
dataset/dior.yaml
dataset/myVisDrone.yaml
```

Replace `/path/to/...` with your local dataset path.

## Training

Train FBD-DET from the YAML model definition:

```bash
python train.py \
  --model ultralytics/cfg/models/12/yolo12-FBD-DET.yaml \
  --data dataset/AI-TOD-local.yaml \
  --imgsz 640 \
  --epochs 500 \
  --batch 16 \
  --device 0
```

For VisDrone or DIOR, replace `--data` with the corresponding dataset YAML.

## Validation

Validate a trained checkpoint:

```bash
python val.py \
  --weights runs/train/exp/weights/best.pt \
  --data dataset/AI-TOD-local.yaml \
  --imgsz 640 \
  --batch 1 \
  --device 0
```

The script prints FLOPs, parameter count, speed, class-wise AP, and mean metrics. It also writes a `paper_data.txt` file under the validation output directory.

## Inference

```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source path/to/images_or_video \
  --imgsz 640 \
  --conf 0.30 \
  --device 0
```

## Pretrained weights and experiment logs

Large files such as `.pt` checkpoints, prediction JSON files, datasets, and `runs/` logs are intentionally excluded from Git. If pretrained weights are released, we recommend uploading them as GitHub Releases, Zenodo records, or another persistent artifact repository, and linking them here.

## Citation

If this repository helps your research, please cite the corresponding paper after publication.

```bibtex
@article{wang2026fbddet,
  title   = {FBD-DET: Foreground--Background Decoupled Detector for Remote Sensing Small Object Detection},
  author  = {Wang, Zi},
  journal = {To appear},
  year    = {2026}
}
```

## Acknowledgements and license

This project is built on the Ultralytics YOLO framework. The original codebase is licensed under the GNU Affero General Public License v3.0, and this derivative repository keeps the same license. Please see `LICENSE` for details.
