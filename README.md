# REVIS: Risk-Constrained Expert Revision for Online Video Instance Segmentation

![REVIS_main](E:\uni\code\REVIS\REVIS\assessts\REVIS_main.png)

## Overview

Query-based online video instance segmentation carries object queries across frames. After occlusion, fast motion, or appearance change, those queries can drift from the current object. Applying a correction to every query can raise average accuracy, but it can also overwrite well-aligned queries and introduce new errors.

**REVIS** is a risk-constrained decision framework for online video instance segmentation. It estimates the gain and the risk of a temporal correction and a visual correction, then selects one of four actions: **NONE**, **TEMPORAL**, **VISUAL**, or **BOTH**. A revision is applied only when the predicted risk stays below a threshold. REVIS sits between tracking and segmentation on a frozen PMT decoder (DINOv2 ViT-L) and does not replace native query propagation or memory update.

## Installation

If you don't have Conda installed, install Miniconda and restart your shell:

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

Then create the environment, activate it, and install the dependencies.

`requirements.txt` pins Python packages used by this repository. It does **not** pin PyTorch, torchvision, or Detectron2 — install builds that match your local CUDA (or CPU) stack. See [PyTorch](https://pytorch.org/) and [Detectron2](https://detectron2.readthedocs.io/en/latest/tutorials/install.html).

```bash
conda create -n revis python
conda activate revis
pip install torch torchvision
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
pip install git+https://github.com/cocodataset/panopticapi.git
python3 -m pip install -r requirements.txt
```

[Weights & Biases](https://wandb.ai/) (wandb) is used for experiment logging. To enable wandb, log in to your account:

```bash
wandb login
```

## Data preparation

[Download and prepare the datasets.](datasets/README.md)

## Usage

### Evaluation

To evaluate a trained REVIS model, prepare the datasets as above and provide a checkpoint with `MODEL.WEIGHTS`.

**Video instance segmentation** (YouTube-VIS / OVIS):

```bash
python train_net_video.py \
  --num-gpus 1 \
  --config-file configs/paper/ytvis21.yaml \
  --eval-only MODEL.WEIGHTS /path/to/weight.pth \
  MODEL.BACKBONE.TEST.WINDOW_SIZE 1 \
  OUTPUT_DIR /path/to/output
```

Use `configs/paper/ytvis19.yaml` or `configs/paper/ovis.yaml` for YouTube-VIS 2019 and OVIS.

**Video panoptic segmentation** (VIPSeg):

```bash
python train_net_video.py \
  --num-gpus 1 \
  --config-file configs/paper/vipseg.yaml \
  --eval-only MODEL.WEIGHTS /path/to/weight.pth \
  MODEL.BACKBONE.TEST.WINDOW_SIZE 1 \
  OUTPUT_DIR /path/to/output
```

**Video semantic segmentation** (VSPW):

```bash
python train_net_video.py \
  --num-gpus 1 \
  --config-file configs/paper/vspw.yaml \
  --eval-only MODEL.WEIGHTS /path/to/weight.pth \
  MODEL.BACKBONE.TEST.WINDOW_SIZE 1 \
  OUTPUT_DIR /path/to/output
```

🔧 Replace `/path/to/weight.pth` with the path to the checkpoint to evaluate.  
🔧 Replace `/path/to/output` with the path to the output folder.  
🔧 Change the value of `--num-gpus` to the number of GPUs available to you.

### Training

To train REVIS, initialize from a frozen-encoder checkpoint and run:

```bash
python3 train_net_video.py \
  --num-gpus 1 \
  --config-file configs/paper/ytvis21.yaml \
  MODEL.WEIGHTS /path/to/init.pth \
  MODEL.BACKBONE.TEST.WINDOW_SIZE 1 \
  OUTPUT_DIR /path/to/output
```

Replace `/path/to/init.pth` with the initialization checkpoint. Replace `/path/to/output` with the directory where training logs and checkpoints should be written.

Paper configs:

| Task | Dataset | Config |
| ---- | ------- | ------ |
| VIS | YouTube-VIS 2019 | `configs/paper/ytvis19.yaml` |
| VIS | YouTube-VIS 2021 | `configs/paper/ytvis21.yaml` |
| VIS | OVIS | `configs/paper/ovis.yaml` |
| VPS | VIPSeg | `configs/paper/vipseg.yaml` |
| VSS | VSPW | `configs/paper/vspw.yaml` |

Ablations on YouTube-VIS 2021: `configs/ablation/ytvis21_temporal.yaml`, `ytvis21_visual.yaml`, `ytvis21_risk_010.yaml`, `ytvis21_risk_020.yaml`.

## Demo

```bash
python tools/demo/video_demo.py \
  --config-file configs/paper/ytvis21.yaml \
  --input /path/to/images_folder \
  --output /path/to/output \
  --opts MODEL.WEIGHTS /path/to/weight.pth
```

## Upcoming Features

```
- [x] Inference code
- [x] Training code
- [x] Evaluation code
- [x] Visualization code
```

## Citation

If you find this work useful in your research, please cite it using the BibTeX entry below:

```BibTeX
@article{revis,
  title     = {{REVIS}: Risk-Constrained Expert Revision for Online Video Instance Segmentation},
  journal   = {IEEE Transactions on Multimedia},
}
```

## Acknowledgements

This project builds upon code from the following libraries and repositories:
- [PMT](https://github.com/tue-mps/pmt) (MIT License)
- [EoMT](https://github.com/tue-mps/eomt) (MIT License)
- [Detectron2](https://github.com/facebookresearch/detectron2) (Apache-2.0 License)
- [Mask2Former](https://github.com/facebookresearch/Mask2Former) (Apache-2.0 License)
- [MinVIS](https://github.com/NVlabs/MinVIS) (Nvidia Source Code License-NC)
- [CAVIS](https://github.com/Seung-Hun-Lee/CAVIS) (MIT License)
- [DVIS++](https://github.com/zhang-tao-whu/DVIS_Plus) (MIT License)
- [Hugging Face Transformers](https://github.com/huggingface/transformers) (Apache-2.0 License)
- [PyTorch Image Models (timm)](https://github.com/huggingface/pytorch-image-models) (Apache-2.0 License)
