<div align="center">

## VID-AMTF: An Asymmetric Multi-Task Framework with Spatial Alignment and Gaussian Soft Detection-Oriented Fusion for Visible-Infrared Object Detection

[Paper](https://ieeexplore.ieee.org/document/11775854/) | [DOI](https://doi.org/10.1109/TGRS.2026.3750106) | [Repository](https://github.com/KIKYOUWY/VID-AMTF)

Yu Wan, Jie Li, Liupeng Lin, Yiliang Li, Yuzeng Chen, Zaiyan Zhang, Qiangqiang Yuan, and Liangpei Zhang

**IEEE Transactions on Geoscience and Remote Sensing (TGRS), 2026**

[Overview](#overview) | [Updates](#updates) | [Quick Start](#quick-start) | [Citation](#citation)

</div>

## Overview

This repository provides the training and evaluation framework for the paper ["An Asymmetric Multi-Task Framework with Spatial Alignment and Gaussian Soft Detection-Oriented Fusion for Visible-Infrared Object Detection"](https://ieeexplore.ieee.org/document/11775854/).

VID-AMTF is an RGB-IR detector for UAV imagery. It combines asymmetric feature extraction, cross-modal spatial alignment, and detection-oriented fusion supervision. The visible branch contributes shallow and middle features, while the infrared branch preserves deep semantic features. BSAM aligns features before fusion; MAL and S-DOFL provide feature-level regularization and auxiliary fusion supervision.

### Motivation

<p align="center">
  <img src="figures/motivation.png" width="100%" alt="VID-AMTF motivation: semantic contamination, cross-modal geometric distortion, and target cues overwhelmed by visible noise">
</p>

### Model Framework

<p align="center">
  <img src="figures/vid_amtf_framework.png" width="88%" alt="VID-AMTF asymmetric RGB-IR feature extraction, BSAM alignment, FPM detection, and S-DOFL fusion supervision">
</p>

## Updates

- **2026-11-01:** Accepted by IEEE Transactions on Geoscience and Remote Sensing (TGRS).


## Quick Start

The project provides two versions: horizontal bounding box (HBB) detection with `configs/vid_amtf.res50.yaml`, and oriented bounding box (OBB) detection with `configs/vid_amtf.obb.res50.yaml`.

### Install

Use a compatible PyTorch/torchvision installation. This framework was checked with Python 3.11, PyTorch 2.1.0+cu121, torchvision 0.16, and an RTX 4080.

```bash
pip install -r requirements.txt
```

### Train

Download and prepare the DroneVehicle training split, then configure its paths in the YAML or on the command line:

```bash
python train_net.py --num-gpus 1 --config-file configs/vid_amtf.res50.yaml DATASETS.ROOT datasets/DroneVehicle OUTPUT_DIR output/vid_amtf
```

## Citation

If you use this framework in your research, please cite:

> Y. Wan, J. Li, L. Lin, Y. Li, Y. Chen, Z. Zhang, Q. Yuan, and L. Zhang, “An Asymmetric Multi-Task Framework with Spatial Alignment and Gaussian Soft Detection-Oriented Fusion for Visible-Infrared Object Detection,” *IEEE Transactions on Geoscience and Remote Sensing*, 2026, doi: [10.1109/TGRS.2026.3750106](https://doi.org/10.1109/TGRS.2026.3750106).

```bibtex
@article{wan2026vidamtf,
  author  = {Wan, Yu and Li, Jie and Lin, Liupeng and Li, Yiliang and Chen, Yuzeng and Zhang, Zaiyan and Yuan, Qiangqiang and Zhang, Liangpei},
  title   = {An Asymmetric Multi-Task Framework with Spatial Alignment and Gaussian Soft Detection-Oriented Fusion for Visible-Infrared Object Detection},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  doi     = {10.1109/TGRS.2026.3750106},
  url     = {https://ieeexplore.ieee.org/document/11775854/}
}
```
