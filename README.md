<div align="center">

# Vision Is All You Need

**Object Detection, Geometric Range, Looming Time-to-Collision, and Ego-Lane Estimation for Collision Warning**

SADO (Self Autonomous Driving Operator) · CPS843 Computer Vision, Toronto Metropolitan University

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b)](paper/sado_cps843.pdf)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab)](https://www.python.org/)
[![Data](https://img.shields.io/badge/Data-KITTI-2e7d32)](https://www.cvlibs.net/datasets/kitti/)

</div>

## About

**Paper:** [sado_cps843.pdf](paper/sado_cps843.pdf)

Forward collision warning systems usually rely on radar or lidar to judge distance and closing speed, which makes
them expensive to add to small vehicles, older cars, or mobile robots. In this report, we present SADO (Self
Autonomous Driving Operator), a real-time perception pipeline that estimates object distance, time to collision
(TTC), and the vehicle's own lane from a single forward-facing camera. SADO pairs a pretrained YOLO26m detector and
an overlap tracker with projective camera geometry. To find how far away each road user is, we fuse distance
estimates from apparent object height and ground-plane contact by their inverse variance, reaching a 7.0% error
against lidar on held-out KITTI drives. To find how soon an object will be reached, we measure how fast its bounding
box grows across frames. We show that the common approach of fitting a line directly to box height produces late
warnings (+69.5% median bias), whereas fitting the inverse box height removes this bias (−1.5% bias and 11.9%
median error). To check whether an object lies in our path, we warp the road into a bird's-eye view and compare a
classical brightness filter against two segmentation networks (TwinLiteNet+ and YOLOPv2) and a hybrid of both. On
the KITTI Road benchmark, the networks reach higher F1 scores (0.855–0.865 vs. 0.821), but the classical filter is
7 to 13 times faster and tracks curved roads more accurately. With classical lanes, the full pipeline runs
at 53 fps on an AMD Radeon 8060S GPU.

<p align="center"><img src="paper/pipeline.png" width="100%" alt="SADO pipeline"></p>

## Repository layout

```
Sado-cps843/
├── paper/              the report (PDF) and the pipeline figure
├── sado/               the pipeline
│   ├── detect/         YOLO26m detector
│   ├── track/          overlap tracker
│   ├── depth/          camera model, range fusion, time to collision
│   ├── lanes/          bird's-eye view; classical, learned and hybrid lanes
│   ├── decide/         in-path check
│   ├── eval/           truth matching and lane scoring
│   ├── core/           pipeline and data types
│   ├── datasets/       KITTI loader
│   ├── sources/        video input
│   ├── viz/            overlays
│   └── cli.py          command line
├── scripts/
│   ├── evaluate/       the experiments behind each table
│   ├── visualize/      report figures and videos
│   └── setup/          KITTI download and calibration
└── tests/              unit and end-to-end tests
```

## Quick start

```bash
pip install -e ".[dev]"
pytest
python scripts/setup/fetch_kitti.py --sequences 0091
python -m sado.cli kitti data/datasets/kitti/2011_09_26/2011_09_26_drive_0091_sync --model yolo26m.pt --lane-model classical --save out.mp4
```

KITTI data and model weights are not included in this repository.