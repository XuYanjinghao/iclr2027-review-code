# Anonymous code snapshot for ICLR 2027 review

This snapshot contains the research source code, training and evaluation configurations, and environment specification for the submitted paper. It has no Git history or author account metadata.

## Anonymous project website

[Open the anonymous project website](https://anonymous.4open.science/w/arpg-review-homepage-D89E/) for robot demonstrations, the interactive action-space explanation, and experimental results.

## Setup

Create the environment from `environment.yml`, obtain the third-party datasets and model checkpoints under their respective licenses, then replace `/path/to/workspace` placeholders in local configuration files with paths on your machine. No raw restricted human videos, collected robot data, model weights, experiment logs, or tracker credentials are distributed in this review snapshot.

The main pipeline is organized under `dataset/` (conversion and preprocessing), `models/v3/` (action representation and generation), `train/` (training), `infer/` and `dex_runtime/` (inference and evaluation), and `configs/` (configuration). Hardware-specific deployment code is under `real_robot_deployment/`; its external robot assets are not included. Third-party software within this snapshot retains its original attribution and license files.
