# Cross-Patch Guided Reconstruction with Graph Contrastive Learning for Smartphone-Based Early Parkinson’s Disease Detection

---

## Overview

Deep learning models for time-series analysis often rely on large amounts of labeled data. However, obtaining high-quality annotations for real-world sensing signals is expensive and time-consuming.

To address this issue, CGR-GCL introduces a self-supervised representation learning framework that exploits intrinsic temporal structures without requiring labels during pre-training.

The main components include:

- **RGB-guided multi-scale masking module**
- **Reconstruction module**
- **Dual-granularity contrastive module**

The framework learns robust representations that can be transferred to downstream classification tasks.

---

## Environment

The experiments are conducted under the following environment:

### Operating System

- Windows 10

### Python

- torch==2.6.0
- torchvision==0.21.0
- torchaudio==2.6.0
- torch-geometric==2.8.0
- numpy==2.2.6
- scipy==1.15.3
- pandas==2.3.3
- scikit-learn==1.7.2
- matplotlib==3.10.9
- einops==0.8.2
- timm==1.0.26
- h5py==3.16.0
- wfdb==4.3.1
- thop==0.1.1
