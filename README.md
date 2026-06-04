# VisionTDS

Official anonymous implementation of **VisionTDS: Rethinking Visual Sequence Modeling with Time Delay System Recall**.

---

## Overview

VisionTDS is a novel attention-free visual backbone that reformulates visual sequence modeling as **explicit delay-coordinate retrieval**.

Unlike Vision Transformers, which rely on dense pairwise attention, and State Space Models (SSMs), which compress history into latent recurrent states, VisionTDS directly recalls historical visual tokens from bounded lag coordinates.

The proposed architecture introduces:

- **Time Delay System (TDS) Recall**
- **Lag-aware historical retrieval**
- **Multi-directional visual scanning**
- **Adaptive feature fusion**
- **Linear sequence complexity under fixed delay horizon**

By treating scan-induced historical offsets as explicit retrieval coordinates, VisionTDS provides an interpretable and efficient alternative to dense attention and recurrent state propagation.

---

## Motivation

Current visual sequence modeling methods mainly follow two paradigms:

### Vision Transformers

Self-attention enables global token interaction but:

- Requires quadratic complexity
- Lacks explicit historical addressability
- Does not expose controllable retrieval horizons

### State Space Models

Models such as Vim and VMamba achieve linear complexity through recurrent state propagation but:

- Compress historical information into hidden states
- Do not explicitly retrieve previous visual tokens
- Make historical dependencies difficult to interpret

VisionTDS addresses these limitations by introducing explicit delay-coordinate recall.

For each token, the model retrieves a bounded set of delayed historical representations and learns lag-aware retrieval weights over them.

---

## Architecture

<p align="center">
<img src="images/visiontds_architecture.png" width="1000">
</p>

<p align="center">
<b>Figure 1.</b> Overview of VisionTDS. The architecture consists of stacked Time Delay System Recall (TDS) Blocks. Each TDS block integrates local perception, explicit delay-coordinate retrieval, and token-conditioned modulation through adaptive feature fusion. Multi-directional delay scanning further enables efficient modeling of spatial dependencies while maintaining linear sequence complexity.
</p>

### Overall Pipeline

Input Image → Patch Embedding → Stacked TDS Blocks → Global Average Pooling → Classifier

### TDS Block

Each TDS Block contains three complementary branches:

1. **Local Perception Branch** – Captures local spatial continuity through depth-wise convolution.
2. **Delay-Coordinate Recall Branch** – Retrieves historical visual tokens from bounded lag positions.
3. **Token-Conditioned Modulation Branch** – Generates adaptive channel-wise feature modulation.

The three branches are dynamically fused using learnable routing weights.

---

## Delay-Coordinate Recall

For each visual token:

1. Retrieve delayed tokens within lag horizon **L**
2. Compute lag-aware similarity scores
3. Apply delay-specific biases
4. Aggregate recalled features

Instead of attending over all tokens (O(N²)), VisionTDS only retrieves **L** historical positions per token, achieving linear complexity:

O(|S| × N × L × d)

where N = sequence length, L = delay horizon, S = scan directions, d = feature dimension.

---

## Multi-Directional Delay Integration

A 2D image has no unique sequential order.

VisionTDS performs delayed retrieval under four scan directions:

1. Row-major
2. Reverse row-major
3. Column-major
4. Reverse column-major

Each scan path generates an independent delay-coordinate representation. The outputs are fused into a unified feature.

<p align="center">
<img src="assets/multi_direction_scan.png" width="800">
</p>

---

## Key Features

- **Attention-Free**: No self-attention operation is used.
- **Explicit Historical Retrieval**: Previous tokens remain directly accessible.
- **Interpretable Dependencies**: Lag-wise retrieval weights can be visualized.
- **Linear Complexity**: Scales linearly under fixed delay horizon.
- **Efficient Backbone**: Competitive performance with fewer parameters and FLOPs.

---
# Datasets

VisionTDS is evaluated on both a large-scale benchmark dataset and a fine-grained recognition dataset.

| Dataset | Classes | Images | Resolution |
|----------|----------|----------|----------|
| ImageNet-1K | 1000 | 1.28M train / 50K val | 224×224 |
| Fruit-306 | 306 | 116,233 | 224×224 |

---

## ImageNet-1K

ImageNet-1K is used to evaluate large-scale visual recognition performance.

### Directory Structure

```text
imagenet
├── train
│   ├── n01440764
│   ├── n01443537
│   ├── ...
│
└── val
    ├── n01440764
    ├── n01443537
    ├── ...
```

### Download

Please obtain ImageNet-1K from the official website:

https://image-net.org

After downloading, place the dataset under:

```text
data/
└── imagenet/
```

### Training

```bash
torchrun \
--nproc_per_node=4 \
train.py \
--data-path data/imagenet
```

---

## Fruit-306

Fruit-306 is a large-scale fine-grained fruit recognition dataset containing 306 fruit categories and 116,233 images.

The dataset includes:

- Common fruits
- Rare fruits
- Tropical fruits
- Regional fruits
- Fine-grained subclasses

The dataset presents several challenges:

- Severe inter-class similarity
- Large intra-class variation
- Long-tail category distribution
- Real-world acquisition conditions

Examples include:

- White Grape vs Green Grape
- Lemon vs Green Lemon
- Palm Fruit vs Ita Palm Fruit
- Pomegranate vs Sweet Pomegranate

---

### Dataset Statistics

| Split | Images |
|---------|---------|
| Train | 81,223 |
| Validation | 11,488 |
| Test | 23,522 |
| Total | 116,233 |

### Class Number

```text
306 Categories
```

### Directory Structure

```text
fruit306
├── train
│   ├── apple
│   ├── avocado
│   ├── banana
│   ├── ...
│
├── val
│   ├── apple
│   ├── avocado
│   ├── banana
│   ├── ...
│
└── test
    ├── apple
    ├── avocado
    ├── banana
    ├── ...
```

### Dataset Split

The dataset is split using a 7:1:2 ratio:

| Split | Ratio |
|---------|---------|
| Train | 70% |
| Validation | 10% |
| Test | 20% |

To avoid data leakage, images from the same acquisition source are assigned to only one subset.

---

### Download

Fruit-306 will be released after the anonymous review period.

Current status:

```text
Dataset Release: Coming Soon
```

---

### Training

```bash
torchrun \
--nproc_per_node=4 \
train.py \
--data-path data/fruit306
```

---

## Data Preprocessing

All experiments use the same preprocessing pipeline.

### Training

```python
RandomResizedCrop(224)
RandomHorizontalFlip()
RandAugment()
RandomErasing()
Normalize()
```

### Evaluation

```python
Resize(256)
CenterCrop(224)
Normalize()
```

---

## Dataset Benchmark

| Dataset | Top-1 Accuracy |
|----------|----------|
| ImageNet-1K | 80.52 |
| Fruit-306 | 73.87 |

VisionTDS achieves competitive performance on both large-scale recognition and fine-grained visual classification benchmarks.


# Installation
## Hardware

All experiments were conducted using:

- 4 × NVIDIA A100 80GB GPUs
- CUDA 12.1
- PyTorch 2.2

Training is implemented using Distributed Data Parallel (DDP).

## Clone Repository

```bash
git clone https://github.com/anonymous/VisionTDS.git
cd VisionTDS
```
## Create Environment
```bash
conda create -n visiontds python=3.10
conda activate visiontds
```
## Install Dependencies
```bash
pip install -r requirements.txt
```
## Requirements

### Environment

- Ubuntu 22.04
- CUDA 12.1
- Python 3.10
- PyTorch 2.2+

### Install

```bash
conda create -n visiontds python=3.10 -y
conda activate visiontds

pip install -r requirements.txt
```

### requirements.txt

```txt
torch>=2.2.0
torchvision>=0.17.0

timm>=1.0.0
einops>=0.7.0

numpy>=1.24.0
scipy>=1.10.0

opencv-python>=4.8.0
Pillow>=10.0.0

matplotlib>=3.8.0
seaborn>=0.13.0

scikit-learn>=1.4.0

pyyaml>=6.0
tqdm>=4.66.0

fvcore>=0.1.5
thop>=0.1.1

tensorboard>=2.16.0

wandb>=0.17.0
```

### Verify Installation

```bash
python -c "import torch;print(torch.__version__)"
```

Expected output:

```text
2.2.x
```
