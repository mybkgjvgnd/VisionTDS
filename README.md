# VisionTDS

Official anonymous implementation of **VisionTDS: Rethinking Visual Sequence Modeling with Time Delay System Recall**.

VisionTDS is an attention-free visual backbone based on Time Delay System (TDS) recall. It models visual dependencies through bounded delayed retrieval over ordered visual tokens, using lag-aware weights to selectively recall useful historical representations within a fixed lag horizon.

## Highlights

- Attention-free visual backbone
- Explicit delay-coordinate recall
- Multi-directional delayed scanning
- Adaptive feature fusion
- Linear sequence complexity under a fixed delay horizon

## Results

| Dataset | Top-1 Acc. | Params | FLOPs |
|---|---:|---:|---:|
| ImageNet-1K | 80.52 | 19.86M | 3.8G |
| Fruit-306 | 73.87 | 19.86M | 3.8G |

## Code Release

This repository is released for anonymous review. The complete training and evaluation code will be progressively updated.
