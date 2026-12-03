# Lab 13 — Vision Transformer (ViT) vs. CNN

Inductive bias, patch shuffling and self-attention dynamics on a 4-class CIFAR-10 subset, in PyTorch.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alisherahmad/<REPO-NAME>/blob/main/ICV_LAB13_032.ipynb)

| Roll no. | d1 | d2 | Seed = 10·d1 + d2 |
|---|---|---|---|
| `FA23-BAI-032` | 3 | 2 | **32** |

## What it does
1. **Data:** CIFAR-10 classes *airplane, automobile, bird, cat*. 2,000 training images (500 per class) and 500 test images (125 per class), sampled with the personal seed.
2. **Model A: CNN.** 3 × (Conv3×3 → ReLU → MaxPool2), with 32/64/128 channels, then flatten and a linear head.
3. **Model B: Mini-ViT.** 4×4 patches give 64 tokens, D = 32, 2 pre-norm Transformer encoder blocks, 2 heads, MLP 64, a `[CLS]` token and learnable positional embeddings.
4. **Training:** 10 epochs on clean images. AdamW (lr 1e-3, OneCycle), batch 64, horizontal-flip augmentation. Both models use the same seed and data order.
5. **Corrupted test set:** every test image is split into a 4×4 grid of 8×8 blocks, and the blocks are randomly permuted.
6. **Extra ablations:** a ViT with `E_pos = 0`, and a CNN with a global-average-pooling head.

## Results (seed 32)

| Metric | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total trainable parameters | 101,444 | 20,964 |
| Training time (10 epochs, CPU) | 8.9 s | 9.2 s |
| Accuracy, original test set (%) | 76.00 | 67.80 |
| Accuracy, patch-shuffled test set (%) | 48.20 | 66.20 |
| **Accuracy drop (Δ%)** | **27.80** | **1.60** |

**Ablations**

| Model | Original (%) | Shuffled (%) | Δ |
|---|---|---|---|
| Mini-ViT, `E_pos = 0` | 64.60 | 64.60 | 0.00 |
| CNN with GAP head | 69.20 | 57.00 | 12.20 |

*Training times were measured on a 2-core CPU. On a Colab T4 GPU they will be different, so re-run the notebook and use its own table.*

## Key findings
- **On clean data the CNN wins** (76.0% vs 67.8%) with only 2,000 images. Locality and translation equivariance are built into a CNN, while the ViT has to learn them from data.
- **Under patch shuffling the CNN drops sharply** (−27.8 pts) and **the ViT barely moves** (−1.6 pts). This is the opposite of the usual "ViT is shape-biased" claim, and it has two causes:
  - The 8×8 shuffle blocks line up exactly with groups of 2×2 ViT patches. Shuffling therefore only **reorders whole tokens**, and self-attention is a set operation. With little data, the ViT learns only weak positional dependence.
  - The CNN's flatten→linear head gives each of the 4×4 final feature cells its own weights. Those cells line up with the 16 shuffled blocks, so the head is **position-specific**. A GAP head cuts the drop roughly in half. The drop that remains comes from local textures and edges being broken at the block seams.
- **When `E_pos = 0` the ViT is exactly permutation-invariant.** Its clean and shuffled accuracy are identical, and the logits change by less than 1e-6 under token permutation.

## Run it
Open the notebook in Google Colab (GPU is optional) and choose **Runtime → Run all**. CIFAR-10 downloads automatically. The whole notebook takes about 2 min on CPU.

```
pip install torch torchvision pandas matplotlib tabulate
```

## Files
- `Lab13_ViT_vs_CNN_Roll032.ipynb`: the full experiment with outputs, plots and a numerical check of the handwritten Part 2.
