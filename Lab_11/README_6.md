# ICV Lab 11: CNN Feature Visualization & Parameter Audit

**Student:** Ali Sher Ahmad  |  **Roll No:** FA23-BAI-032
**Notebook:** `ICV_LAB11_032.ipynb`

This notebook builds a small CNN feature-visualization pipeline by hand and audits the trainable parameters of two lightweight CNN architectures.

---

## Contents

| Section | What it does | Output |
|---|---|---|
| **Part I**: Filter pipeline | Applies five 3×3 kernels to a grayscale image and records four stages per filter: **A** raw convolution, **B** ReLU, **C** 2×2 Max Pool, **D** 2×2 Avg Pool | `grid_5x4.png`, `stats.json` |
| **Part II**: Manual audit | Calculates the parameters of Model A and Model B with `(Kh × Kw × Cin + 1) × Cout`, layer by layer, including output shapes | printed calculation |
| **Part II**: Keras summary | Builds both models in Keras and prints `model.summary()` to check the manual counts | summary tables (screenshot) |

### The five kernels
| # | Kernel | Matrix |
|---|---|---|
| 1 | Horizontal Edge (Sobel) | `[[-1,-2,-1],[0,0,0],[1,2,1]]` |
| 2 | Vertical Edge (Sobel) | `[[-1,0,1],[-2,0,2],[-1,0,1]]` |
| 3 | Sharpen | `[[0,-1,0],[-1,5,-1],[0,-1,0]]` |
| 4 | Box Blur | `ones(3×3) / 9` |
| 5 | Emboss | `[[-2,-1,0],[-1,1,1],[0,1,2]]` |

### The two models
Both take a `32 × 32 × 3` input:
`Conv(5) → Pool 2×2/2 → Conv(10) → Pool 2×2/2 → GlobalAveragePooling → Dense(10, softmax)`

- **Model A (Standard):** 3×3 kernels, Max Pooling
- **Model B (Large Kernel):** 5×5 kernels, Average Pooling

---

## How to run

1. Open the notebook in **Google Colab** (File → Upload notebook).
2. Click **Runtime → Run all**.
3. *(Optional)* Cell 3 downloads `grid_5x4.png` for printing.

**Requirements:** NumPy, Matplotlib, Pillow and TensorFlow/Keras, all preinstalled on Colab. Runs on CPU or GPU in under a minute.

**No upload needed:** the input image is embedded in the notebook as a base64 string (`IMG_B64`), so it runs anywhere without extra files.

---

## Implementation notes

- **Part I is pure NumPy.** Convolution is done with `sliding_window_view` + `einsum`, so every operation is visible and explainable.
- **Convolution is cross-correlation** (the kernel is not flipped), stride 1, with **reflect padding**, so the output stays 256×256 and the image border has no artificial edges.
- **Pooling:** 2×2 blocks, stride 2, via reshape + `max` / `mean`. Output is 128×128.
- **Grid scaling:** each row uses one intensity scale. Stage A is shown on `[-m, +m]` (mid-grey = 0); Stages B, C and D share `[0, m]` (black = 0). Brightness is therefore comparable across a row.
- **Part II Keras models use `valid` padding** (the Keras default), so spatial sizes shrink: Model A goes 30 → 15 → 13 → 6, and Model B goes 28 → 14 → 10 → 5. Padding does not affect the parameter count.

---

## Results

### Part I: statistics per filter (from `stats.json`)

| Filter | A min | A max | % negative (A) | % zero after ReLU (B) | Max-pool peak (C) | Avg-pool peak (D) |
|---|---|---|---|---|---|---|
| Horizontal Edge | −3.62 | 3.60 | 40.0 % | 47.4 % | 3.60 | 3.07 |
| Vertical Edge | −3.92 | 3.91 | 48.3 % | 55.0 % | 3.91 | 3.15 |
| Sharpen | −1.71 | 2.42 | 14.4 % | 15.4 % | 2.42 | 1.38 |
| Box Blur | 0.00 | 0.95 | 0.0 % | 0.6 % | 0.95 | 0.95 |
| Emboss | −2.60 | 3.59 | 19.6 % | 20.9 % | 3.59 | 3.13 |

What the numbers show:
- **Edge filters lose roughly half their pixels to ReLU.** Every edge gives a positive response on one side and a negative response on the other, and ReLU keeps only the positive side.
- **Box Blur has no negative weights**, so ReLU removes almost nothing.
- **Max pooling always keeps the full peak.** Average pooling lowers it most on Sharpen (2.42 → 1.38), where fine detail sits in isolated pixels.

### Part II: parameter audit

| Model | Conv1 | Conv2 | Dense | **Total** | Keras |
|---|---|---|---|---|---|
| A (3×3, Max) | (3·3·3+1)·5 = **140** | (3·3·5+1)·10 = **460** | (10+1)·10 = **110** | **710** | 710 ✅ |
| B (5×5, Avg) | (5·5·3+1)·5 = **380** | (5·5·5+1)·10 = **1260** | (10+1)·10 = **110** | **1750** | 1,750 ✅ |

- **Increase A → B:** (1750 − 710) / 710 = **146.48 %**
- **Receptive field:** two stacked 3×3 convolutions see a 5×5 region (3 + 3 − 1 = 5), the same as one 5×5 convolution.

| Comparison | One 5×5 | Two 3×3 | Saved |
|---|---|---|---|
| 3 → 5 channels | 380 | 370 | 10 |
| 10 → 10 channels | 2510 | 1820 | 690 (27.5 %) |

### Q4 check: Conv → ReLU → MaxPool vs Conv → MaxPool → ReLU

| Patch | ReLU → MaxPool | MaxPool → ReLU |
|---|---|---|
| `[[-3, 2], [-5, -1]]` | 2.0 | 2.0 |
| `[[-3, -2], [-5, -1]]` (all negative) | 0.0 | 0.0 |

- **On the full Horizontal Edge map:** the maximum difference between the two orders is **0.0**, so they are identical. This works because ReLU is monotonic: max(ReLU(x)) = ReLU(max(x)).
- **With average pooling instead:** the maximum difference is **0.517**, so the order *does* matter there.

---

## Files produced

| File | Description |
|---|---|
| `grid_5x4.png` | 5 × 4 visualization grid (5 filters × 4 stages), with colour bars |
| `stats.json` | Per-filter statistics plus the Q4 commutativity check |
