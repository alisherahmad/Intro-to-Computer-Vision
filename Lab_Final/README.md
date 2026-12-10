# Computer Vision Final Lab — Multi-Scale Ulcer Detection Under Specular Reflections

**Ali Sher Ahmad · FA23-BAI-032 · BS AI, COMSATS University Islamabad (Wah Campus)**

Notebook: `CV_Final_Lab_Ulcer_Detection_FA23-BAI-032.ipynb`

## 1. Goal
Benchmark three object-detection paradigms for localising ulcers with bounding boxes under three embedded traps: tiny lesions (< 32×32 px, ~25 % of boxes), specular glare that mimics pale ulcer borders, and clustered/overlapping lesions.

## 2. Data
* Default: a reproducible **synthetic endoscopy dataset** (seed 32; 320 train / 60 val / 80 test, 640×640) generated inside the notebook with the three traps built in: ~27 % of ulcers are drawn smaller than 32 px, 2–8 glare spots/streaks per image (some on ulcer rims), ~35 % of images contain 2–4 overlapping ulcers, and ulcer contrast is randomised.
* Real data: put a YOLO-format dataset (Roboflow export or images/labels layout) in `/content/ulcer_dataset` and set `CFG["data_source"] = "yolo_folder"`. Classes are merged into `ulcer`.
* Glare is defined in HSV as V ≥ 235 and S ≤ 45. A false positive counts as **glare-induced** if ≥ 2 % of its box is glare.

## 3. Pipeline
| Stage | Method | Key settings |
|---|---|---|
| 1 Classical | Multi-scale sliding window, **HOG + LBP (2×2 quadrants) + HSV histogram**, LinearSVC, greedy NMS, **1 round of hard-negative mining** | 64-px window, stride 16, pyramid ×{2, 1.4, 1, 0.7, 0.5, 0.35, 0.25}, NMS 0.3; negatives = tissue + glare crops |
| 2 CNN | **YOLOv8s-P2** (PAN-FPN with an added stride-4 level), COCO-pretrained | 60 epochs, 640 px, Mosaic (off in last 10 epochs), offline box **Copy-Paste** of small ulcers (p = 0.5), flips, NMS IoU 0.5 |
| 3 Transformer | **RT-DETR-L**, Hungarian set prediction, NMS-free | 60 epochs, AdamW lr 1e-4, same data/augmentation |
| 4 Verification | IoU, GIoU and NMS(0.5) worked by hand on two raw CNN boxes + one GT, checked with `torchvision.ops` | – |

Evaluation: COCO metrics via `pycocotools` (APsmall < 32², APlarge > 96²); FP/image at conf ≥ 0.25 (SVM margin ≥ 0) with IoU ≥ 0.5 matching; FPS at batch size 1 incl. pre/post-processing.

## 4. Results (test set)
Hardware: Tesla T4

| Detector Paradigm                                               |   mAP@0.50 |   mAP@0.50:0.95 |   APsmall |   APlarge |   False Positives / Image |   Glare FPs (total) |   Inference Speed (FPS) |
|:----------------------------------------------------------------|-----------:|----------------:|----------:|----------:|--------------------------:|--------------------:|------------------------:|
| Classical ML (Sliding Window + HOG/LBP/colour + SVM), after HNM |      0.155 |           0.039 |     0.026 |     0.068 |                    24.712 |                 680 |                   0.356 |
| Deep CNN Detector – yolov8s-p2                                  |      0.936 |           0.821 |     0.649 |     0.905 |                     0.062 |                   3 |                  59.527 |
| Vision Transformer Detector – rtdetr-l                          |      0.909 |           0.79  |     0.576 |     0.902 |                     0.375 |                  19 |                  21.213 |
| (reference) Classical ML before HNM                             |      0.074 |           0.019 |     0.003 |     0.115 |                    91.925 |                1448 |                 nan     |

### Hard-negative mining (Stage 1)
| model               |   TP |   FP |   glare_FP |   FP_per_img |   precision |   recall |   map50 |
|:--------------------|-----:|-----:|-----------:|-------------:|------------:|---------:|--------:|
| round 0 (no HNM)    |   91 | 7354 |       1448 |       91.925 |       0.012 |    0.532 |   0.074 |
| round 1 (after HNM) |   96 | 1977 |        680 |       24.712 |       0.046 |    0.561 |   0.155 |

### Convergence & box-regression stability (Stages 2 vs 3)
| model   |   best val mAP50 |   epoch reaching 90% of best |   val box-loss: mean |Δ|/loss (2nd half) |   val box-loss CV (2nd half) |   mean IoU of test TPs |
|:--------|-----------------:|-----------------------------:|-----------------------------------------:|-----------------------------:|-----------------------:|
| CNN     |            0.958 |                            6 |                                    0.03  |                        0.063 |                  0.92  |
| RT-DETR |            0.923 |                           31 |                                    0.019 |                        0.041 |                  0.911 |

### Stage 4 – hand calculation
### Input (test image `test_0072.jpg`)
| box | x1 | y1 | x2 | y2 | score |
|---|---|---|---|---|---|
| B1 | 151 | 339 | 206 | 395 | 0.276 |
| B2 | 147 | 338 | 226 | 421 | 0.274 |
| Bgt | 156 | 338 | 219 | 397 | – |

### Step 1 – IoU(B1, Bgt)
* Area(B1) = (206−151)·(395−339) = 55·56 = **3080**
* Area(Bgt) = (219−156)·(397−338) = 63·59 = **3717**
* Intersection corners: x1 = max(151,156) = 156, y1 = max(339,338) = 339, x2 = min(206,219) = 206, y2 = min(395,397) = 395
* Intersection = max(0,206−156)·max(0,395−339) = 50·56 = **2800**
* Union = 3080 + 3717 − 2800 = **3997**
* IoU(B1,Bgt) = 2800 / 3997 = **0.7005**

### Step 2 – GIoU(B1, Bgt)
* Smallest enclosing box C: x1 = min(151,156) = 151, y1 = min(339,338) = 338, x2 = max(206,219) = 219, y2 = max(395,397) = 397
* Area(C) = (219−151)·(397−338) = **4012**
* GIoU = IoU − (Area(C) − Union)/Area(C) = 0.7005 − (4012 − 3997)/4012 = 0.7005 − 0.0037 = **0.6968**

### Step 3 – Greedy NMS with IoU threshold 0.50
1. Sort by score: B1 (0.276) then B2 (0.274).
2. Keep the top box **B1**.
3. Compare the remaining box with it:
* Area(B1) = (206−151)·(395−339) = 55·56 = **3080**
* Area(B2) = (226−147)·(421−338) = 79·83 = **6557**
* Intersection corners: x1 = max(151,147) = 151, y1 = max(339,338) = 339, x2 = min(206,226) = 206, y2 = min(395,421) = 395
* Intersection = max(0,206−151)·max(0,395−339) = 55·56 = **3080**
* Union = 3080 + 6557 − 3080 = **6557**
* IoU(B1,B2) = 3080 / 6557 = **0.4697**
4. Decision: IoU = 0.4697 ≤ 0.50 ⇒ **B2 is kept (IoU ≤ 0.50, treated as a different object)**; **B1 survives**.


## 5. Output files
| File | Content |
|---|---|
| `dataset_samples.png` | samples with GT (green) and glare mask (yellow) |
| `stage1_hard_negative_mining.csv` | round 0 vs round 1 counts and metrics |
| `loss_cnn.png`, `loss_detr.png` | train/val box-regression and classification loss curves |
| `convergence_cnn_vs_detr.png`, `convergence_stability.csv` | val mAP50 per epoch and normalised box loss |
| `cnn_vs_detr_side_by_side.png` | 3 hard test images, CNN vs RT-DETR |
| `qualitative_three_paradigms.png` | same images, all three paradigms (glare FPs in magenta) |
| `stage4_hand_calculation.md`, `stage4_boxes.png` | worked IoU/GIoU/NMS |
| `benchmark.csv` | the table above |
| `cnn/`, `detr/` | Ultralytics run folders (weights, results.csv, PR curves) |

## 6. Reproducing
Open the notebook in Colab with a T4 GPU and choose **Run all** (≈ 45–60 min). Seeds are fixed (32). RT-DETR training is not bit-wise deterministic on GPU, so its numbers can differ slightly between runs.

## 7. Limitations
The default data is synthetic: it isolates the three traps but is not clinical evidence. These are single-seed results without confidence intervals.
