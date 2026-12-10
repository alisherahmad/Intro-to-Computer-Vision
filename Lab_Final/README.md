# Computer Vision Final Lab — Multi-Scale Ulcer Detection Under Specular Reflections

**Ali Sher Ahmad · FA23-BAI-032 · BS AI, COMSATS University Islamabad (Wah Campus)**

Notebook: `ICV\\\_LABFINAL\\\_032.ipynb`

## 1\. Goal

Benchmark three object-detection paradigms for localising ulcers with bounding boxes under three embedded traps: tiny lesions (< 32×32 px, \~25 % of boxes), specular glare that mimics pale ulcer borders, and clustered/overlapping lesions.

## 2\. Data

* Default: a reproducible **synthetic endoscopy dataset** (seed 32; 320 train / 60 val / 80 test, 640×640) generated inside the notebook with the three traps built in: \~27 % of ulcers are drawn smaller than 32 px, 2–8 glare spots/streaks per image (some on ulcer rims), \~35 % of images contain 2–4 overlapping ulcers, and ulcer contrast is randomised.
* Real data: put a YOLO-format dataset (Roboflow export or images/labels layout) in `/content/ulcer\\\_dataset` and set `CFG\\\["data\\\_source"] = "yolo\\\_folder"`. Classes are merged into `ulcer`.
* Glare is defined in HSV as V ≥ 235 and S ≤ 45. A false positive counts as **glare-induced** if ≥ 2 % of its box is glare.

## 3\. Pipeline

|Stage|Method|Key settings|
|-|-|-|
|1 Classical|Multi-scale sliding window, **HOG + LBP (2×2 quadrants) + HSV histogram**, LinearSVC, greedy NMS, **1 round of hard-negative mining**|64-px window, stride 16, pyramid ×{2, 1.4, 1, 0.7, 0.5, 0.35, 0.25}, NMS 0.3; negatives = tissue + glare crops|
|2 CNN|**YOLOv8s-P2** (PAN-FPN with an added stride-4 level), COCO-pretrained|60 epochs, 640 px, Mosaic (off in last 10 epochs), offline box **Copy-Paste** of small ulcers (p = 0.5), flips, NMS IoU 0.5|
|3 Transformer|**RT-DETR-L**, Hungarian set prediction, NMS-free|60 epochs, AdamW lr 1e-4, same data/augmentation|
|4 Verification|IoU, GIoU and NMS(0.5) worked by hand on two raw CNN boxes + one GT, checked with `torchvision.ops`|–|

Evaluation: COCO metrics via `pycocotools` (APsmall < 32², APlarge > 96²); FP/image at conf ≥ 0.25 (SVM margin ≥ 0) with IoU ≥ 0.5 matching; FPS at batch size 1 incl. pre/post-processing.

## 4\. Results (test set)

Hardware: Colab T4 GPU

|Detector Paradigm|mAP@0.50|mAP@0.50:0.95|APsmall|APlarge|False Positives / Image|Inference Speed (FPS)|
|-|-|-|-|-|-|-|
|Classical ML (Sliding Window + HOG/SVM)|–|–|–|–|–|–|
|Deep CNN Detector (YOLOv8s-P2)|–|–|–|–|–|–|
|Vision Transformer Detector (RT-DETR-L)|–|–|–|–|–|–|

*Run the notebook: its last cell writes `README\\\_FA23-BAI-032.md` into the outputs folder with this table filled in from the actual run.*

### Hard-negative mining (Stage 1)

*Filled in automatically by the notebook's last cell.*

### Convergence \& box-regression stability (Stages 2 vs 3)

*Filled in automatically by the notebook's last cell.*

### Stage 4 – hand calculation

*The exact boxes and the full step-by-step derivation are generated in notebook section 6 and copied here when the notebook runs.*

## 5\. Output files

|File|Content|
|-|-|
|`dataset\\\_samples.png`|samples with GT (green) and glare mask (yellow)|
|`stage1\\\_hard\\\_negative\\\_mining.csv`|round 0 vs round 1 counts and metrics|
|`loss\\\_cnn.png`, `loss\\\_detr.png`|train/val box-regression and classification loss curves|
|`convergence\\\_cnn\\\_vs\\\_detr.png`, `convergence\\\_stability.csv`|val mAP50 per epoch and normalised box loss|
|`cnn\\\_vs\\\_detr\\\_side\\\_by\\\_side.png`|3 hard test images, CNN vs RT-DETR|
|`qualitative\\\_three\\\_paradigms.png`|same images, all three paradigms (glare FPs in magenta)|
|`stage4\\\_hand\\\_calculation.md`, `stage4\\\_boxes.png`|worked IoU/GIoU/NMS|
|`benchmark.csv`|the table above|
|`cnn/`, `detr/`|Ultralytics run folders (weights, results.csv, PR curves)|

## 6\. Reproducing

Open the notebook in Colab with a T4 GPU and choose **Run all** (≈ 45–60 min). Seeds are fixed (32). RT-DETR training is not bit-wise deterministic on GPU, so its numbers can differ slightly between runs.

## 7\. Limitations

The default data is synthetic: it isolates the three traps but is not clinical evidence. These are single-seed results without confidence intervals.


