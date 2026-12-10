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
