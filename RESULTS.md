# Results

All numbers are produced by the scripts in `src/` (commands in the README). Unless stated otherwise,
accuracy is **top-1 within ±1 minute** (circular, over 12 hours), the criterion of the base paper.
TickTockVQA **full-time** accuracy means the hour is exact and the minute is within ±2, the protocol of
Choi et al. Benchmarks: COCO (1,911 images), OpenImages (1,317), Clock Movies (1,242 of 1,243).
Every method uses the same detector crops: the base paper's CBNetV2 boxes from the annotation CSVs,
with 20% context.

Contents:
1. [Reproduction of It's About Time](#1-reproduction-of-its-about-time)
2. [Error types](#2-error-types)
3. [TickTockVQA](#3-ticktockvqa)
4. [Algorithmic reader](#4-algorithmic-reader)
5. [Levers: what changes performance](#5-levers-what-changes-performance)
6. [Hour–minute consistency enforcement on the classifier (H2)](#6-hourminute-consistency-enforcement-on-the-classifier-h2)
7. [Compute and clean scenes](#7-compute-and-clean-scenes)
8. [Limitations](#8-limitations)

---

## 1. Reproduction of It's About Time

Released checkpoint `full+++` (spatial transformer + ResNet-50, 720 classes), run by `eval_export.py`:

| | COCO | OpenImages | Clock Movies |
|---|---|---|---|
| Paper, Table 3 | 80.4 | 77.3 | 79.0 |
| Reproduction, PyTorch 2.14 (main environment) | **77.1** | **73.7** | **75.0** |
| Reproduction, PyTorch 1.9.0 / kornia 0.5.11 (2021-era libraries) | 76.9 | 74.1 | 74.4 |

- The two library stacks agree on **98%** of individual predictions, so the 3–4 point gap to the paper
  is not a software-version effect. The paper does not say which checkpoint was released.
- Other accuracy measures for the same run:

| | COCO | OpenImages | Clock Movies |
|---|---|---|---|
| top-1, ±1 min | 77.1 | 73.7 | 75.0 |
| top-1, ±3 min | 83.1 | 78.7 | 78.6 |
| top-3, ±1 min | 84.3 | 81.3 | 82.0 |
| hour correct | 84.8 | 80.8 | 77.0 |
| minute correct (±1) | 80.7 | 79.2 | 79.2 |
| mean error (min) | 24.4 | 33.4 | 31.9 |

- Error histogram (all three sets): 3,375 of 4,470 readings are within 1 minute; 277 are 2–5 minutes
  off; 629 are more than 1 hour off. Errors are either near misses or gross; few fall in between.

## 2. Error types

### 2.1 Taxonomy (`analyze.py`)

Each wrong prediction is compared with the transforms of the true time t (in minutes, 0–719), with a
3-minute buffer B:

| Type | Prediction within B of | Meaning |
|---|---|---|
| Near miss | t (2–3 min off) | reading precision |
| Hour off by one | t ± 60 | minute right, hour hand misread |
| Hands swapped | time with the hour and minute hands exchanged | hand assignment |
| Mirrored | 720 − t | left–right flip |
| Upside down | t + 390 | 180° rotation (hour +6, minute +30) |
| Vertical flip | 390 − t | top–bottom flip |
| Rotated 90° CW / CCW | 90° rotation of both hands | orientation |
| Hour wrong (other) / Minute wrong | one component right | |
| Other | none of the above | |

The lookup table for every time is written to `results/full+++/analysis/invert_table.csv`.

| Error type | COCO | OpenImages | Clock Movies | All (%) |
|---|---|---|---|---|
| Correct (±1) | 1,473 | 971 | 931 | 75.5 |
| Near miss | 114 | 65 | 45 | 5.0 |
| Hour off by one | 42 | 31 | 32 | 2.3 |
| Hands swapped | 48 | 31 | 27 | 2.4 |
| Mirrored | 8 | 5 | 5 | 0.4 |
| Upside down | 5 | 3 | 1 | 0.2 |
| Vertical flip | 5 | 4 | 0 | 0.2 |
| Rotated 90° (CW + CCW) | 3 | 6 | 7 | 0.4 |
| Hour wrong (other) | 44 | 65 | 43 | 3.4 |
| Minute wrong | 56 | 46 | 25 | 2.8 |
| Other | 113 | 90 | 126 | 7.4 |

Findings:
- **Hand swaps are rare.** With the strict ±1 criterion, swaps are **6.8%** of the 1,095 errors.
  Accepting a swapped reading as correct adds only **+1.7 points**. Our proposal's hypothesis H1, that
  swaps dominate, is not supported.
- **Hour off by one** with the minute correct costs **2.3 points**. Half of these occur within 10 minutes
  of the hour, against 35% expected by chance, i.e. when the hour hand sits next to a numeral.
- Both are violations of hour–minute consistency. Together they set the **ceiling for any consistency
  fix on the classifier: 4.7 points**.
- Flips and rotations together are about 1% of images. The model rarely misreads orientation.
- "Other" errors are the largest group in Clock Movies (10.1%), which has small and dark clocks.
- Data note: SynClock labels minute 60 as minute 0 without incrementing the hour, but draws the hands
  at the next hour. About 1.6% of synthetic training labels are therefore one hour off. This may
  contribute to the hour-off-by-one errors.

### 2.2 Label noise

TickTockVQA re-annotates the same source images, so the two label sets can be compared directly:

| Source | shared images | identical | within 1 min | differ > 5 min |
|---|---|---|---|---|
| Clock Movies | 1,243 | 99.8% | 99.8% | 0.2% |
| OpenImages | 1,271 | 95.8% | 97.4% | 1.6% |
| COCO | 1,648 | 57.0% | 88.4% | 5.9% |

COCO labels disagree by 1 minute in both directions, which is annotation precision, and the benchmark
tolerance is ±1 minute. Differences under about 1 point between methods are therefore not meaningful.
Example: COCO `000000014412` is 6:06 in the base CSV and 6:26 in TickTockVQA. The image shows about
6:25, which is also what the model predicts.

## 3. TickTockVQA

Test split: 5,247 images (COCO 2,063, OpenImages 1,940, Clock Movies 1,244). It has no boxes. Run by
`run_ticktock.py`:

| Input to the released model | Full-time | Hour | Minute (±2) | MAE (min) |
|---|---|---|---|---|
| Whole image (TickTockVQA protocol) | 20.5 | 28.9 | 29.5 | 135.1 |
| Off-the-shelf detector crop (torchvision Faster R-CNN, COCO "clock") | **72.6** | 77.5 | 80.3 | 35.8 |
| Base paper's own boxes (4,162 shared images) | 78.2 | 82.3 | 85.2 | 27.9 |
| Reported in TickTockVQA for It's About Time | 18.54 | 28.95 | 25.00 | 135.15 |
| Best fine-tuned VLM in TickTockVQA (ITGR, Llama-3.2-11B) | 46.22 | 56.41 | 66.69 | 61.93 |

- **The 18.54% reported for It's About Time is an input-scale artefact.** Whole-image input reproduces
  it (20.5%, MAE 135.1). The model reads clocks well, but in a 224×224 resize of the whole image the
  clock is only a few pixels across. With a standard detector in front, the 2022 specialist model is
  26 points above the best 2026 VLM.
- The detector was trained on COCO train2017. On sources it has not seen, OpenImages reaches 66.6% and
  Clock Movies 74.6% full-time.
- Weak categories even with crops: wristwatches 35.3%, partial clocks 47.9%, flipped (mirrored) clocks
  25.0% (n = 12).

## 4. Algorithmic reader

No learned time classifier is used. The time is computed from measured hand angles with Algorithm 1 of
our proposal. Learned or classical components only locate and rectify the dial. Pipeline
(`src/clockread`, `run_geometric.py`):
ellipse rim fit → rectify to a circle (detector-box fallback) → concentric hub search → thick-ray polar scan →
pie-slice hand evidence → pivot from the hand lines → orientation from the 12-/60-fold dial symmetry →
hour/minute decoding with priors → fit check over 4 dial models × 3 wedge widths (consensus).

### 4.1 Progression on the real benchmarks

| Configuration (cumulative) | COCO | OpenImages | Clock Movies | All |
|---|---|---|---|---|
| Geometric baseline in the base paper (Sobel + Hough, appendix Table 7) | 9.7 | 7.7 | 8.2 | |
| STN rectification, hub-connected runs | 11.5 | 13.5 | 11.8 | 12.2 |
| + ellipse rectification, concentric hub | 14.5 | 19.7 | 15.1 | 16.2 |
| + overlap merge in decoding | | | | 17.7 |
| + orientation from 12/60-fold symmetry | | | | 19.9 |
| + pivot from hand lines | | | | 21.4 |
| + box fallback for non-circular dials | | | | 23.0 |
| + pie-slice evidence, 10° wedges | | | | 26.0 |
| + 15° wedges | 30.4 | 27.9 | 27.0 | 28.7 |
| + fit check: read 4 dial models, keep the highest-quality reading | 35.9 | 34.5 | 30.8 | 34.1 |
| **+ consensus over 4 dial models × 3 wedge widths (final)** | **39.2** | **37.4** | **33.2** | **37.0** |
| Final, classical-only (no STN hypothesis) | 37.7 | 36.4 | 32.8 | 36.0 |
| Learned selector instead of consensus (14 weights, trained on COCO) | 40.6 | 39.0 | 35.9 | 38.8 |
| Oracle selector (correct if any of the 12 readings is correct) | 61.3 | 58.0 | 56.6 | 59.0 |
| Learned classifier (reference) | 77.1 | 73.7 | 75.0 | 75.5 |

The reader is **3–4× the base paper's geometric baseline** but still about half the classifier.
The gap between consensus (37.0) and the oracle (59.0) shows that the correct reading is often among
the hypotheses; choosing among them is the main open problem.

### 4.2 Where it fails (final configuration)

- **Hand finding.** Both true hands are among the candidates in 45.5% of images, and those are decoded
  correctly 74% of the time. Hand detection, not decoding, is the bottleneck.
- **Angle precision** when both hands are found: median error 1.3° (hour hand) and 3.2° (minute hand).
  A 6° minute-hand error is already a 1-minute error. Hour and minute errors are uncorrelated
  (r = −0.11), so the residual is local (pivot, rectification), not a global rotation.
- **Tolerance:** 37.0 / 42.9 / 46.0 / 58.2% at ±1 / 5 / 15 / 60 minutes. Most errors are gross.
- **Strata:** frontal dials (ellipse axis ratio > 0.9, n = 1,211) 46.6% (classifier 82.2%); strongly
  tilted dials 13.0%; wristwatches 11.3%. Crop size hardly matters (32–42% in every size bin, including
  < 64 px).
- **Complementarity:** the reader is right and the classifier wrong on 109 images (2.4 points); the
  reverse holds for 1,829. Consensus support predicts correctness about as well as the classifier's
  confidence (AUC 0.79 vs 0.81). No switching rule tuned on COCO helps on the held-out sets
  (OpenImages +0.0, Clock Movies +0.2).
- **Qualitative causes** (`results/geometric/analysis/angle_gallery.html`): hands pivoting away from
  the dial centre (sub-dials, perspective), metallic or low-contrast hands and glare, overlapping hands
  plus a second hand, ornate dials, very low-resolution tower clocks.

## 5. Levers: what changes performance

### 5.1 Classifier

| Lever | Effect |
|---|---|
| **Input scale** (whole image → detector crop, TickTockVQA) | 20.5 → 72.6% full-time; the paper's boxes 78.2% |
| **Detector quality** (box IoU with ground truth ≥ 0.5 vs < 0.5) | COCO 79.8 vs 50.3%; OpenImages 75.9 vs 62.6% |
| **Tolerance** ±1 → ±3 min | +3.6 to +6.0 points (§1) |
| **top-1 → top-3** | +7.0 to +7.5 points: the right answer is often second or third |
| **Library versions** (torch 2.14 vs 1.9) | ≤ 0.6 points per benchmark; 98% identical predictions |
| **Forgiving hand swaps** | +1.7 points |
| **Consistency ceiling** (swaps + hour off by one) | 4.7 points |
| **Synthetic vs real** (SynClock levels 0–4) | 100 / 99 / 98 / 96.7 / 97%, vs 74–77% on real images |

### 5.2 Algorithmic reader: components and settings (real benchmarks, all images)

| Lever | Setting → accuracy |
|---|---|
| Rectification | STN 12.2 → ellipse + concentric hub 16.2 |
| Hand evidence (`--evidence`) | hub-connected runs 23.0 → pie slices 26.0 (10°); hybrid 18.2 |
| **Wedge width** (`--wedge_deg`, single model) | 6° 20.4 · 10° 26.0 · **15° 28.7** · 20° 28.8 · 25° 27.9 · 30° 26.0 |
| Orientation correction (`--no_orient` to disable) | +2.2 (17.7 → 19.9); applied in 51% of images, median 3.3° |
| Pivot from hand lines (`--pivot_iters`) | +1.5 (19.9 → 21.4) |
| Fallback for non-circular dials (`--fallback`) | +1.6 (21.4 → 23.0); box-fallback crops are read as well as ellipse crops (30.0 vs 28.4%) |
| Hand-angle estimate (`--angle_mode`) | contrast centroid 28.7 vs cluster middle 22.1 |
| Selection (`--select`) | first model 28.7 · max quality 34.1 · **consensus 37.0** · learned 38.8 · oracle 59.0 |
| Learned STN hypothesis (`--no_stn` to drop) | 37.0 → 36.0 without it |
| Second rim ellipse (`--n_ellipses 2`) | no gain in the oracle, lower max-quality accuracy |

Wider wedges find hands more robustly, but beyond about 20° neighbouring structure and the other hand
leak into the slice. Reading several widths and voting is better than any single width.

### 5.3 Single-factor sweep on synthetic clocks (`run_factors.py`)

Clean SynClock clocks with one factor changed at a time, oracle geometry unless the factor itself is
geometric; 150 clocks per row. "First reader" is the first version (hub-connected runs); "final" is the
pie-slice reader.

| Lever | First reader | Final reader |
|---|---|---|
| Baseline (clean, upright, centred) | 94.0 | 88.0 |
| Hub offset 0.03 R / 0.07 R / 0.15 R | 77.3 / 36.0 / 4.7 | 79.3 / 37.3 / 30.7 |
| Radius estimate ×0.8 / ×1.2 | 95.3 / 90.7 | 86.7 / 58.7 |
| In-plane rotation 10° / 30° | 3.3 / 0.0 | **66.7** / 0.0 |
| Tilt 30° / 50°, not rectified | 87.3 / 23.3 | 70.7 / 18.7 |
| Resolution 128 / 64 / 32 px | 95.3 / 95.3 / 87.3 | 88.7 / 86.7 / 74.0 |
| Blur 5 / 11 px | 95.3 / 93.3 | 86.7 / 88.0 |
| Noise ±30 / ±60 | 86.0 / 44.7 | 86.0 / **84.0** |
| Hand contrast high / mid / low | 98.0 / 96.0 / 60.7 | 90.7 / 79.3 / 66.0 |
| Thin hands (3 px) | 96.7 | 81.3 |
| Equal hand lengths | 91.3 | 86.7 |
| Second hand / alarm hand | 85.3 / 91.3 | 83.3 / 85.3 |
| Hand shadows / 5 random lines | 81.3 / 75.3 | 63.3 / 59.3 |
| Large Roman numerals / rectangular dial | 87.3 / 94.7 | 74.0 / 92.0 |

- An angle-based reader is fragile to **geometry**, not to image quality. A 6° rotation alone is a
  1-minute error. A hub offset d shifts a measured angle by about d / r radians at radius r, so 0.03 R
  is about 6° at mid-radius. The reader is robust to resolution, blur and dial shape.
- The final reader gives up about 6 points on perfect clocks in exchange for robustness to conditions
  real images have: rotation (3 → 67%), large hub errors (5 → 31%), heavy noise (45 → 84%).
  Its weak spots are clutter inside a wide wedge (shadows, random lines, an over-estimated radius) and
  thin hands.

### 5.4 Synthetic difficulty ladder × rectification (`run_synclock.py`, first reader, 300 clocks per level)

| Level | Oracle rectification | Ellipse rectification | No rectification |
|---|---|---|---|
| 0 clean | 94.0 | 83.0 | 88.7 |
| 1 + second / alarm hands | 84.7 | 73.0 | 78.7 |
| 2 + random perspective | 83.0 | 5.3 | 3.0 |
| 3 + shadows, random lines | 66.7 | 3.0 | 3.0 |
| 4 + blur, noise, down-scaling | 65.7 | 2.3 | 2.0 |

With correct geometry the hands are measured to a median of 0.5° on clean clocks, and under 1.1° at
every level. SynClock's random homographies include strong in-plane rotation, often more than 15°,
which a circle fit cannot recover. This causes the collapse from level 2 without oracle rectification.

### 5.5 Rotation search: finding 12 o'clock (`run_rotation.py`)

Two further attempts at orientation that need no training.

**Classifier.** The crop is rotated by several angles and each copy goes through the released STN + classifier.

| Rule | COCO | OpenImages | Clock Movies | All |
|---|---|---|---|---|
| No rotation (baseline) | 77.2 | 73.7 | 75.0 | 75.6 |
| Average probabilities over 0, ±10° | 76.9 | 74.7 | 76.1 | 76.0 |
| Average probabilities over 0, ±10, ±20, ±30° | 73.5 | 73.5 | 77.1 | 74.5 |
| Most confident angle, within ±30° | 61.2 | 61.6 | 67.3 | 63.0 |
| Most confident angle, incl. ±90°, 180° | 46.5 | 47.0 | 49.1 | 47.4 |

Averaging over ±10° gives +0.5 points, within label noise, so we do not claim a gain. Picking the most
confident rotation is much worse: softmax confidence does not indicate which way is up.

**Numeral matching (algorithmic reader).** Arabic and Roman numeral rings are rendered, and their edges are
correlated with the dial's outer band at every rotation. The best match is taken as 12 o'clock.

| Rotation source | All |
|---|---|
| None | 35.9 |
| Dial symmetry (current reader) | **37.0** |
| Numeral match within ±15°, always applied / only strong peaks | 34.2 / 37.0 |
| Numeral match over ±180°, always applied / only strong peaks | 10.4 / 36.9 |
| Best rotation within ±15° per image, chosen with the label (upper bound) | 43.2 |

Numeral matching with a single rendered font does not improve on the symmetry estimate. A perfect
rotation estimate could add at most about 6 points, and that bound is generous, because with 31 tries
some readings are correct by chance. A learned numeral or keypoint detector is the untested next step.

## 6. Hour–minute consistency enforcement on the classifier (H2)

Each candidate time t implies hand angles t/2 and 6·(t mod 60). The classifier's 720-way
log-probabilities are re-scored with measured hand evidence E over the classifier's top-k:
score(t) = log p(t) + λ[E(θ_h) + E(θ_m)] + μ[E(θ_m) − E(θ_h)].
The weights are tuned on COCO and applied unchanged to OpenImages and Clock Movies (`run_consistency.py`).

**Measured evidence: a null result.** With the final reader's evidence, the held-out sets go from
73.7 to 73.9 (OpenImages) and from 75.0 to 74.5 (Clock Movies). Re-ranking only the swap and ±1-hour
twins changes less than 0.1 points.

**How good the evidence would have to be** (`run_h2_sensitivity.py`): simulated evidence at the true
angles with angle noise σ and a per-hand miss rate. The table gives the gain in points on the held-out
sets, where the classifier scores 74.3%:

| per-hand miss rate | σ 0.5° | 2° | 5° | 10° |
|---|---|---|---|---|
| 0.0 | +7.6 | +7.4 | +5.5 | +0.2 |
| 0.3 | +5.6 | +5.0 | +2.3 | +0.2 |
| 0.6 | +3.4 | +2.7 | +1.5 | +0.6 |

With both hands found to within about 2°, consistency enforcement would add up to **+7.6 points**
(74.3 → 81.9%), more than the gap to the paper's own numbers, without retraining. Two spurious ridges
per image lower these gains by at most about 1 point. A positive real result needs per-hand recall of
at least 70% at an angle error of 5° or less. The current reader finds both hands in 45.5% of images,
which explains the null result.

## 7. Compute and clean scenes (`run_efficiency.py`)

| | Algorithmic reader | STN + ResNet-50 classifier |
|---|---|---|
| Learned parameters | 0 (classical-only) | 48.5 M (190 MB) |
| Latency, 1 CPU thread, single dial model | 64 ms | 179 ms |
| Latency, 1 CPU thread, consensus (12 readings) | 403 ms | |
| Latency, GPU (RTX 3050) | | 13 ms |

Unoptimised Python, batch size 1, detector excluded.

**Clean subset** (selected automatically, n = 324: frontal ellipse with axis ratio ≥ 0.9, crop ≥ 100 px,
not mirrored, partial or a wristwatch according to the TickTockVQA attributes):

| | Accuracy |
|---|---|
| Algorithmic reader, consensus | 50.9 |
| Algorithmic reader, classical-only | 51.2 |
| Algorithmic reader, single dial model | 49.1 |
| Classifier | 84.6 |

On clean, frontal clocks, a reader with no learned parameters reads half the clocks correctly. A single
dial model runs about 3× faster than the classifier on one CPU thread. The neural network is still far
more accurate, but the geometric approach has clear room to improve. The oracle shows that 59% is
reachable from the hypotheses the reader already produces.

## 8. Limitations

- Benchmark labels are noisy at the ±1-minute level (§2.2), so differences under about 1 point are not
  meaningful.
- The ellipse front end assumes a roughly upright, roughly circular dial. Strong in-plane rotation is
  not handled. Rectangular dials rely on the detector-box fallback.
- The COCO-trained torchvision detector may have seen COCO test images. We therefore also report the
  paper's own boxes.
- One Clock Movies frame (`What About Bob? 6.26 p.m.png`) is missing on Windows.
- The reader's settings (wedge widths, priors) were chosen on COCO. OpenImages and Clock Movies are the
  held-out check.
