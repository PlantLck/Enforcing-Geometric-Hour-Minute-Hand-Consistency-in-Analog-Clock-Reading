# Core findings (for the report)

Maintained document: only results that go into the paper. Full experiment log: `RESULTS.md`.
Accuracy = top-1, correct when the circular error is <= 1 minute (base paper), unless stated.
TickTockVQA "full-time" = hour exact and minute within +-2 (their protocol).
Last updated: 2026-12-11.

---

## 1. Reproduction of It's About Time (Yang et al., CVPR 2022)

**Setup.** Released checkpoint `full+++` (STN + ResNet-50 classifier over 720 classes), the paper's own
detector boxes (CBNetV2, shipped as CSVs) with 20% context, evaluated on COCO (1,911), OpenImages
(1,317) and Clock Movies (1,242 of 1,243; one file cannot exist on Windows).

| | COCO | OpenImages | Clock Movies |
|---|---|---|---|
| Paper, Table 3 | 80.4 | 77.3 | 79.0 |
| Reproduction (PyTorch 2.14) | 77.1 | 73.7 | 75.0 |
| Reproduction (PyTorch 1.9, original-era libraries) | 76.9 | 74.1 | 74.4 |

- The two library stacks agree on 98% of individual predictions, so the 3–4 point gap to the paper
  is not a software-version effect. The paper does not state which checkpoint was released.

**Error taxonomy** (all three benchmarks, 1,095 errors of 4,470 images):

- Hand swaps (hour and minute hands exchanged) are only 6.8% of errors (+1.7 points if forgiven).
- Hour off by one with the minute correct: 2.3 points. Half of these occur within 10 minutes of the
  hour (35% expected by chance), i.e. when the hour hand sits near a numeral boundary.
- Both are hand-consistency violations. Ceiling for any hour–minute consistency fix: 4.7 points.
- Data note: SynClock labels minute 60 as minute 0 without incrementing the hour, while drawing the
  hands at the next hour, so ~1.6% of synthetic training labels are one hour off.

## 2. TickTockVQA (Choi et al., 2026)

**Dataset.** 12,483 human-annotated real images; test split 5,247 = COCO 2,063 + OpenImages 1,940 +
Clock Movies 1,244, i.e. the same sources as the base paper's benchmarks, re-annotated and enlarged.
Labels: hour, minute, optional AM/PM; attributes (transformation, clock type, environment, design).
No bounding boxes. Public on Hugging Face (`Jaeha-Choi/TickTockVQA`).

**Finding 1: the 18.54% reported for It's About Time is an input-scale artefact.**

| Input to the released model | Full-time | Hour | Minute (+-2) | MAE (min) |
|---|---|---|---|---|
| Whole image (TickTockVQA protocol) | 20.5 | 28.9 | 29.5 | 135.1 |
| Off-the-shelf detector crop (torchvision Faster R-CNN, COCO "clock") | **72.6** | 77.5 | 80.3 | 35.8 |
| Base paper's own boxes (4,162 shared images) | 78.2 | 82.3 | 85.2 | 27.9 |
| Reported in TickTockVQA for It's About Time | 18.54 | 28.95 | 25.00 | 135.15 |
| Best fine-tuned VLM in TickTockVQA (ITGR, Llama-3.2-11B) | 46.22 | 56.41 | 66.69 | 61.93 |

- The model reads clocks; it fails when the clock is a few pixels of a 224x224 resized whole image.
  Adding a standard detector makes the 2022 specialist model 26 points better than the best 2026 VLM.
- Caveat: the detector was trained on COCO train2017. On sources it has not seen: OpenImages 66.6%,
  Clock Movies 74.6% full-time.
- Weak categories even with crops: wristwatches 35.3%, partial clocks 47.9%, flipped (mirrored)
  clocks 25.0% (n = 12).

**Finding 2: label disagreement between the two annotations of the same images.**

| Source | shared images | identical | within 1 min | differ > 5 min |
|---|---|---|---|---|
| Clock Movies | 1,243 | 99.8% | 99.8% | 0.2% |
| OpenImages | 1,271 | 95.8% | 97.4% | 1.6% |
| COCO | 1,648 | 57.0% | 88.4% | 5.9% |

- COCO disagreements of 1 minute go both ways (annotation precision), which matters because the
  benchmark tolerance is +-1 minute. Disagreements above 5 minutes are label errors in one of the two
  sets. Example: COCO 000000014412 is 6:06 in the base CSV and 6:26 in TickTockVQA; the image shows
  about 6:25, which is also what the model predicts.

## 3. Method: algorithmic clock reader

No learned time classifier. Learned or classical components only locate and rectify the dial; the
time is computed from measured hand angles. Final configuration (`run_geometric.py` defaults):

1. **Detect** the clock (benchmark boxes or Faster R-CNN) and crop with 20% context.
2. **Rectify** the dial. Fit an ellipse to every long edge contour of the crop with the direct
   least-squares method (Fitzgibbon et al.); keep the candidate with the best edge support (fraction
   of the ellipse perimeter on edge pixels, weighted by size and roundness); warp it to a circle with
   an affine map that keeps the image's up direction. **Fallback for non-circular or undetected rims
   (22% of crops):** the ellipse inscribed in the detector box, i.e. the localisation that produced
   the crop also defines the dial (rectangular and square clocks). Box-fallback crops are read as well
   as ellipse crops (30.0% vs 28.4%).
3. **Initial hub** by maximising the sharpness of concentric structure (rim, bezel, tick ring): the
   angle-averaged radial profile of the gradient magnitude in polar coordinates peaks sharply only
   about the true centre (coarse-to-fine search within +-12% of the radius).
4. **Thick-ray polar scan.** For every direction (0.5 deg steps) a strip of width 4% of the radius is
   cast from the hub to the rim over a hand-evidence field (CIE-Lab distance to the median dial colour),
   giving a polar image P(r, theta).
5. **Pie-slice hand evidence.** For each direction, the mean evidence inside a 15 deg wedge over the
   inner band (0.12–0.45 R, where only hands live; numerals and ticks sit further out) is compared with
   the dial's typical wedge (circular median). Peaks of this excess are hand candidates, merged within
   10 deg; the excess in a middle band (0.50–0.72 R), which only long hands reach, separates minute
   from hour hands. No unbroken hub-to-tip run is required, so gaps, ornate hands and small hub errors
   are tolerated. Each candidate's angle is refined to a contrast-weighted centroid.
6. **Pivot from the hands.** The dial centre is not necessarily the hands' rotation centre
   (Zhuo et al. 2020 make the same point for meters). A line is fitted (Huber loss) to the
   cross-section centroids of each of the two strongest non-collinear hands; their intersection becomes
   the hub, and steps 4–6 are repeated (up to 3 times, moves limited to 0.2 R).
7. **Orientation from the dial's own symmetry.** Hour marks and numerals repeat every 30 deg and minute
   ticks every 6 deg. The phase of the 12th Fourier harmonic of the outer-band angular profile gives
   the dial rotation modulo 30 deg; the 60th harmonic refines it modulo 6 deg; an upright prior
   (|rotation| < 15 deg) and a harmonic-strength threshold decide whether to apply it. Applied in 51%
   of real images, median correction 3.3 deg (a 6 deg rotation is a 1-minute error).
8. **Decode** (proposal Algorithm 1). For each ordered pair of candidates (hour, minute):
   m = theta_M / 6, h = round(theta_H / 30 - m / 60) mod 12, residual r = wrap(theta_H - (30h + m/2)).
   Cost = (r / 2.5 deg)^2 + length prior (minute hand longer) + width prior (hour hand not thinner) +
   candidate strength + tail / thin-hand penalties. Two candidates closer than 12 deg pay the overlap
   penalty: a hand split into two near-identical ridges otherwise decodes as one of the 11
   hand-overlap instants with zero residual (e.g. 11:44 read as 8:44). A reading is flagged ambiguous
   when the swapped assignment costs almost the same.

## 4. Performance of the algorithmic reader

**Real benchmarks** (same crops as the classifier; top-1 within +-1 minute):

| | COCO | OpenImages | Clock Movies | All |
|---|---|---|---|---|
| Geometric baseline in the base paper (Sobel + Hough, appendix Table 7) | 9.7 | 7.7 | 8.2 | |
| Ours: STN rectification, hub-connected runs | 11.5 | 13.5 | 11.8 | 12.2 |
| + ellipse rectification, concentric hub | 14.5 | 19.7 | 15.1 | 16.2 |
| + overlap merge in decoding | | | | 17.7 |
| + orientation from 12/60-fold symmetry | | | | 19.9 |
| + pivot from hand lines | | | | 21.4 |
| + box fallback for non-circular dials | | | | 23.0 |
| + pie-slice evidence, 10 deg wedges | | | | 26.0 |
| + 15 deg wedges | 30.4 | 27.9 | 27.0 | 28.7 |
| **+ fit check: read every dial model (ellipse, box, STN, raw), keep the highest-quality reading** | 35.9 | 34.5 | 30.8 | 34.1 |
| **+ consensus over 4 dial models x 3 wedge widths (10/15/20 deg) (final)** | **39.2** | **37.4** | **33.2** | **37.0** |
| Final, classical-only (no STN hypothesis) | 37.7 | 36.4 | 32.8 | 36.0 |
| Learned selector instead of consensus (14 weights, COCO-trained) | 40.6 | 39.0 | 35.9 | 38.8 |
| Oracle selector (any of the 12 readings correct) | 61.3 | 58.0 | 56.6 | 59.0 |
| Variant: cluster-middle hand angle (not used) | | | | 22.1 (26.5 with fit check) |
| Learned classifier (reference) | 77.1 | 73.7 | 75.0 | 75.5 |

Wedge width (final pipeline otherwise; selected on COCO): 6 deg 20.4, 10 deg 26.0, 15 deg 28.7,
20 deg 28.8, 25 deg 27.9, 30 deg 26.0 (all images). Wider wedges find hands more robustly; beyond
~20 deg neighbouring structure and the other hand leak into the slice.

- Failure stages (final): both true hands among the candidates 39.4% (was 24.7% before the geometry
  fixes), one hand 27.8%, neither 30.9%, no candidates 1.9%. When both hands are found the time is
  correct 66% of the time.
- Accuracy vs tolerance: 28.7% (+-1 min), 33.0% (+-5), 35.7% (+-15), 48.5% (+-60); hour digit 40.8%.
  Most remaining errors are gross, not near misses.
- Frontal dials (ellipse axis ratio > 0.9, n = 1,868): 39.7% (classifier 82.7%). The reader is right on
  89 images where the classifier is wrong.
- Strata: axis ratio < 0.6 4.6%, 0.6–0.8 19.1%, 0.8–0.9 33.9%, > 0.9 39.7%; wristwatches 10.3%, tower
  clocks 27.7%, wall clocks 31.6%, post clocks 36.7%. Crop size no longer matters (25.6–31.1% in every
  size bin, including < 64 px).
- Worked examples from the angle gallery: "My Night at Maud's 11.44" was 8:44 (minute hand split into
  two ridges, decoded as an overlap instant), now 11:45; "I'm All Right Jack 7.29" (rectangular dial,
  no ellipse) is read 7:29 via the box fallback.

**SynClock with ground truth** (first-generation reader, hub-connected runs; 300 clocks per level):

| Level | Oracle rectification | Ellipse rectification | No rectification |
|---|---|---|---|
| 0 clean | 94.0 | 83.0 | 88.7 |
| 1 + second / alarm hands | 84.7 | 73.0 | 78.7 |
| 2 + random perspective | 83.0 | 5.3 | 3.0 |
| 3 + shadows, random lines | 66.7 | 3.0 | 3.0 |
| 4 + blur, noise, down-scaling | 65.7 | 2.3 | 2.0 |

- With correct geometry the hands are measured to a median 0.5 deg (clean) and under 1.1 deg at every level.
- SynClock's random homographies include strong in-plane rotation (often > 15 deg), beyond the
  orientation prior, hence the collapse at level >= 2 without oracle rectification.

**Consensus (final, 2026-12-12).** The fit check reads 4 dial models x 3 wedge widths and keeps the time
most readings agree on (+-2 min; ties by quality). Both hands among candidates 45.5% (decoded correctly
74%); median angle error 1.3 / 3.2 deg; frontal 46.6% (n = 1,211; classifier 82.2%); strongly tilted
13.0%; wristwatches 11.3%; crop-size bins 32–42%; tolerance 37.0 / 42.9 / 46.0 / 58.2 (+-1 / 5 / 15 / 60).
Clean subset (n = 324): consensus 50.9%, classical-only 51.2%, single dial model 49.1%, classifier 84.6%.
Latency, 1 CPU thread: single dial model 64 ms, consensus 403 ms, classifier 179 ms (GPU 13 ms).
Complementarity: reader right & classifier wrong 109 images (2.4 points), the reverse 1,829; consensus
support AUC 0.79 (classifier confidence 0.81); best COCO-tuned switching rule: OpenImages +0.0,
Clock Movies +0.2. H2 soft with consensus evidence: OpenImages 73.9, Clock Movies 74.5 (held out), null.
A fifth dial model (second rim ellipse) does not raise the oracle and lowers max-quality selection.

**Fit check, max-quality version (previous).** Reading quality = weaker chosen hand's peak-to-noise ratio minus a residual
penalty; no labels. Chosen dial models: box 27%, raw crop 26%, STN 24%, ellipse 23%. Final failure stages:
both hands among candidates 41.1% (decoded correctly 74%), one 31.5%, neither 27.3%. Median angle error when
near: 1.3 deg hour, 3.3 deg minute. Tolerance curve 34.1 / 39.4 / 43.0 / 55.5 (+-1 / 5 / 15 / 60 min).
Frontal (axis ratio > 0.9, n = 1,080): 45.8% vs classifier 82.2%; strongly tilted 9.5%; wristwatches 12.3%;
no dependence on crop size (30–39% in every bin). Right on 95 images where the classifier is wrong.
Fixed examples: Creepshow 10:25 (bad rim fit rejected -> raw crop, read 10:24), Fox and His Friends 5:36
(STN warp gives accurate angles, read 5:35). Still failing: Miracle on 34th Street (nearly overlapping
ornate hands), Army of Shadows (low-res tower clock).

**Clean scenes and compute** (`run_efficiency.py`). Clean subset, automatic: chosen model = ellipse with
axis ratio >= 0.9, crop >= 100 px, not mirrored/partial and not a wristwatch (TickTockVQA attributes);
n = 329. Geometric 49.8% vs classifier 86.0% (classical-only identical, 49.8%).
Classifier on SynClock-GT levels 0–4: 100.0 / 99.0 / 98.0 / 96.7 / 97.0 (it is trained on this generator).

| | Geometric, classical-only | STN + ResNet-50 |
|---|---|---|
| Parameters | 0 | 48.5 M (190 MB) |
| 1 CPU thread, single dial model | 64 ms | 197 ms |
| 1 CPU thread, all dial models + fit check | 180 ms | |
| GPU (RTX 3050) | | 17 ms |

Unoptimised Python; detector excluded; batch size 1.

### 4.1 Diagnosis: what makes an angle-based reader weak

**Controlled single-factor sweep** (`run_factors.py`; clean SynClock clocks, one lever changed at a
time, oracle geometry unless the lever is geometric; 150 clocks per row; top-1 accuracy):

| Lever | First reader (runs) | Final reader | Both hands found (first / final) |
|---|---|---|---|
| Baseline (clean, upright, centred) | 94.0 | 88.0 | 94.7 / 93.3 |
| Hub offset 0.03 R / 0.07 R / 0.15 R | 77.3 / 36.0 / 4.7 | 79.3 / 37.3 / 30.7 | 90.7 / 27.3 / 3.3 → 94.0 / 36.0 / 32.0 |
| Radius x0.8 / x1.2 | 95.3 / 90.7 | 86.7 / 58.7 | |
| In-plane rotation 10 deg / 30 deg | 3.3 / 0.0 | **66.7** / 0.0 | 0.0 / 0.0 → 72.7 / 0.0 |
| Tilt 30 deg / 50 deg, not rectified | 87.3 / 23.3 | 70.7 / 18.7 | |
| Resolution 128 / 64 / 32 px | 95.3 / 95.3 / 87.3 | 88.7 / 86.7 / 74.0 | |
| Blur 5 / 11 px | 95.3 / 93.3 | 86.7 / 88.0 | |
| Noise +-30 / +-60 | 86.0 / 44.7 | 86.0 / **84.0** | 90.7 / 53.3 → 93.3 / 94.0 |
| Hand contrast high / mid / low | 98.0 / 96.0 / 60.7 | 90.7 / 79.3 / 66.0 | |
| Thin hands (3 px) | 96.7 | 81.3 | |
| Equal hand lengths | 91.3 | 86.7 | |
| Second hand / alarm hand | 85.3 / 91.3 | 83.3 / 85.3 | |
| Hand shadows / 5 random lines | 81.3 / 75.3 | 63.3 / 59.3 | |
| Large Roman numerals / rectangular dial | 87.3 / 94.7 | 74.0 / 92.0 | |

- An angle-based reader is fragile to **geometry**, not to image quality: the time is read directly
  from angles, so the 12 o'clock direction and the hub must be right to within a few degrees. A 6 deg
  rotation alone is a 1-minute error; a hub offset of d shifts a measured angle by about d / r radians
  at radius r (0.03 R -> ~6 deg at mid-radius). It is robust to resolution, blur and dial shape.
- The final reader trades ~6 points on perfect clean clocks for robustness to the conditions real
  images have: rotation (3% -> 67%), large hub errors (5% -> 31%), heavy noise (45% -> 84%), low
  contrast. Its weak spots are clutter that falls inside a wide wedge (shadows, random lines,
  over-estimated radius) and thin hands.
- On real images, when both chosen hands are near the truth (within 30 deg, n = 1,573), the median
  angle error is 1.5 deg (hour hand) and 3.1 deg (minute hand), down from 1.9 / 4.1 deg; 27% of minute
  hands are still more than 6 deg (1 minute) off. Hour and minute errors are uncorrelated (r = -0.11),
  so the residual error is local (pivot and rectification), not a global rotation.
- Dial tilt remains the strongest real-image factor (axis ratio < 0.6: 4.6%), together with clock type
  (wristwatches: metallic hands, glare, sub-dials).
- Qualitative causes in the angle gallery: hands' pivot away from the dial centre (sub-dials,
  perspective); metallic or low-contrast hands and glare; overlapping hands plus a second hand;
  patterned or ornate dials; very low-resolution tower clocks.

## 5. Hour–minute consistency enforcement on the classifier (H2)

**Method.** Each candidate time t implies hand angles t/2 and 6(t mod 60). The classifier's 720-way
log-probabilities are re-scored with the measured hand evidence E (hub-connected run length within
+-delta degrees): score(t) = log p(t) + lambda [E(theta_h) + E(theta_m)] + mu [E(theta_m) - E(theta_h)],
over the classifier's top-k. Tuned on COCO, applied unchanged to OpenImages and Clock Movies.

**Measured evidence.** No reliable gain on held-out data with any front end so far. Final reader
(pie-slice evidence + fit check): soft re-ranking COCO 77.1 -> 77.9 (tuning set), OpenImages 73.7 -> 74.3,
Clock Movies 75.0 -> 74.8; targeted re-ranking (only swap / +-1 h twins) changes < 0.1 points.

**How good the evidence must be** (simulated evidence at the true angles; gain in points on the
held-out sets, classifier 74.3%):

| per-hand miss rate | sigma 0.5 deg | 2 deg | 5 deg | 10 deg |
|---|---|---|---|---|
| 0.0 | +7.6 | +7.4 | +5.5 | +0.2 |
| 0.3 | +5.6 | +5.0 | +2.3 | +0.2 |
| 0.6 | +3.4 | +2.7 | +1.5 | +0.6 |

- With both hands found to within ~2 deg, consistency enforcement adds up to +7.6 points (74.3 ->
  81.9%), more than the gap to the paper's own numbers, without retraining. Adding two spurious
  ridges per image lowers these gains by at most about 1 point.
- The real front end now finds both hands in 41% of images (26% earlier) and adds spurious ridges,
  which explains the null result. Requirement for a positive result: per-hand recall >= 70% at <= 5 deg.

## 6. Limitations to state in the paper

- Benchmark labels are noisy at the +-1 minute level (Section 2), so differences under ~1 point are
  not meaningful.
- The ellipse front end assumes an upright, roughly circular dial; rectangular dials and strong
  in-plane rotation are not handled.
- The COCO-trained detector may have seen COCO test images.
- One Clock Movies frame (`What About Bob? 6.26 p.m.png`) is missing (filename invalid on Windows).
