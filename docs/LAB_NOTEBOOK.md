# Results so far (2026-12-10)

All numbers are top-1 accuracy with the base paper's criterion (circular error <= 1 minute) unless
stated. "tt_full" is the TickTockVQA-style full-time accuracy (hour exact, minute within +-2).
Commands to regenerate each table are given; all run from `src/`.

## E0. Baseline reproduction (`eval_export.py`, `analyze.py`)

| | COCO | OpenImages | Clock Movies |
|---|---|---|---|
| Paper, Table 3 | 80.4 | 77.3 | 79.0 |
| Released `full+++`, torch 2.14 | 77.1 | 73.7 | 75.0 |
| Released `full+++`, torch 1.9 venv | 76.9 | 74.1 | 74.4 |

The two library stacks agree on 98% of predictions. The gap to the paper is not a library effect.

## E2. Error taxonomy and H1 (`analyze.py`)

- Pure hand swaps are 6.8% of errors (swap-equivalence gap 1.7 points): H1 as originally worded is
  not supported.
- "Hour off by one" (minute right, hour wrong by one) is another 2.3 points, and 50% of those occur within 10
  minutes of the hour (35% expected by chance). It is a hand-consistency failure too.
- Ceiling for any consistency fix on the classifier: swaps + hour-off-by-one = 4.7 points.

## E1. Why 18.54% on TickTockVQA? (`run_ticktock.py`)

TickTockVQA test, 5,247 images (COCO 2,063, OpenImages 1,940, Clock Movies 1,244), released model:

| Input | n | top-1 (+-1) | tt_full | tt_full swap-eq. | hour acc. | MAE (min) |
|---|---|---|---|---|---|---|
| Whole image (as TickTockVQA evaluates) | 5,247 | 19.1 | **20.5** | 23.3 | 28.9 | 135.1 |
| Base paper's own boxes (CSV) | 4,162 | 75.7 | 78.2 | 81.1 | 82.3 | 27.9 |
| Off-the-shelf Faster R-CNN "clock" box | 5,247 | 70.1 | **72.6** | 75.5 | 77.5 | 35.8 |

- Whole-image input reproduces the paper's figure (20.5 vs 18.54 reported; MAE 135.1 vs 135.15).
- **Adding a standard COCO detector raises full-time accuracy from 20.5% to 72.6%.** That is far above
  the best fine-tuned VLM in the TickTockVQA paper (ITGR, Llama-3.2-11B: 46.22%). The low number is
  an input-scale artefact (the model expects a tight clock crop), not a failure to read clocks.
- Caveat: the torchvision detector was trained on COCO train2017, so some COCO test images may have
  been seen by the detector (not by the clock reader). OpenImages and Clock Movies are unaffected:
  66.6% and 74.6% tt_full with the detector.
- Remaining weak spots (detector crops): wristwatches 35.3%, "ETC" clocks 58.7%, partial clocks
  47.9%, flipped clocks 25% (n = 12).
- **Label agreement** with the base-paper CSVs on shared images: Clock Movies 99.8% identical,
  OpenImages 95.8%, COCO only 57.0% identical (88.4% within 1 minute, 5.9% differ by more than
  5 minutes). Example: 000000014412.jpg is 6:06 in the base CSV and 6:26 in TickTockVQA. The model
  predicts 6:25, so the base label is wrong.

## E5. Algorithmic reader (`run_synclock.py`, `run_geometric.py`)

SynClock-GT with oracle rectification (300 clocks per level):

| Level | top-1 | hour acc. | median hour-hand error | median minute-hand error |
|---|---|---|---|---|
| 0 clean | 94.0 | 96.7 | 0.51 deg | 0.44 deg |
| 1 + second/alarm hands | 84.7 | 88.3 | 0.49 | 0.66 |
| 2 + perspective | 83.0 | 87.7 | 0.50 | 0.55 |
| 3 + shadows, random lines | 66.7 | 73.3 | 0.87 | 1.09 |
| 4 + blur, noise, down-scaling | 65.7 | 75.3 | 0.88 | 0.86 |

Real benchmarks (detector crop -> STN homography at native resolution -> thick-ray reader; no classifier):

| | COCO | OpenImages | Clock Movies |
|---|---|---|---|
| Geometry-based baseline in the base paper (Sobel + Hough, appendix Table 7) | 9.7 | 7.7 | 8.2 |
| Ours, algorithmic reader | **11.5** | **13.5** | **11.8** |
| Learned classifier (for reference) | 77.1 | 73.7 | 75.0 |

Failure decomposition on real images: both true hands are among the candidates in only 18% of images
(neither in 43%). When both are found, decoding is right 52% of the time. Accuracy does not depend on
crop size or sharpness, so the bottleneck is dial and hub localisation and clutter (bezels, shadows,
ornate hands), not resolution. Front-end variants tried, none better than the STN centre + small hub
search: Hough-circle dial detection, wider hub search, radial line-voting hub, local-contrast (top-hat)
evidence field.

## E3. H2: consistency re-ranking of the classifier (`run_consistency.py`)

Tuned on COCO, applied unchanged to OpenImages and Clock Movies:

| | COCO (tuning) | OpenImages (held out) | Clock Movies (held out) |
|---|---|---|---|
| Classifier | 77.1 | 73.7 | 75.0 |
| + soft re-ranking with measured hand evidence | 77.6 | 73.5 | 74.6 |
| + targeted re-ranking (only swap / +-1 h twins) | 77.1 | 73.7 | 74.9 |

With the current front end, H2 is a null result.

## E4. How good must the evidence be? (`run_h2_sensitivity.py`)

Simulated evidence at the true hand angles with angle noise sigma, per-hand miss rate, and spurious
ridges; classifier re-ranked; tuned on COCO, gain on held-out OpenImages + Clock Movies (classifier
74.3%), in points:

| spurious ridges | miss rate | sigma 0.5 deg | 2 deg | 5 deg | 10 deg |
|---|---|---|---|---|---|
| 0 | 0.0 | +7.6 | +7.4 | +5.5 | +0.2 |
| 0 | 0.3 | +5.6 | +5.0 | +2.3 | +0.2 |
| 0 | 0.6 | +3.4 | +2.7 | +1.5 | +0.6 |
| 2 | 0.0 | +7.6 | +7.0 | +5.5 | +1.0 |
| 2 | 0.3 | +5.0 | +4.0 | +3.0 | -0.1 |
| 2 | 0.6 | +2.7 | +1.6 | +0.9 | -0.1 |

Consistency enforcement can add up to +7.6 points, enough to take the released model above the
paper's own numbers, *if* both hands are found with about 2 degree accuracy. Our real-image front end
misses about 60% of hands and produces strong spurious ridges, which is consistent with the measured
null result. The requirement for future work is precise: per-hand recall >= 70% at <= 5 degrees error.

## E6. Ellipse-fitting front end (added later on 2026-12-10)

`clockread/ellipse.py`: edge contours -> Fitzgibbon direct least-squares ellipses -> edge-support
scoring -> affine ellipse-to-circle warp (up direction kept). Hub search replaced by a concentric
score (sharpness of the angle-averaged gradient profile); the old hand-based hub score was biased
(drifts ~0.1 R along a hand; SynClock clean 92% -> 27%).

300-image real dev subset: STN 14.0% (both hands among candidates 18%) | STN without hub search 16.3% |
ellipse 22.5% (30%) | ellipse without hub search 20.3% | STN then ellipse 15.4%.
Full real run (default now `--rectify ellipse`): COCO 14.5, OpenImages 19.7, Clock Movies 15.1
(was 11.5 / 13.5 / 11.8); both hands found 26%; ellipse found in ~80% of crops (STN fallback otherwise).
SynClock (`run_synclock.py --rectify ellipse|none|oracle`): ellipse 83 / 73 / 5 / 3 / 2 by level;
fails from level 2 because the random homographies include in-plane rotation, which a circle fit cannot
recover. H2 with the new evidence: COCO 77.7 (tuning), OpenImages 73.7, Clock Movies 75.0, still null.

Paper-ready summary of everything: `FINDINGS.md`.

## E8. Geometry fixes and pie-slice evidence (2026-12-11)

Real benchmarks, all 4,470 images, cumulative: ellipse + concentric hub 16.2 -> overlap merge 17.7 ->
orientation (12/60-fold Fourier phase) 19.9 -> pivot from hand lines 21.4 -> box fallback 23.0 ->
pie-slice evidence 10 deg 26.0 -> 15 deg 28.7 (COCO 30.4, OpenImages 27.9, Clock Movies 27.0).
Hybrid (wedge detection + run measurement) 18.2. Wedge widths 6/10/15/20/25/30: 20.4/26.0/28.7/28.8/27.9/26.0.
Defaults of run_geometric.py now = final configuration. H2 with the new evidence: OpenImages 74.1,
Clock Movies 74.7 (held out), still null. Factor sweep re-run for 'run' vs 'final'
(results/factors/factors.csv). Gallery: results/geometric/analysis/angle_gallery.html.

## Open items

- Front end: dial/hub localisation on real images (ellipse fitting in the unwarped crop with centre
  correction, Long et al. 2025; or a small learned hub/keypoint head).
- Optional E7: fine-tune with circular soft labels plus a swap margin.
- Clear-subset definition for H3 (TickTockVQA attributes + size + sharpness) and the report figures.
