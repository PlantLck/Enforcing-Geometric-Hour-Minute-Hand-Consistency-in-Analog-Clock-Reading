# Project plan: geometric hour–minute consistency and an algorithmic clock reader

Status: draft for review (2026-12-10). Baseline reproduction is done and committed on branch `reproduction`.

## 0. Goals (as stated by the team)

1. Reimplement the base paper (Yang et al., CVPR 2022) and observe its failure states.
2. Apply improvements from later papers.
3. Explain the base model's unexpected failure on newer datasets (TickTockVQA: 18.54% full-time accuracy).
4. Present a novel approach that treats clock reading as geometry (hand-angle measurement and
   decoding) rather than a 720-way classification. The pipeline is: find the clock, crop and clean it,
   then sample thick rays from the dial edge to the hub over all angles, find the contrast ridges that
   are hands, and decode the time from their angles.
5. Deliverables: the codebase, a 6–9 page IEEE-style report (up to 10–12 with large font and
   references), and a 10–12 minute presentation.

Proposal hypotheses: **H1** a substantial share of errors are hand swaps; **H2** checking classifier
candidates against measured hand angles reduces swap errors without lowering accuracy and without
retraining; **H3** on clear, frontal, upright clocks a purely algorithmic reader matches the classifier.

## 1. What we already know (evidence gathered so far)

### 1.1 Baseline (released `full+++`, ours vs paper)

| | COCO | OpenImages | Clock Movies | All |
|---|---|---|---|---|
| Paper Table 3, top-1 (±1 min) | 80.4 | 77.3 | 79.0 | |
| Ours, top-1 (±1 min) | 77.1 | 73.7 | 75.0 | 75.5 |
| Ours, top-1 (±2 min, TickTockVQA tolerance) | 81.9 | 78.1 | 77.9 | 79.6 |
| Ours, swap-equivalence (±1) | 78.6 | 75.8 | 76.5 | 77.2 |
| Swap gap (±1), points | 1.5 | 2.1 | 1.5 | 1.7 |
| Swaps as share of all errors | 6.6% | 7.8% | 6.1% | 6.8% |

The torch 1.9 venv agrees on 98% of predictions, so library versions do not explain the 3–4 point gap
to the paper. The paper never says which checkpoint was released.

### 1.2 Implication for H1 (important)

Pure hand swaps are only ~7% of errors (1.7 points). On these benchmarks H1 as written ("a substantial
share") is likely **not** supported. TickTockVQA's VLMs show a similar 2–2.6 point swap gap. However,
hour–minute consistency also covers a second, larger error type:

- **Hour off by one** (105 images, 2.3 points): the minute is right but the hour hand is read one
  hour off. 50% of these occur within 10 minutes of the hour (uniform would be 35%), i.e. exactly when
  the hour hand sits near a numeral boundary. A consistency check fixes these by construction
  (at 2:55 the hour hand must be almost on 3, so 3:55 is impossible).
- **Hour wrong (other)** (152) and part of **Other** (329) may also be consistency violations.

**Proposed reframing:** H1 becomes "hand-consistency violations (swaps + hour-boundary errors) are a
measurable share of errors", reported with the full error taxonomy that `analyze.py` already produces.
This is a stronger and more honest story than swaps alone.

### 1.3 Facts from the papers that shape the design

- **Base paper, appendix §12, Table 7.** A classical Sobel + Hough reader (a 2017 hobby repo) scores
  **9.7 / 7.7 / 8.2** top-1 with the same detector crops: "the model struggles with variations in design,
  resolution, lighting and artefacts." This is the prior bar for an algorithmic reader. Our reader must
  clearly beat it. It will not reach ~77% on all images, which is why H3 is scoped to clear clocks and
  why the hybrid (H2) matters.
- **Base paper, appendix §11, Table 6.** Regression fails to train (COCO top-1 3–5% vs 59.6% for
  classification). This supports doing consistency at decode time rather than with a new loss.
- **Base paper, limitations §14.** The model cannot "use the cue of relative position of hands relative
  to the hour mark", and fails on artistic, backward and 24-hour clocks.
- **TickTockVQA (Choi et al., 2026).** 12,483 images: 7,236 train (VG, SBU, CC12M, ImageNet) and
  5,247 test (COCO 2,063, OpenImages 1,940, Clock Movies 1,244), i.e. the *same sources* as the base
  paper, but re-annotated and larger. Labels: hour, minute, optional AM/PM; attributes: environment,
  transformation (normal / flipped / partial), design (Arabic / Roman / none), clock type (includes
  845 graphic/illustrated). **No bounding boxes.** Metrics: hour, minute (±2 min), full-time, MAE,
  each in Baseline (strict) and Swap-equivalence settings. It's About Time zero-shot: hour 28.95,
  minute 25.00, full-time 18.54, MAE 135.15. Their method is LoRA SFT plus DPO with hand-swapped
  times as rejected answers (θh = 30h + m/2, θm = 6m), reaching 46.22% (Llama-3.2-11B).
  Official data: `huggingface.co/datasets/Jaeha-Choi/TickTockVQA`. A third-party copy with SAM3
  clock crops: `monica-sekoyan/TickTockVQA-segmented` (test 4,852 after dropping failed crops).
- **State Beyond Appearance (Hu et al., 2026).** MLLM dial reading; state = time, appearance = nuisance.
  Useful transferable ideas: circular state distance as the metric, Tol-1/Tol-5/MAE reporting,
  neighbouring-state tests, controlled synthetic ladders (Clean / View / Illum / Combined).
- **Meter-reading literature.** Shu et al. 2023 rectify with an improved STN, which supports reusing
  the base STN. Xiao et al. 2024 rectify from the fitted dial contour and beat STN on meters (98.5%).
  Long et al. 2025 use improved ellipse fitting with dial-centre correction. Zhang et al. 2025
  (water meters) show modelling how one pointer constrains another lifts accuracy from 29.1 to 89.8%.
- **SynClock (verified in code).** The hour hand is drawn at its physical position (hour + minute/60);
  the hour hand is 0.3–1.0× the minute-hand length and at least as thick. Two quirks worth reporting:
  (a) `time_minute` is sampled from 0..60 inclusive; minute 60 is relabelled 0 **without** incrementing
  the hour, while the hand is drawn at the next hour, so ~1.6% of synthetic labels are one hour off;
  (b) the minute hand is drawn with up to +59 s of second offset, but the label ignores seconds.
  Quirk (a) is a plausible contributor to the hour-off-by-one errors.

### 1.4 Hypothesis for the 18.54% on TickTockVQA (goal 3)

The released model was trained and evaluated on detector crops with 20% context, and TickTockVQA gives
whole images. COCO and OpenImages clocks are often tiny, and a 224×224 resize of the whole frame
leaves a clock of a few pixels. Secondary factors: 845 illustrated clocks, flipped and partial clocks,
and label differences. The test is straightforward because the same sources overlap with our CSVs.

## 2. Architecture

New code goes in new files, and existing files keep the "# ORIGINAL:" convention. Everything runs from
`src/` and writes the same `predictions.csv` schema, so `analyze.py` and `compare_runs.py` work
unchanged on every method.

```
src/
  clockread/                      new package
    timeutil.py      minutes <-> angles, circular error, swap(t), mirror etc., H:MM formatting
                     (moves the helpers now inside analyze.py; analyze.py imports them)
    metrics.py       ±1 / ±2 accuracy, hour / minute accuracy, swap-equivalence, MAE,
                     TickTockVQA-compatible definitions; per-attribute breakdowns
    detect.py        clock boxes: CSV boxes (benchmarks) | torchvision Faster R-CNN COCO "clock"
                     class (no extra install) | optional SAM3 crops from the HF derivative
    rectify.py       (a) base STN homography applied to the native-resolution crop, not 224 px
                     (b) ellipse fit (cv2.fitEllipse on dial-rim edges; Fitzgibbon) -> circle,
                         with hub-based centre correction (Long et al.)
    polar.py         thick-ray sampling: for theta in 0..360 (0.5 deg), integrate a ray of
                     width w from r_in to r_out; returns polar image P(r, theta) and background
                     model (median of the annulus), polarity auto-detect (dark-on-light or inverse)
    hands.py         ridge profile S(theta) = contrast run that is connected to the hub;
                     per-candidate length L, width W, contrast C; suppresses tick marks / numerals
                     (outer band only, periodic), tails (opposite a longer ridge, short), shadows
                     (parallel, lower contrast, not hub-connected); returns top-K candidates
    decode.py        proposal Algorithm 1 over candidate pairs plus length/width priors
                     (minute longer, hour thicker); handles overlap (one ridge) and second hands
                     (triples); outputs time, residual, ambiguity flag, confidence
    consistency.py   H2: re-score the classifier's 720-way distribution with hand evidence
                     score(t) = log p(t) + lambda * [S(theta_h(t)) + S(theta_m(t))] - mu * residual
                     (soft version; no hard hand extraction needed) and a hard top-k veto version
    data/
      benchmarks.py  COCO / OpenImages / Clock Movies via existing CSVs (reuses eval_export logic)
      ticktock.py    TickTockVQA loader (HF parquet), join to our CSVs by image name where possible
      synclock_gt.py copy of gen_clock that also returns exact hand angles, hub, radius, and takes
                     a difficulty level (clean -> +homography -> +artefacts -> +blur/noise)
  eval_export.py     + --save_logits (720-way softmax per image, .npy) so H2 runs without the CNN
  run_geometric.py   algorithmic reader over any dataset -> predictions.csv + debug images
  run_consistency.py H2 re-ranking over saved logits + hand evidence -> predictions.csv
  run_ticktock.py    base model on TickTockVQA: whole image | detector crop | SAM3 crop
  make_figures.py    report figures (pipeline, polar profiles, error taxonomy bars, ladders)
```

Debug output per image for the geometric reader: the rectified dial with detected hub, rim and hands
drawn on it, plus the polar image with S(theta). The gallery (`analyze.py`) gets a third panel. These
are the main report figures and the fastest way to debug.

### 2.1 Algorithmic reader detail (goal 4)

1. **Detect and crop** (detect.py). Benchmarks use the CSV boxes; new images use Faster R-CNN "clock".
2. **Rectify** (rectify.py). Default: STN homography at native resolution, because it is already
   trained for real clocks. Alternative: ellipse fit plus centre correction. The two are compared
   in an ablation.
3. **Locate the hub.** Start at the rectified centre, then refine by maximising the number of
   hub-connected ridges (the hands converge on the hub) inside a small search window.
4. **Thick-ray scan** (polar.py). Sample P(r, theta) with ray width ~3–6% of the radius. Normalise
   each radius by the dial background. Hands are long runs from the hub outward; ticks and numerals
   live only in the outer band.
5. **Extract hands** (hands.py). Peaks of S(theta) with non-maximum suppression; keep the top 2–4
   candidates with length, width and contrast.
6. **Decode** (decode.py). Algorithm 1: for each pair and each assignment, compute the residual
   wrap(theta_H - (30h + m/2)); combine it with length and width priors; flag ambiguous readings.

## 3. Experiments (mapped to hypotheses and goals)

| ID | Question | Data | Output |
|---|---|---|---|
| E0 | Baseline and failure taxonomy (done) | COCO, OI, Clock Movies | Tables in §1.1, gallery |
| E1 | Why 18.54% on TickTockVQA? (goal 3) | TickTockVQA test | Acc. for whole image vs detector crop vs SAM3 crop; per attribute (illustrated, flipped, Roman…); label agreement on images shared with our CSVs |
| E2 | H1 reframed | all real sets | Error-type shares; swap gap; hour-boundary analysis |
| E3 | H2 consistency re-ranking | all real sets | Acc. on/off; k; lambda; which error types are fixed or broken (`compare_runs.py`) |
| E4 | Angle-noise sensitivity of H2 | SynClock-GT | Acc. vs injected angle noise (the 15° residual limit) |
| E5 | H3 algorithmic reader | SynClock-GT ladder, then real sets | Acc. and angle error per difficulty level; real sets overall and on a "clear" subset; vs Hough baseline (9.7%) |
| E6 | Rectification ablation | real sets | STN vs ellipse fit vs none, for the algorithmic reader |
| E7 | Later-paper improvements on the classifier (optional) | TickTockVQA train | Fine-tune with circular soft labels (Hu et al.) and a swap-margin loss (classifier analogue of Swap-DPO); evaluate on all sets |

"Clear" subset definition (needed for H3): TickTockVQA `transformation = normal`, not
graphic/illustrated, rim ellipse axis ratio > 0.8, crop side ≥ 100 px, and Laplacian-variance
sharpness above a threshold. This is computed automatically, so it is reproducible, and 100 images
are spot-checked by hand.

## 4. Phases and order of work

| Phase | Work | Depends on | Effort |
|---|---|---|---|
| P1 | `timeutil` / `metrics` refactor; `--save_logits`; ±2 and swap-equivalence in `analyze.py` | – | small |
| P2 | TickTockVQA download and loader; Faster R-CNN detector; E1 | P1 | medium |
| P3 | SynClock-GT generator with angles and difficulty ladder | – | small |
| P4 | polar / hands / decode on SynClock-GT (E5 synthetic) with debug figures | P3 | large (core) |
| P5 | Rectification at native resolution, hub refinement, real-image tuning (E5 real, E6) | P4 | large |
| P6 | Consistency re-ranking (E3, E4) | P1, P4 | medium |
| P7 | Optional classifier fine-tune (E7) | P2 | medium |
| P8 | Figures, report (IEEE LaTeX), slides | all | medium |

P3–P4 can run in parallel with P2, so the two team members can split: one takes the data and
evaluation track (P1, P2, E1, E2), the other takes the geometric track (P3, P4, P5), and both meet at P6.

## 5. Risks

- **Tiny clocks.** Many COCO and OpenImages clocks are under 60 px; ray scanning has too few pixels.
  Mitigation: report accuracy against crop size, and let H2 fall back to the classifier.
- **Ornate hands, counterweight tails and shadows** (the 6:06 example shows all three). Mitigation:
  hub connectivity, tail suppression, and a width/contrast profile rather than a single peak.
- **Similar-length hands.** These are exactly the swap cases; the residual check is the only cue and
  needs about 1–2° hour-hand precision (the wrong assignment is off by at most 15°).
- **Label noise** in the benchmarks (e.g. 000000014412.jpg, labelled 6:06, reads as 6:25).
  TickTockVQA re-annotated the same sources, so E1 measures the disagreement rate.
- **TickTockVQA access.** It is several GB, uses mixed per-image licences, and the HF repo may be gated.
  It is used only for evaluation and is not redistributed.
- **Time.** P4 and P5 are open-ended; the go/no-go is SynClock-GT clean accuracy ≥ 95% before tuning
  on real images.

## 6. Report and presentation outline

Report (IEEE two-column, LaTeX `IEEEtran`): Introduction; Related work (base paper, TickTockVQA,
Hu et al., meter reading); Reproduction (setup, data quirks, library study, the gap); Error analysis
(taxonomy, swaps vs hour-boundary errors, label noise); Method (consistency re-ranking; algorithmic
reader); Experiments E1–E6; Discussion and limitations; Conclusion.

Presentation (10–12 min, ~12 slides): problem, base model, reproduction, failure taxonomy with gallery
examples, TickTockVQA finding, the geometric idea (one diagram plus polar profile), results for H2 and
H3, takeaways.
