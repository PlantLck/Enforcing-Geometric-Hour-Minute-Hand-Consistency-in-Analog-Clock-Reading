# Presentation skeleton (10–12 min, 12 slides)

Story in one line: *a 2022 specialist network is far better than geometry at reading clocks in the wild,
but its failures and a geometric reader's failures are both mostly geometric, and the geometric reader
still has measurable room to improve, especially in clean, low-compute settings.*

Figures are in `figures/` (PNG versions for slides). Numbers match `main.tex`.

---

### 1. Title (0:20)
Enforcing Geometric Hour–Minute Hand Consistency in Analog Clock Reading — Final Report.
Max Locke, Maxwell Spalding · CS 5404.
*Visual:* `fig_pipeline.png` panel (b) as background.

### 2. The problem (0:50)
- Reading a clock = two angles; the hour hand must agree with the minute hand (6°/min vs 0.5°/min).
- *It's About Time* (CVPR 2022): detector → STN → 720-way ResNet classifier, ~80% on real clocks.
- Its highlighted failure: 10:31 read as 6:51 (hands swapped) — "not yet able to reason to this level".
- Our four goals: reproduce + diagnose, enforce consistency, explain TickTockVQA, build an algorithmic reader.
*Speaker note:* the proposal's premise in one sentence: the relationship is deterministic, so enforce it.

### 3. Reproduction (0:50)
- Released model: COCO 77.1 / OpenImages 73.7 / Clock Movies 75.0 (paper 80.4 / 77.3 / 79.0).
- Rebuilt the 2021 stack (PyTorch 1.9): same numbers, 98% identical predictions → not a library effect.
- Two annotations of the same images disagree: COCO only 57% identical, 5.9% > 5 min apart.
*Visual:* Table 1 + `fig_label_noise.png` (6:06 vs 6:26 vs model 6:25).
*Note:* rigor point — we checked the software stack and the labels before trusting any gap.

### 4. Where the classifier fails (0:50)
- Error taxonomy (`fig_taxonomy.png`): hand swaps only 6.8% of errors (1.7 points).
- Hour-off-by-one 2.3 points, clustered within 10 min of the hour.
- Consistency violations cap any fix at 4.7 points → H1 not supported as worded.

### 5. TickTockVQA: 18.54% is an input-scale artefact (1:10)
- Whole image (their protocol): 20.5% — reproduces 18.54 (MAE 135.1 vs 135.15).
- + off-the-shelf COCO clock detector: **72.6%** vs best fine-tuned VLM 46.2%.
- Unseen-by-detector sources: OpenImages 66.6%, Clock Movies 74.6%.
*Visual:* `fig_ticktock.png`. *Note:* emphasise experimental rigor — reproduce first, then change one thing.

### 6. Consistency enforcement on the classifier (H2) (1:00)
- Re-score the 720 classes with measured hand evidence at θh = t/2, θm = 6(t mod 60).
- Measured evidence: no held-out gain (within ±0.5); readers fail on the same images (109 vs 1,829).
- Simulated evidence (`fig_sensitivity.png`): +7.6 points if hands are found within ~2° → 81.9%, above the paper.
- Requirement: ≥70% per-hand recall at ≤5° — a target for the geometric front end.

### 7. The algorithmic reader (1:10)
`fig_pipeline.png`: crop + rim ellipse → rectified dial → thick-ray polar image → pie-slice profile → Algorithm 1.
- No learned classifier; time computed from angles; residual check between hands.
- Pie slices = "which wedge has more contrast than the rest", tolerant to gaps and ornate hands.

### 8. What limits a geometric reader? (1:00)
`fig_factors.png`: one factor at a time on SynClock.
- Robust to resolution (93% at 64 px), blur, thin hands, numerals.
- Fragile to geometry: 10° rotation → 3%; hub off by 7% of R → 36%; 6° = 1 minute.
*Note:* this diagnosis drove every later improvement.

### 9. Fixing the geometry (1:00)
`fig_ablation.png`: 12.2% → 37.0% on 4,470 images (~4× the Sobel+Hough baseline 9.7/7.7/8.2).
- Rim ellipse + box fallback, orientation from the dial's 12/60-fold symmetry, pivot from hand lines,
  split-hand merge, pie slices, and a fit check: read 4 warps × 3 slice widths, keep the time most
  readings agree on (+8.3 over a single warp, no learned weights).
- Rotation 3% → 67%, large hub errors 5% → 31%, heavy noise 45% → 84% on SynClock.
- Classical-only (no STN) 36.0%.

### 9b. The selector is now the bottleneck (0:30)
Table 5: some reading is correct for 59% of images; consensus picks 37.0%, a 14-weight learned
selector 38.8%. Seeing the hands is no longer the main problem — choosing the right reading is.

### 10. Where it still fails (0:50)
`fig_qualitative.png`, `fig_strata.png`.
- Fixed: *Maud's* (split hand), rectangular dial (box), *Creepshow* (bad rim fit rejected), *Fox* (5:35).
- Still failing: nearly overlapping ornate hands (*Miracle on 34th Street*), low-res tower clock.
- Tilt: 46.6% frontal vs 13.0% strongly tilted; wristwatches 11.3%.
- *Fox* story: true angles decode exactly to 5:36; with the ellipse warp the measured angles were 6° off and
  the check picked 7:29 → the premise holds, the measurement must be ~2° accurate.

### 11. Clean scenes and compute (0:50)
Table 6. Clean subset (n = 324, automatic criteria): geometric 49.1–50.9% vs network 84.6%.
- Geometric: 0 parameters, 64 ms/image on one CPU thread (single warp; 403 ms full consensus);
  network: 48.5 M parameters (190 MB), 179 ms on the same thread, 13 ms on a GPU.
- Edge argument: a known, frontal clock needs no GPU and no weights — at an accuracy cost.

### 12. Takeaways (0:40)
- Neural reader ≫ geometric reader in the wild; but both are limited by geometry.
- TickTockVQA's low number for the specialist model is an evaluation artefact (20.5 → 72.6%).
- Consistency enforcement is worth up to +7.6 points once hand angles reach ~2°.
- Geometric reader: ~4× the prior geometric baseline through targeted, explainable fixes — still room to improve.
Questions.
