# Enforcing Geometric Hour–Minute Hand Consistency in Analog Clock Reading

Code for our CS 5404 final project (Missouri S&T), by Max Locke and Maxwell Spalding.

The project builds on **"It's About Time: Analog Clock Reading in the Wild"** (Charig Yang, Weidi Xie,
Andrew Zisserman, CVPR 2022): [paper](https://arxiv.org/abs/2111.09162) ·
[original code](https://github.com/charigyang/itsabouttime) ·
[teaser video](https://youtu.be/cbiMACA6dRc). We

1. reproduce the released It's About Time model on its three benchmarks (COCO, OpenImages, Clock Movies),
   on current libraries and on the 2021-era library versions;
2. re-evaluate it on TickTockVQA (Choi et al., CVPR Findings 2026) and show that the 18.54% reported
   there is an input-scale effect (72.6% with an off-the-shelf detector crop);
3. study its errors (hand swaps, hour off by one, mirrored and rotated readings), test hour–minute
   consistency enforcement (H2) on the classifier, and measure how accurate hand evidence would have to be;
4. build an **algorithmic clock reader** with no learned time classifier: ellipse rectification,
   pie-slice hand evidence, a pivot estimated from the hands, orientation from the dial's symmetry,
   and a fit check over several dial models. It reaches 37.0% top-1 (±1 min) on the real benchmarks,
   up from 8–10% for the geometric baseline in the base paper.

The numbers are in [RESULTS.md](RESULTS.md), and the report and slides are in [report/](report/).

The original authors' code is in `src/` and left as it was. Where a line had to change to run on current
libraries, the original line is kept as a comment marked `# ORIGINAL:` with the replacement directly
below it marked `# FIX:`. Everything we added is in new files. The original README is kept at
[docs/ORIGINAL_README.md](docs/ORIGINAL_README.md).

---

## 1. Installation

The original repository listed only package names ("pytorch (used 1.9, any reasonable version should
work)"). We pin every version and recommend a virtual environment so that results can be reproduced
exactly.

**Tested setups**

| Environment | Python | PyTorch | OS / GPU | Used for |
|---|---|---|---|---|
| main (`requirements.txt`) | 3.14.4 | 2.14.1 (CUDA 12.6) | Windows 10, RTX 3050 4 GB | all results |
| legacy (`requirements-legacy.txt`) | 3.9 | 1.9.0 (CUDA 11.1) | same machine | check against 2021 libraries |

The two environments agree on 98% of individual predictions. A GPU is optional: everything runs on
the CPU, and the classifier evaluation only becomes slower. Linux and macOS should work, since all paths are
relative and nothing is Windows-specific, but we have only tested on Windows.

**Step 1: create and activate a virtual environment** (from the repository root)

```bash
# Windows (PowerShell)
py -3.14 -m venv .venv          # or: python -m venv .venv   (Python >= 3.10)
.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

**Step 2: install PyTorch** for your hardware (exact versions we used):

```bash
# NVIDIA GPU (CUDA 12.6 wheels)
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
# CPU only (Windows / Linux)
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
# macOS
python -m pip install torch==2.14.1 torchvision==0.29.1
```

If these exact versions are not available for your platform, install the closest PyTorch 2.x
from [pytorch.org](https://pytorch.org/get-started/locally/). The other packages do not depend on it.

**Step 3: install the remaining packages**

```bash
python -m pip install -r requirements.txt
```

`requirements-lock-cu126.txt` pins everything, including the CUDA build of torch, in one file.

**Optional: 2021-era environment.** This reproduces the original authors' library versions:
Python 3.9, torch 1.9.0+cu111, kornia 0.5.11 and the rest pinned in the file.

```bash
python -m pip install uv
python -m uv venv --python 3.9 .venv-torch19
python -m uv pip install --python .venv-torch19/Scripts/python.exe -r requirements-legacy.txt   # Windows
python -m uv pip install --python .venv-torch19/bin/python        -r requirements-legacy.txt    # Linux
```

## 2. Weights and data

The full instructions are in [DATASETS.md](DATASETS.md). In short, run from `src/`:

```bash
cd src
python download_data.py --weights      # released It's About Time checkpoints -> models/ (~190 MB)
python download_data.py --ticktock     # optional: TickTockVQA test split -> data/ticktockvqa/ (~3 GB)
python check_setup.py                  # checks versions, weights and every benchmark image
```

The COCO, OpenImages and Clock Movies evaluation images come from the original authors'
[Google Drive folder](https://drive.google.com/drive/folders/14FFDev1Omia_6E48Csw22kfbVAlW10hd?usp=sharing).
Unzip them anywhere under `data/`; the scripts search `data/` recursively and match file names to the
annotation CSVs (`data/*_final.csv`, included). `check_setup.py` reports how many images it matched.

## 3. Using the pretrained model (as in the original repository)

All scripts run from inside `src/` and use relative paths.

- `python predict.py`: predicts on pre-cropped images (by default `data/demo`).
- `python eval.py`: the original evaluation and should print the per-benchmark accuracy.
- `python eval_export.py --save_outputs`: our evaluation. It runs the same model over every benchmark
  image and writes `results/full+++/predictions.csv` (one row per image: prediction, label, error,
  top-3, detector IoU), the STN-warped 224×224 image the classifier reads, and the softmax outputs used
  by the later steps. It takes about 5 minutes on a GPU.

## 4. Reproducing our results

Run in this order, from `src/`. Every script writes to `results/` and prints the table it produces.
Rough times are for our machine (RTX 3050, 8-core CPU).

| Step | Command | Produces | Time |
|---|---|---|---|
| Reproduction | `python eval_export.py --save_outputs` | Table: reproduction | 5 min (GPU) |
| Error taxonomy | `python analyze.py` | error types, `analysis/gallery.html` | 1 min |
| TickTockVQA | `python run_ticktock.py` | whole image vs. paper boxes vs. detector crop | 20 min (GPU) |
| Algorithmic reader | `python run_geometric.py` | final reader, 37.0% | CPU, all cores |
| Reader analysis | `python analyze_geometric.py` | failure stages, strata, `angle_gallery.html` | 1 min |
| Selection study | `python run_selection.py` | consensus / learned selector / oracle | 1 min |
| H2 consistency | `python run_consistency.py --mode soft` | re-ranking the classifier | 2 min |
| H2 sensitivity | `python run_h2_sensitivity.py` | gain vs. evidence quality | 2 min |
| SynClock ladder | `python run_synclock.py --n 300 --rectify oracle --out_dir ../results/synclock_oracle` | reader on synthetic clocks | 5 min |
| Single-factor sweep | `python run_factors.py --n 150` | one lever at a time | 10 min |
| Clean subset, latency | `python run_efficiency.py` | clean scenes, ms per image, parameters | 10 min |
| Figures | `python make_figures.py` | all report figures -> `report/figures/` | 1 min |

Useful options:
- `run_geometric.py --limit 300` gives a quick run on a random subset of 300 images. Debug figures go to `<out_dir>/debug/`.
- `run_geometric.py --select first|quality|consensus` sets the fit-check rule.
- `run_geometric.py --no_stn` gives the classical-only reader, with no learned component after the detector.
- `run_geometric.py --wedge_deg 10 --wedge_list` uses a single wedge width.
- `run_geometric.py --evidence run`, `--no_orient`, `--pivot_iters 0` and `--fallback stn` switch off
  individual parts of the reader (see RESULTS.md, "Levers").
- `analyze.py --pred <predictions.csv>` gives the error taxonomy and gallery for any run.
- `compare_runs.py --a <csv> --b <csv>` compares two runs image by image.
- `../.venv-torch19/Scripts/python.exe eval_export.py --out_dir ../results_legacy` repeats the evaluation in the legacy environment.

## 5. Training (original code, unchanged)

We did not retrain. The original training pipeline is still included and works with the fixes above:

- `sh full_cycle.sh` runs everything.
- To run the steps individually:
  - `train.py` trains on SynClock, which is generated on the fly by `SynClock.py`.
  - `generate_pseudo_labels.py` uses the model to generate pseudo-labels for the timelapse videos.
  - `train_refine.py` trains on SynClock plus the timelapse videos.
  - The last two steps can be repeated.

The timelapse data is in the authors' Google Drive folder.

## 6. Repository layout

```
src/                         original code (fixes marked # ORIGINAL: / # FIX:) plus our scripts
  eval_export.py             evaluation of the released model -> predictions.csv, warped images, softmax
  analyze.py                 error taxonomy (swaps, mirrored, rotated, hour off by one, ...) + HTML gallery
  run_ticktock.py            released model on TickTockVQA (whole image / paper boxes / detector crop)
  run_consistency.py         H2: hour-minute consistency re-ranking of the classifier
  run_h2_sensitivity.py      H2 gain as a function of simulated hand-evidence quality
  run_geometric.py           the algorithmic reader on the real benchmarks
  analyze_geometric.py       failure stages, strata, angle gallery
  run_selection.py           fit-check selection rules
  run_synclock.py            reader on SynClock with ground-truth hand angles
  run_factors.py             single-factor sweep on synthetic clocks
  run_efficiency.py          clean subset, latency, parameters
  make_figures.py            report figures
  download_data.py           weights + TickTockVQA download
  check_setup.py             environment / data check
  clockread/                 the algorithmic reader as a package
    ellipse.py               rim ellipse fit (Fitzgibbon), ellipse->circle warp, detector-box fallback
    rectify.py               STN warp at native resolution, concentric hub search
    polar.py                 thick-ray polar scan
    hands.py                 hand candidates: pie slices (default), hub-connected runs
    orient.py                orientation from 12/60-fold dial symmetry, pivot from hand lines
    decode.py                Algorithm 1 decoding with hand-length / width priors
    reader.py                full reader
    timeutil.py, metrics.py  angle <-> time, swap and flip transforms, metrics
    data/synclock_gt.py      SynClock with ground-truth angles, difficulty levels, single-factor controls
data/*_final.csv             annotation CSVs from the original repository (images not included)
data/demo/                   demo crops from the original repository
models/                      checkpoints (downloaded by download_data.py)
report/                      LaTeX report, slides outline, figures
analysis/ClockPredictions.xlsx   our first spreadsheet error analysis (3-minute buffer)
docs/                        setup notes, findings, lab notebook, project plan, original README
```

## 7. Notes

- `src/cyclic_ransac.py` is from the original repository. The original authors adapted it from
  scikit-learn (Johannes Schönberger, BSD 3-clause licence) to fit a sawtooth wave to cyclic data.
- Clock Movies file names can be mangled when the zip is extracted on Windows (CP437 mojibake,
  `"` replaced by `_`). `eval_export.py` decodes them; the files on disk are not renamed. One frame
  (`What About Bob? 6.26 p.m.png`) cannot exist on Windows, so we evaluate 1,242 of the 1,243 frames.
- `predict.py` originally fed BGR images to a model trained on RGB. This is fixed and marked in the
  file.
- `run_ticktock.py` downloads the torchvision Faster R-CNN COCO weights on first use. That detector
  was trained on COCO train2017, so for COCO images use the paper's own boxes, which are also reported.

## 8. Acknowledgements

All of the learned model, the SynClock generator, the training pipeline, the annotation CSVs and the
evaluation images are the work of Charig Yang, Weidi Xie and Andrew Zisserman (Visual Geometry Group,
University of Oxford), released under the MIT licence. We thank them for making the code, weights and
data public. TickTockVQA is by Jaeha Choi, Jin Won Lee, Siwoo You and Jangho Lee. The ellipse fit
follows Fitzgibbon, Pilu and Fisher (1999). Estimating the pivot from the hands follows Zhuo et al. (2020).
The full reference list is in the report.

## 9. Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{yang2022its,
  title     = {It's About Time: Analog Clock Reading in the Wild},
  author    = {Yang, Charig and Xie, Weidi and Zisserman, Andrew},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2022}
}
```

and, for the TickTockVQA experiments:

```bibtex
@inproceedings{choi2026time,
  title     = {It's Time to Get It Right: Improving Analog Clock Reading and Clock-Hand Spatial
               Reasoning in Vision-Language Models},
  author    = {Choi, Jaeha and Lee, Jin Won and You, Siwoo and Lee, Jangho},
  booktitle = {CVPR Findings},
  year      = {2026}
}
```

## License

MIT, as in the original repository (see [LICENSE](LICENSE)). The evaluation images keep the licences
of their source datasets (COCO, OpenImages, film stills from The Clock wiki, TickTockVQA) and are not
redistributed here.
