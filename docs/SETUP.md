# Setup and commands

## Environments

| Env | Python | Use | Install |
|---|---|---|---|
| system Python or `.venv` | 3.14 | everything (default) | see README, Installation (torch first, then `requirements.txt`) |
| `.venv-torch19` | 3.9 | check results against the 2021 library versions | see the header of `requirements-legacy.txt` |

Both use the GPU if CUDA is available. The two environments agree on ~98% of predictions.

## Data layout (not in git)

```
data/coco/trainval_images/*.jpg                  1911  (coco_final.csv)
data/openimg/data/*.jpg                          1317  (openimg_final.csv)
data/ClockMovies/ClockMovies/images/*.png        1243  full frames (movies_final.csv; 1242 match)
data/ClockMovies/ClockMovies/cropped_images/     1224  authors' pre-crops (skipped by default)
data/demo/                                       17    original demo crops (skipped by default)
```

Clock Movies file names were mangled by Windows zip extraction (CP437 mojibake, `"` -> `_`).
`eval_export.py` decodes them; files on disk are left untouched.
`What About Bob? 6.26 p.m.png` cannot exist on Windows, so Clock Movies has 1242 usable images.

## Commands (run from `src/`)

```
python eval_export.py                      # all eval images -> ../results/full+++/{predictions.csv, warped/}
python eval_export.py --save_crops         # also save the pre-warp crops
python analyze.py                          # -> ../results/full+++/analysis/ (CSVs + gallery.html)
python analyze.py --max_examples 0         # gallery with every image
python compare_runs.py --a <csv> --b <csv> # per-image diff of two runs
python predict.py --dir <folder>           # original demo script (pre-cropped images)
../.venv-torch19/Scripts/python.exe eval_export.py --out_dir ../results_legacy   # legacy-library run

# project extensions (see docs/PLAN.md, results in docs/RESULTS.md)
python eval_export.py --save_outputs       # + model_outputs.npz (softmax, STN homography) for the steps below
python run_synclock.py --n 300 --debug 8   # E5: algorithmic reader on the SynClock-GT difficulty ladder
python run_geometric.py                    # E5: algorithmic reader on real benchmarks -> ../results/geometric
python run_consistency.py                  # E3: H2 consistency re-ranking (tuned on COCO) -> ../results/consistency
python run_h2_sensitivity.py               # E4: H2 gain vs simulated evidence quality
python run_ticktock.py                     # E1: TickTockVQA test, whole image vs CSV crop vs detector crop
python analyze.py --pred ../results/geometric/predictions.csv   # gallery shows the reader's debug figures
python run_factors.py --n 150              # one-lever-at-a-time diagnosis on SynClock (first vs final reader)
python analyze_geometric.py                # tolerance curve, failure stages, strata, angle_gallery.html
```

TickTockVQA test split: `huggingface.co/datasets/Jaeha-Choi/TickTockVQA`, the four `test-*.parquet`
files in `data/ticktockvqa/` (~3 GB, not gated). `run_ticktock.py` downloads the torchvision Faster
R-CNN COCO weights on first use.

Package `src/clockread/`: `timeutil` (angles, swap, decoding), `metrics`, `polar` (thick-ray scan),
`hands` (candidates), `decode` (Algorithm 1 + priors), `reader`, `rectify` (STN at native resolution,
hub/rim), `data/synclock_gt` (SynClock with ground-truth angles and difficulty levels).

## Baseline (released full+++ checkpoint, top-1 within +-1 minute)

| | COCO | OpenImages | Clock Movies |
|---|---|---|---|
| Paper, Table 3 | 80.4 | 77.3 | 79.0 |
| This reproduction (torch 2.14) | 77.1 | 73.7 | 74.8 |
| This reproduction (torch 1.9) | 76.9 | 74.1 | 74.4 |
