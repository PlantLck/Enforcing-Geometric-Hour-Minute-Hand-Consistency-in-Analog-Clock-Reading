# Getting the weights and data

The original repository says that the data "will be uploaded later" and gives one Google Drive link.
This file lists every file the code needs, where to get it, and where to put it. After each step,
`python check_setup.py` (from `src/`) shows what is found.

| What | Size | Needed for | How |
|---|---|---|---|
| Model weights `full+++.pth`, `full+++_st.pth` | 190 MB | everything | `python download_data.py --weights` |
| Annotation CSVs `data/{coco,openimg,movies}_final.csv` | <1 MB | evaluation | included |
| COCO evaluation images (1,911) | 0.25 GB | evaluation | authors' Google Drive, by hand |
| OpenImages evaluation images (1,317) | ~0.4 GB | evaluation | authors' Google Drive, by hand |
| Clock Movies frames (1,243, plus the authors' pre-crops) | 2.6 GB | evaluation | authors' Google Drive, by hand |
| TickTockVQA test split (5,247 images, 4 parquet files) | 2.8 GB | `run_ticktock.py` only | `python download_data.py --ticktock` |
| Timelapse labels / videos | | training only | authors' Google Drive |

Nothing else is needed. SynClock is generated on the fly, and the Faster R-CNN detector used for
TickTockVQA is downloaded by torchvision on first use (~170 MB, into the torch cache).

## 1. Model weights

```bash
cd src
python download_data.py --weights
```

This downloads the two checkpoints from the original GitHub repository
(`raw.githubusercontent.com/charigyang/itsabouttime/main/models/`) and checks their sizes
(100,250,049 and 94,414,401 bytes). If you cloned the original repository with Git LFS, or copied
`models/` from it, the files are found and skipped.

## 2. COCO, OpenImages and Clock Movies evaluation images

1. Open the authors' folder:
   <https://drive.google.com/drive/folders/14FFDev1Omia_6E48Csw22kfbVAlW10hd?usp=sharing>
2. Download the evaluation archives `coco.zip`, `openimg.zip` and `ClockMovies.zip`.
3. Unzip them into `data/`. The exact folder names do not matter: `eval_export.py` searches `data/`
   recursively and matches each file name to the annotation CSVs. The layout we used:

```
data/
  coco_final.csv  openimg_final.csv  movies_final.csv     (included)
  coco/trainval_images/000000000064.jpg ...                1,911 images
  openimg/data/0a0de9af936cc28f.jpg ...                    1,317 images
  ClockMovies/ClockMovies/images/3 Women 10.42 p.m.png ... 1,243 full frames
  ClockMovies/ClockMovies/cropped_images/                  authors' pre-crops (skipped)
  demo/                                                    demo crops (skipped)
```

4. Run `python check_setup.py`. Expected output:

```
OK      COCO        1911 / 1911 images matched
OK      OpenImages  1317 / 1317 images matched
OK      ClockMovies 1242 / 1243 images matched (one Clock Movies name is invalid on Windows)
```

Things to watch for:
- Folders named `demo`, `cropped_images`, `ticktockvqa` and `__MACOSX`, and files starting with `._`,
  are skipped. The pre-cropped Clock Movies images duplicate the full frames, so they would otherwise be
  evaluated twice.
- On Windows, extracting the Clock Movies zip produces mojibake names such as `8┬╜` for `8½`, and replaces
  `"` with `_`. The scripts undo this when matching. Do not rename the files.
- `What About Bob? 6.26 p.m.png` cannot be created on Windows because of the `?`. Clock Movies is then
  1,242 images. On Linux and macOS all 1,243 are found.
- The images keep the licences of COCO, OpenImages and The Clock wiki
  (<https://theclock.fandom.com/wiki/Special:NewFiles>, for the film stills). Do not commit them.

If you already have the full COCO 2017 or OpenImages datasets, you can point `eval_export.py --dir` at
them instead. The CSVs hold the image ids and file names.

## 3. TickTockVQA (optional)

```bash
cd src
python download_data.py --ticktock
```

This downloads the four test parquet files of
[Jaeha-Choi/TickTockVQA](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA) from Hugging Face
into `data/ticktockvqa/`. The dataset is not gated, so no login is needed. The images are stored
inside the parquet files, so nothing has to be extracted. The train split is not used.

Alternative with the Hugging Face CLI:

```bash
huggingface-cli download Jaeha-Choi/TickTockVQA --repo-type dataset --include "test-*.parquet" --local-dir ../data/ticktockvqa
```

## 4. Disk space and outputs

Data plus weights take about 6.5 GB. The outputs in `results/` take a few GB more, mostly warped
images and debug figures: `eval_export.py` writes one 224×224 PNG per image, and `run_geometric.py`
writes debug figures. `results/` and the data folders are in `.gitignore`.
