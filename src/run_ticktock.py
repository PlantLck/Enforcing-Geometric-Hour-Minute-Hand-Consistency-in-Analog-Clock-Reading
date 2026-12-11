"""E1: why does It's About Time score 18.54% on TickTockVQA (Choi et al. 2026)?

Run from inside src/ (TickTockVQA test parquet files in ../data/ticktockvqa):
    python run_ticktock.py                     # all modes
    python run_ticktock.py --modes whole det

The released model (full+++) is evaluated on the TickTockVQA test split in three input modes:
  whole  the whole image resized to 224 (no detection; TickTockVQA has no boxes)
  csv    the base paper's own detector boxes (CBNetV2, from the repo CSVs) + 20% context,
         available only for images that also appear in coco/openimg/movies_final.csv
  det    torchvision Faster R-CNN (COCO-pretrained) "clock" box + 20% context; whole image if no clock

Also compares TickTockVQA labels with the base-paper labels on the shared images.

Writes to --out_dir (default ../results/ticktock):
  predictions_<mode>.csv   eval_export schema + TickTockVQA attributes
  metrics.csv              per mode x source: base-paper and TickTockVQA metrics (B and swap-equivalence)
  metrics_by_attribute.csv per mode x attribute value (transformation, clock_type, environment)
  label_agreement.csv      per source: how often the two datasets' labels agree
"""
import ast
import glob
import os
import time
from argparse import ArgumentParser

import cv2
import einops
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torchvision.models as models

from data import crop_with_context
from utils import warp
from eval_export import load_annotations, lookup_key
from clockread.metrics import metrics_table
from clockread.timeutil import fmt, circ, swap_err

COCO_CLOCK = 85   # index of "clock" in torchvision's COCO category list
META = ['source', 'transformation', 'clock_type', 'environment', 'design', 'ampm']


def load_models(device, verbose):
  model_stn = models.resnet50()
  model_stn.fc = nn.Linear(2048, 8)
  model = models.resnet50()
  model.fc = nn.Linear(2048, 720)
  model.load_state_dict(torch.load('../models/{}.pth'.format(verbose), map_location=device))
  model_stn.load_state_dict(torch.load('../models/{}_st.pth'.format(verbose), map_location=device))
  return model_stn.to(device).eval(), model.to(device).eval()


def load_detector(device):
  from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
  w = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
  assert w.meta['categories'][COCO_CLOCK] == 'clock'
  return fasterrcnn_resnet50_fpn_v2(weights=w).to(device).eval()


@torch.no_grad()
def detect_clock(det, img_rgb, device, min_score=0.3):
  x = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.).to(device)
  out = det([x])[0]
  keep = (out['labels'] == COCO_CLOCK) & (out['scores'] >= min_score)
  if keep.sum() == 0:
    return None, 0.
  i = torch.argmax(out['scores'] * keep)
  x1, y1, x2, y2 = out['boxes'][i].tolist()
  return [x1, y1, x2 - x1, y2 - y1], float(out['scores'][i])


@torch.no_grad()
def classify(model_stn, model, img_rgb, device):
  x = cv2.resize(img_rgb, (224, 224))
  x = torch.from_numpy(einops.rearrange(x, 'h w c -> c h w') / 255.).float().unsqueeze(0).to(device)
  pred_st = torch.cat([model_stn(x), torch.ones(1, 1).to(device)], 1).reshape(-1, 3, 3)
  pred = model(warp(x, pred_st))
  return torch.argsort(pred, dim=1, descending=True)[0, :3].cpu().tolist()


def iter_rows(data_dir, limit=0):
  n = 0
  for f in sorted(glob.glob(os.path.join(data_dir, 'test-*.parquet'))):
    pf = pq.ParquetFile(f)
    for g in range(pf.num_row_groups):
      tab = pf.read_row_group(g).to_pandas()
      for _, r in tab.iterrows():
        yield r
        n += 1
        if limit and n >= limit:
          return


def main(args):
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  os.makedirs(args.out_dir, exist_ok=True)
  model_stn, model = load_models(device, args.verbose)
  det = load_detector(device) if 'det' in args.modes else None
  lookup = load_annotations(args.anno_dir)
  rows = {m: [] for m in args.modes}
  agree = []
  t0 = time.time()
  for n, r in enumerate(iter_rows(args.data_dir, args.limit)):
    if n % 250 == 0:
      print('{}  {:.0f}s'.format(n, time.time() - t0), flush=True)
    img = cv2.imdecode(np.frombuffer(r['image']['bytes'], np.uint8), cv2.IMREAD_COLOR)
    if img is None:
      continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    t = (int(r['hour']) % 12) * 60 + int(r['minute']) % 60
    hit = lookup.get(lookup_key(r['image_name']))
    meta = {k: (', '.join(r[k]) if k == 'design' and r[k] is not None else r[k]) for k in META}
    if hit is not None:
      a = hit[1]
      tb = (int(a['hour']) % 12) * 60 + int(a['minute']) % 60
      agree.append({'source': r['source'], 'image_name': r['image_name'], 'ttvqa_time': fmt(t), 'base_time': fmt(tb),
                    'diff_min': int(circ(t - tb)), 'swap_related': int(swap_err(t, tb) <= 2 and circ(t - tb) > 2)})
    for mode in args.modes:
      note, crop, box_src = '', None, ''
      if mode == 'whole':
        crop = img
      elif mode == 'csv':
        if hit is None:
          continue
        crop = crop_with_context(img, ast.literal_eval(hit[1]['bbox_det']))
      elif mode == 'det':
        box, score = detect_clock(det, img, device)
        if box is None:
          crop, note = img, 'no clock detected; whole image used'
        else:
          crop = crop_with_context(img, box)
      if crop is None or crop.shape[0] < 2 or crop.shape[1] < 2:
        crop, note = img, 'empty crop; whole image used'
      top3 = classify(model_stn, model, crop, device)
      e = int(circ(top3[0] - t))
      row = {'dataset': r['source'], 'image_name': r['image_name'], 'image_path': r['image_path'],
             'predicted_time': fmt(top3[0]), 'actual_time': fmt(t), 'error_minutes': e, 'correct': int(e <= 1),
             'top3_predictions': '; '.join(fmt(x) for x in top3), 'detector_iou50': '', 'warped_file': '',
             'note': note, 'pred_min': top3[0], 'actual_min': t, 'in_base_csv': int(hit is not None),
             'crop_px': int(min(crop.shape[:2])), 'image_px': int(min(img.shape[:2]))}
      row.update(meta)
      rows[mode].append(row)

  tabs, attr_tabs = [], []
  for mode, rr in rows.items():
    df = pd.DataFrame(rr)
    df.to_csv(os.path.join(args.out_dir, 'predictions_{}.csv'.format(mode)), index=False)
    for subset, d in [('all', df), ('shared_with_base', df[df['in_base_csv'] == 1])]:
      tb = metrics_table(d.rename(columns={'dataset': 'source_'}), group_cols=('source_',))
      tb.insert(0, 'subset', subset)
      tb.insert(0, 'mode', mode)
      tabs.append(tb.rename(columns={'source_': 'source'}))
    for col in ['transformation', 'clock_type', 'environment']:
      tb = metrics_table(df, group_cols=(col,))
      tb.insert(0, 'attribute', col)
      tb.insert(0, 'mode', mode)
      attr_tabs.append(tb.rename(columns={col: 'value'}))
  tab = pd.concat(tabs, ignore_index=True)
  tab.to_csv(os.path.join(args.out_dir, 'metrics.csv'), index=False)
  pd.concat(attr_tabs, ignore_index=True).to_csv(os.path.join(args.out_dir, 'metrics_by_attribute.csv'), index=False)

  ag = pd.DataFrame(agree)
  if len(ag):
    ag.to_csv(os.path.join(args.out_dir, 'label_pairs.csv'), index=False)
    s = ag.groupby('source').agg(n=('diff_min', 'size'), identical=('diff_min', lambda x: np.mean(x == 0)),
                                 within_1=('diff_min', lambda x: np.mean(x <= 1)),
                                 within_2=('diff_min', lambda x: np.mean(x <= 2)),
                                 swap_related=('swap_related', 'mean'),
                                 differ_gt_5=('diff_min', lambda x: np.mean(x > 5))).reset_index()
    s.to_csv(os.path.join(args.out_dir, 'label_agreement.csv'), index=False)
    print('\nLabel agreement TickTockVQA vs base CSVs:')
    print(s.to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))
  print('\n', tab[tab['source'] == 'ALL'][['mode', 'subset', 'n', 'acc_tol1', 'tt_full', 'tt_full_swapeq', 'hour_acc',
                                           'minute_acc_tol2', 'mae_min']].to_string(index=False, float_format=lambda x: '{:.4f}'.format(x)))
  print('time {:.0f}s'.format(time.time() - t0))


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--data_dir', type=str, default='../data/ticktockvqa')
  parser.add_argument('--anno_dir', type=str, default='../data')
  parser.add_argument('--out_dir', type=str, default='../results/ticktock')
  parser.add_argument('--verbose', type=str, default='full+++')
  parser.add_argument('--modes', nargs='+', default=['whole', 'csv', 'det'], choices=['whole', 'csv', 'det'])
  parser.add_argument('--limit', type=int, default=0)
  main(parser.parse_args())
