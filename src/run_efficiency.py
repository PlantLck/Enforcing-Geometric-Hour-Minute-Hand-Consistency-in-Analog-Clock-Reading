"""Clean-subset accuracy and compute cost: algorithmic reader vs learned classifier.

Run from inside src/ after eval_export.py --save_outputs and run_geometric.py:
    python run_efficiency.py

1. Clean subset of the real benchmarks, defined automatically (no manual picking):
     frontal dial (rim ellipse found, minor/major >= 0.9), crop >= 100 px, and, where the image is also
     in TickTockVQA, transformation = Normal and not a wristwatch.
   Accuracy of both readers on the clean subset and on its complement.
2. SynClock-GT ladder for the classifier (the geometric reader's ladder is in run_synclock.py).
3. Per-image latency (batch size 1) on 200 real crops:
     geometric reader on 1 CPU core (single process), classifier (STN + ResNet-50) on CPU and GPU;
   and model size.

Writes ../results/efficiency/{clean_subset.csv, synclock_classifier.csv, latency.csv}
"""
import ast
import os
import time
from argparse import ArgumentParser

import cv2
import einops
import numpy as np
import pandas as pd
import torch

from clockread.timeutil import circ


def clean_subset(args):
  g = pd.read_csv(os.path.join(args.geo_run, 'predictions.csv'), keep_default_na=False)
  b = pd.read_csv(os.path.join(args.base_run, 'predictions.csv'), keep_default_na=False)
  m = g.merge(b[['image_path', 'correct']], on='image_path', suffixes=('', '_cls'))
  num = lambda c: pd.to_numeric(m[c], errors='coerce')
  clean = (num('ellipse_ratio') >= 0.9) & (m['dial_model'] == 'ellipse') & (num('crop_px') >= 100)
  try:
    import glob
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(args.ttvqa_dir, 'test-*.parquet')))
    t = pd.concat([pq.read_table(f, columns=['image_name', 'clock_type', 'transformation']).to_pandas() for f in files])
    t = t.drop_duplicates('image_name')
    m = m.merge(t, on='image_name', how='left')
    bad = (m['transformation'].fillna('Normal') != 'Normal') | (m['clock_type'].fillna('') == 'Wristwatches')
    clean = clean.values & ~bad.values
  except Exception as e:  # TickTockVQA not available: geometric criteria only
    print('TickTockVQA attributes not used:', e)
    clean = clean.values
  cl_path = os.path.join(args.geo_run + '_classical', 'predictions.csv')
  if os.path.exists(cl_path):
    cl = pd.read_csv(cl_path, keep_default_na=False)[['image_path', 'correct']].rename(columns={'correct': 'correct_classical'})
    m = m.merge(cl, on='image_path', how='left')
  rows = []
  for name, mask in [('clean', clean), ('rest', ~clean), ('all', np.ones(len(m), bool))]:
    d = m[mask]
    for ds, dd in list(d.groupby('dataset')) + [('ALL', d)]:
      r = {'subset': name, 'dataset': ds, 'n': len(dd),
           'geometric_acc': pd.to_numeric(dd['correct']).mean(),
           'classifier_acc': pd.to_numeric(dd['correct_cls']).mean()}
      if 'correct_classical' in dd:
        r['geometric_classical_only_acc'] = pd.to_numeric(dd['correct_classical']).mean()
      rows.append(r)
  out = pd.DataFrame(rows)
  out.to_csv(os.path.join(args.out_dir, 'clean_subset.csv'), index=False)
  m.loc[clean, ['dataset', 'image_name', 'image_path']].to_csv(os.path.join(args.out_dir, 'clean_subset_images.csv'), index=False)
  print(out.to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))
  return m[clean]


def load_classifier(device):
  from run_ticktock import load_models
  return load_models(device, 'full+++')


@torch.no_grad()
def classify(model_stn, model, img_rgb, device):
  from utils import warp
  x = cv2.resize(img_rgb, (224, 224))
  x = torch.from_numpy(einops.rearrange(x, 'h w c -> c h w') / 255.).float().unsqueeze(0).to(device)
  st = torch.cat([model_stn(x), torch.ones(1, 1).to(device)], 1).reshape(-1, 3, 3)
  return int(torch.argmax(model(warp(x, st)), 1)[0])


def synclock_classifier(args):
  from clockread.data.synclock_gt import gen_clock_gt, LEVELS
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  stn, cls = load_classifier(device)
  rows = []
  for level in range(5):
    ok = []
    for k in range(args.n_syn):
      s = gen_clock_gt(level, seed=100000 * level + k)
      ok.append(circ(classify(stn, cls, s['img'], device) - s['t_label']) <= 1)
    rows.append({'level': level, 'level_name': LEVELS[level], 'n': args.n_syn, 'classifier_acc': np.mean(ok)})
  syn_geo = os.path.join(os.path.dirname(args.geo_run), 'synclock_oracle', 'summary.csv')
  df = pd.DataFrame(rows)
  if os.path.exists(syn_geo):
    gs = pd.read_csv(syn_geo)[['level', 'acc_tol1']].rename(columns={'acc_tol1': 'geometric_acc_oracle_rectification'})
    df = df.merge(gs, on='level', how='left')
  df.to_csv(os.path.join(args.out_dir, 'synclock_classifier.csv'), index=False)
  print(df.to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))


def latency(args, clean_rows):
  from data import crop_with_context
  from eval_export import imread_unicode, load_annotations, lookup_key
  import run_geometric as rg
  cv2.setNumThreads(1)
  torch.set_num_threads(1)
  lookup = load_annotations('../data')
  rows = clean_rows.sample(n=min(args.n_lat, len(clean_rows)), random_state=0)
  crops, bboxes, imgs = [], [], []
  for _, r in rows.iterrows():
    img = cv2.cvtColor(imread_unicode(r['image_path']), cv2.COLOR_BGR2RGB)
    bb = ast.literal_eval(lookup[lookup_key(r['image_name'])][1]['bbox_det'])
    imgs.append(img)
    bboxes.append(bb)
    crops.append(crop_with_context(img, bb))
  # classical-only reader (no STN hypothesis): ellipse / box / raw crop, best reading quality wins
  geo_args = {'rectify': 'ellipse', 'fallback': 'box', 'select': 'quality', 'refine_hub': True, 'hub_search': 0.12,
              'evidence': 'wedge', 'wedge_deg': 15.0, 'pivot_iters': 3, 'orient': True, 'angle_mode': 'centroid',
              'no_stn': True}
  from clockread import rectify
  from clockread.reader import read_dial

  def geo(img, crop, bb):
    # final classical-only reader: ellipse / box / raw x pie slices {10, 15, 20} deg, consensus selection
    ts = []
    for name, dial, hub0, R, ell in rg.rectification_hypotheses(img, crop, bb, None, geo_args):
      hub = rectify.refine_hub(dial, hub0, R)
      for wd in (10.0, 15.0, 20.0):
        r = read_dial(dial, hub, R, evidence='wedge', wedge_deg=wd, pivot_iters=3, orient=True)
        if r['result'] is not None:
          ts.append(r['result']['t'])
    if not ts:
      return None
    ts = np.array(ts, float)
    d = np.abs(ts[:, None] - ts[None, :]) % 720
    return ts[np.argmax((np.minimum(d, 720 - d) <= 2).sum(1))]

  res = []
  t0 = time.perf_counter()
  for img, c, bb in ([] if args.skip_geo_latency else zip(imgs, crops, bboxes)):
    geo(img, c, bb)
  res.append({'method': 'geometric reader, classical-only, consensus of 3 dial models x 3 widths (ours)', 'device': 'CPU, 1 thread',
              'ms_per_image': 1000 * (time.perf_counter() - t0) / len(crops), 'parameters': 0})
  # utils.warp picks its device globally, so CPU timing runs in a process with CUDA hidden
  devices = ['cuda'] if torch.cuda.is_available() else ['cpu']
  if args.skip_geo_latency:
    res = []
  for device in devices:
    stn, cls = load_classifier(device)
    n_params = sum(p.numel() for p in stn.parameters()) + sum(p.numel() for p in cls.parameters())
    for c in crops[:5]:
      classify(stn, cls, c, device)   # warm-up
    if device == 'cuda':
      torch.cuda.synchronize()
    t0 = time.perf_counter()
    for c in crops:
      classify(stn, cls, c, device)
    if device == 'cuda':
      torch.cuda.synchronize()
    res.append({'method': 'It\'s About Time (STN + ResNet-50)', 'device': 'CPU, 1 thread' if device == 'cpu' else 'GPU (RTX 3050)',
                'ms_per_image': 1000 * (time.perf_counter() - t0) / len(crops), 'parameters': n_params})
  df = pd.DataFrame(res)
  path = os.path.join(args.out_dir, 'latency.csv')
  if os.path.exists(path) and args.append_latency:
    df = pd.concat([pd.read_csv(path), df], ignore_index=True)
  df.to_csv(path, index=False)
  print(df.to_string(index=False, float_format=lambda x: '{:.1f}'.format(x)))


def main(args):
  os.makedirs(args.out_dir, exist_ok=True)
  clean_rows = clean_subset(args)
  if not args.latency_only:
    synclock_classifier(args)
  latency(args, clean_rows)


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--geo_run', type=str, default='../results/geometric')
  parser.add_argument('--base_run', type=str, default='../results/full+++')
  parser.add_argument('--ttvqa_dir', type=str, default='../data/ticktockvqa')
  parser.add_argument('--out_dir', type=str, default='../results/efficiency')
  parser.add_argument('--n_syn', type=int, default=300)
  parser.add_argument('--n_lat', type=int, default=200)
  parser.add_argument('--latency_only', action='store_true')
  parser.add_argument('--skip_geo_latency', action='store_true')
  parser.add_argument('--append_latency', action='store_true')
  main(parser.parse_args())
