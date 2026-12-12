"""Rotation search ("where is 12?") with no extra training. Run from inside src/, after eval_export.py
and run_geometric.py:  python run_rotation.py [--part classifier|numerals] [--limit N]

classifier: rotate the crop by several angles, run the released STN + classifier on each, and either keep
  the most confident angle or average the probabilities.
numerals: for the algorithmic reader, render an Arabic and a Roman numeral ring, correlate its edges with
  the dial's outer band (in polar coordinates) at every rotation, take the best as the 12 o'clock
  direction and re-decode the measured hand angles. Also prints the oracle bound (best rotation within
  +-15 deg per image), i.e. the most any rotation fix could gain.
"""
import ast
import os
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

SIZE, NT, NR = 448, 720, 40
ANGLES = [0, -10, 10, -20, 20, -30, 30, 90, -90, 180]


def to_min(s):
  try:
    h, m = str(s).split(':')[:2]
    return (int(h) % 12) * 60 + int(m)
  except ValueError:
    return None


def hit(p, t, tol=1):
  d = abs(p - t) % 720
  return min(d, 720 - d) <= tol


def table(df, cols):
  t = df.groupby('dataset')[cols].mean()
  t.loc['All'] = df[cols].mean()
  print((100 * t).round(2).to_string())


def classifier(limit):
  import torch
  import torch.nn as nn
  import torchvision.models as models
  from data import crop_with_context
  from eval_export import load_annotations, lookup_key, imread_unicode
  from utils import warp
  dev = 'cuda' if torch.cuda.is_available() else 'cpu'
  stn, net = models.resnet50(), models.resnet50()
  stn.fc, net.fc = nn.Linear(2048, 8), nn.Linear(2048, 720)
  net.load_state_dict(torch.load('../models/full+++.pth', map_location=dev))
  stn.load_state_dict(torch.load('../models/full+++_st.pth', map_location=dev))
  stn.to(dev).eval(), net.to(dev).eval()
  df, lookup = base_table(limit), load_annotations('../data')
  rows = []
  for n, r in enumerate(df.to_dict('records')):
    img = cv2.cvtColor(imread_unicode(r['image_path']), cv2.COLOR_BGR2RGB)
    crop = crop_with_context(img, ast.literal_eval(lookup[lookup_key(r['image_name'])][1]['bbox_det']))
    if min(crop.shape[:2]) >= 2:
      img = crop
    h, w = img.shape[:2]
    xs = [cv2.resize(cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2., h / 2.), a, 1.), (w, h),
                                    borderMode=cv2.BORDER_REPLICATE) if a else img, (224, 224)) for a in ANGLES]
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float().to(dev) / 255.
    with torch.no_grad():
      # utils.warp handles one image at a time
      warped = [warp(x[i:i + 1], torch.cat([stn(x[i:i + 1]), torch.ones(1, 1).to(dev)], 1).reshape(-1, 3, 3))
                for i in range(len(ANGLES))]
      p = torch.softmax(net(torch.cat(warped)), 1).cpu().numpy()
    t = to_min(r['actual_time'])
    small = p[:7]
    conf = small.max(1)
    rows.append({'dataset': r['dataset'], 'baseline': hit(p[0].argmax(), t),
                 'max_conf_30': hit(small[conf.argmax()].argmax(), t),
                 'mean_30': hit(small.mean(0).argmax(), t),
                 'mean_10': hit(p[:3].mean(0).argmax(), t),
                 'max_conf_all': hit(p[p.max(1).argmax()].argmax(), t),
                 'oracle': any(hit(q.argmax(), t) for q in p)})
    if n % 500 == 0:
      print(n, flush=True)
  out = pd.DataFrame(rows)
  table(out, [c for c in out.columns if c != 'dataset'])
  out.to_csv('../results/rotation/classifier.csv', index=False)


def base_table(limit):
  df = pd.read_csv('../results/geometric/predictions.csv', keep_default_na=False, dtype=str)
  df = df[df['actual_time'].map(to_min).notna()].reset_index(drop=True)
  return df.sample(min(limit, len(df)), random_state=0) if limit else df


def polar_edges(gray):
  """Gradient magnitude of a SIZE x SIZE dial, unwrapped: rows = radius 0.55..1.0, cols = clock angle."""
  g = gray.astype(np.float32)
  e = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
  th = np.arange(NT) * 2 * np.pi / NT
  r = np.linspace(0.55, 1.0, NR)[:, None]
  return r, th, e


def unwrap(gray, hub, R):
  r, th, e = polar_edges(gray)
  P = cv2.remap(e, (hub[0] + R * r * np.sin(th)).astype(np.float32),
                (hub[1] - R * r * np.cos(th)).astype(np.float32), cv2.INTER_LINEAR)
  P = P - P.mean(1, keepdims=True)
  return P / (np.linalg.norm(P) + 1e-6)


def templates():
  """Numeral rings at three radii, Arabic and Roman, as unwrapped edge maps."""
  roman = ['XII', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI']
  arabic = ['12'] + [str(i) for i in range(1, 12)]
  c, R = SIZE / 2., SIZE * 0.47
  out = []
  for labels, rotated in ((arabic, False), (roman, True)):
    for rad in (0.66, 0.74, 0.82):
      img = np.full((SIZE, SIZE), 255, np.uint8)
      for i, s in enumerate(labels):
        (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)
        tile = np.full((64, 96), 255, np.uint8)
        cv2.putText(tile, s, (48 - tw // 2, 32 + th // 2), cv2.FONT_HERSHEY_DUPLEX, 1.1, 0, 2, cv2.LINE_AA)
        a = np.deg2rad(30 * i)
        M = cv2.getRotationMatrix2D((48, 32), -30 * i if rotated else 0, 1.)
        tile = cv2.warpAffine(tile, M, (96, 64), borderValue=255)
        x, y = int(c + R * rad * np.sin(a)) - 48, int(c - R * rad * np.cos(a)) - 32
        img[y:y + 64, x:x + 96] = np.minimum(img[y:y + 64, x:x + 96], tile)
      out.append(np.conj(np.fft.rfft(unwrap(img, (c, c), R), axis=1)))
  return out


TEMPLATES = None


def match_one(r):
  """Best 12 o'clock direction (deg, clockwise from up) and its peak-to-noise score, for +-15 and +-180."""
  global TEMPLATES
  import run_geometric as rg
  from data import crop_with_context
  from eval_export import imread_unicode
  TEMPLATES = TEMPLATES or templates()
  img = cv2.cvtColor(imread_unicode(r['image_path']), cv2.COLOR_BGR2RGB)
  crop = crop_with_context(img, r['bbox']) if r['bbox'] else img
  if min(crop.shape[:2]) < 2:
    crop = img
  hyps = rg.rectification_hypotheses(img, crop, r['bbox'], r['Minv'],
                                     {'rectify': 'ellipse', 'fallback': 'box', 'select': 'consensus', 'n_ellipses': 1})
  h = next((x for x in hyps if x[0] == r['dial_model']), hyps[-1])
  _, dial, hub, R, _ = h
  F = np.fft.rfft(unwrap(cv2.cvtColor(dial, cv2.COLOR_RGB2GRAY), hub, R), axis=1)
  score = np.max([np.fft.irfft((T * F).sum(0), n=NT) for T in TEMPLATES], axis=0)
  z = (score - np.median(score)) / (score.std() + 1e-9)
  deg = (np.arange(NT) * 360. / NT + 180) % 360 - 180
  out = []
  for lim in (15, 180):
    i = int(np.argmax(np.where(np.abs(deg) <= lim, z, -np.inf)))
    out += [deg[i], z[i]]
  return out


def decode(th, tm):
  m = int(round((tm % 360) / 6.)) % 60
  return (int(round((th % 360) / 30. - m / 60.)) % 12) * 60 + m


def numerals(limit):
  from eval_export import load_annotations, lookup_key
  df, lookup = base_table(limit), load_annotations('../data')
  df = df[df['pred_theta_h'] != ''].reset_index(drop=True)
  b = np.load('../results/full+++/model_outputs.npz')
  base = pd.read_csv('../results/full+++/predictions.csv', keep_default_na=False, dtype=str)
  by_file = dict(zip(b['warped_file'], b['Minv']))
  minv = {p: by_file.get(w) for p, w in zip(base['image_path'], base['warped_file'])}
  tasks = [{'image_path': r['image_path'], 'dial_model': r['dial_model'], 'Minv': minv.get(r['image_path']),
            'bbox': ast.literal_eval(lookup[lookup_key(r['image_name'])][1]['bbox_det'])}
           for r in df.to_dict('records')]
  with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as ex:
    found = list(ex.map(match_one, tasks, chunksize=8))
  rows = []
  for r, (p15, z15, p180, z180) in zip(df.to_dict('records'), found):
    t, rot = to_min(r['actual_time']), float(r['rotation'] or 0)
    th, tm = float(r['pred_theta_h']) + rot, float(r['pred_theta_m']) + rot   # back to image angles
    cur = hit(to_min(r['predicted_time']), t)
    row = {'dataset': r['dataset'], 'reader': cur, 'symmetry_off': hit(decode(th, tm), t),
           'oracle_15': cur or any(hit(decode(th - a, tm - a), t) for a in np.arange(-15, 15.5, 1.))}
    for name, phi, z in (('num15', p15, z15), ('num180', p180, z180)):
      for thr in (0, 3, 4):   # apply only when the match peak is at least thr sigma
        row['{}_z{}'.format(name, thr)] = hit(decode(th - phi, tm - phi), t) if z >= thr and thr >= 0 else cur
    rows.append(row)
  out = pd.DataFrame(rows)
  table(out, [c for c in out.columns if c != 'dataset'])
  out.to_csv('../results/rotation/numerals.csv', index=False)


if __name__ == '__main__':
  p = ArgumentParser()
  p.add_argument('--part', choices=['classifier', 'numerals', 'both'], default='both')
  p.add_argument('--limit', type=int, default=0)
  a = p.parse_args()
  os.makedirs('../results/rotation', exist_ok=True)
  if a.part in ('numerals', 'both'):
    numerals(a.limit)
  if a.part in ('classifier', 'both'):
    classifier(a.limit)
