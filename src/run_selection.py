"""Which rectification / pie-slice hypothesis should the fit check keep? (offline study)

Run from inside src/ after
    python run_geometric.py --wedge_list 10 15 20 --n_ellipses 2 --out_dir ../results/geo_hyplog
then
    python run_selection.py

Every image has up to 15 readings (dial model x pie-slice width), each with its score components.
Selection rules compared (all hyper-parameters / weights fitted on COCO only; OpenImages and Clock Movies
are held out):
  oracle            any hypothesis correct (ceiling of the fit check)
  first             ellipse > box > STN > raw at 15 deg (no fit check)
  max-quality       highest reading quality (current method), over a given hypothesis set
  consensus         time agreed on (within +-2 min) by the most hypotheses, ties by quality
  learned           logistic regression on reading features incl. consensus support; highest probability
Writes ../results/selection/selection.csv
"""
import os
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from clockread.timeutil import circ, to_min

COLS = ['name', 'wd', 't', 'pnr_h', 'pnr_m', 'res', 'rot_conf', 'quality', 'amb', 'long_h', 'long_m']
MODELS = ['ellipse', 'ellipse2', 'box', 'stn', 'raw']


def parse(df):
  rows = []
  for i, r in df.iterrows():
    for h in str(r['hyp_log']).split(';'):
      if not h:
        continue
      v = h.split('|')
      d = dict(zip(COLS, v))
      for k in COLS[1:]:
        d[k] = float(d[k])
      d['img'] = i
      rows.append(d)
  h = pd.DataFrame(rows)
  h['true'] = df.loc[h['img'], 'actual_min'].values
  h['dataset'] = df.loc[h['img'], 'dataset'].values
  h['ok'] = circ(h['t'] - h['true']) <= 1
  # consensus support: how many other hypotheses of the same image agree within 2 minutes
  sup = np.zeros(len(h))
  for img, g in h.groupby('img'):
    t = g['t'].values
    agree = (circ(t[:, None] - t[None, :]) <= 2).sum(1) - 1
    sup[g.index] = agree
  h['support'] = sup
  h['support_frac'] = h['support'] / h.groupby('img')['t'].transform('size').clip(lower=2).sub(1)
  return h


def features(h):
  X = pd.DataFrame({'min_pnr': np.minimum(h.pnr_h, h.pnr_m), 'max_pnr': np.maximum(h.pnr_h, h.pnr_m),
                    'res2': (h.res / 2.5) ** 2, 'rot_conf': np.log1p(h.rot_conf.clip(lower=0)), 'amb': h.amb,
                    'long_diff': h.long_m - h.long_h, 'support': h.support, 'support_frac': h.support_frac,
                    'quality': h.quality})
  for m in MODELS:
    X['m_' + m] = (h['name'] == m).astype(float)
  for w in (10., 15., 20.):
    X['w_{:g}'.format(w)] = (h['wd'] == w).astype(float)
  return X


def pick(h, score):
  h = h.assign(score=score)
  return h.loc[h.groupby('img')['score'].idxmax()]


def acc_by_ds(sel, df):
  out = {}
  ok = pd.Series(False, index=df.index)
  ok[sel['img'].values] = sel['ok'].values
  for ds in ['COCO', 'OpenImages', 'ClockMovies']:
    out[ds] = ok[df['dataset'] == ds].mean()
  out['held-out'] = ok[df['dataset'] != 'COCO'].mean()
  out['ALL'] = ok.mean()
  return out


def main(args):
  df = pd.read_csv(os.path.join(args.run, 'predictions.csv'), keep_default_na=False)
  df['actual_min'] = df['actual_time'].map(to_min).astype(float)
  h = parse(df)
  rows = []

  def add(rule, sel):
    r = {'rule': rule}
    r.update(acc_by_ds(sel, df))
    rows.append(r)

  sets = {'4 models x 15 deg (current final)': (h['name'] != 'ellipse2') & (h['wd'] == 15),
          '4 models x {10,15,20}': h['name'] != 'ellipse2',
          '5 models x {10,15,20}': h['name'].notna()}
  for sname, mask in sets.items():
    hs = h[mask]
    ok_any = hs.groupby('img')['ok'].any()
    o = {'rule': 'oracle, ' + sname}
    okk = pd.Series(False, index=df.index); okk[ok_any.index] = ok_any.values
    for ds in ['COCO', 'OpenImages', 'ClockMovies']:
      o[ds] = okk[df['dataset'] == ds].mean()
    o['held-out'] = okk[df['dataset'] != 'COCO'].mean(); o['ALL'] = okk.mean()
    rows.append(o)
    add('max-quality, ' + sname, pick(hs, hs['quality']))
    hs2 = hs.copy()
    add('consensus, ' + sname, pick(hs2, hs2['support'] + 1e-3 * hs2['quality']))
    # learned selector, trained on COCO hypotheses only
    X = features(hs)
    tr = (hs['dataset'] == 'COCO').values
    clf = LogisticRegression(max_iter=2000, C=args.C).fit(X[tr], hs['ok'][tr])
    add('learned (COCO-trained), ' + sname, pick(hs, clf.predict_proba(X)[:, 1]))
  first = h[(h['wd'] == 15) & (h['name'] != 'ellipse2')].copy()
  order = {'ellipse': 0, 'box': 1, 'stn': 2, 'raw': 3}
  first = first.assign(o=first['name'].map(order)).sort_values('o').groupby('img').head(1)
  add('first (no fit check), 15 deg', first)
  out = pd.DataFrame(rows)
  os.makedirs(args.out_dir, exist_ok=True)
  out.to_csv(os.path.join(args.out_dir, 'selection.csv'), index=False)
  print(out.to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--run', type=str, default='../results/geo_hyplog')
  parser.add_argument('--out_dir', type=str, default='../results/selection')
  parser.add_argument('--C', type=float, default=1.0)
  main(parser.parse_args())
