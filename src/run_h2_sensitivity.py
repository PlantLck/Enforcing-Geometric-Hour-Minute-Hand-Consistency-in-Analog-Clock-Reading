"""E4: how good must hand evidence be for consistency re-ranking (H2) to help?

Run from inside src/ after `python eval_export.py --save_outputs`:
    python run_h2_sensitivity.py

Simulated evidence replaces the measured profile: ridges at the TRUE hand angles plus Gaussian angle
noise (sigma), each hand missed with probability `miss`, plus `n_spur` spurious ridges at random
angles (shadows, decoration). The minute ridge is longer (0.85) than the hour ridge (0.5).
The real classifier softmax is re-ranked (run_consistency.rescore). Settings are tuned on COCO per
noise configuration; the table reports the held-out sets (OpenImages + Clock Movies).

Writes ../results/h2_sensitivity/sensitivity.csv.
"""
import os
from argparse import ArgumentParser
from itertools import product

import numpy as np
import pandas as pd

from run_consistency import rescore, window_max
from clockread.timeutil import circ, to_min


def simulate(t, sigma, miss, n_spur, rng):
  N = len(t)
  L = np.zeros((N, 720))
  th, tm = (t / 2.) % 360, (t % 60) * 6.
  for ang, length in ((th, 0.5), (tm, 0.85)):
    a = ang + rng.normal(0, sigma, N)
    keep = rng.random(N) >= miss
    b = np.round(a / 0.5).astype(int) % 720
    L[np.arange(N)[keep], b[keep]] = np.maximum(L[np.arange(N)[keep], b[keep]], length)
  for _ in range(n_spur):
    b = rng.integers(0, 720, N)
    L[np.arange(N), b] = np.maximum(L[np.arange(N), b], rng.uniform(0.3, 0.9, N))
  return L


def main(args):
  base = pd.read_csv(os.path.join(args.base_run, 'predictions.csv'), keep_default_na=False, dtype=str)
  out = np.load(os.path.join(args.base_run, 'model_outputs.npz'))
  probs = dict(zip(out['warped_file'], out['probs']))
  df = base[base['dataset'].isin(['COCO', 'OpenImages', 'ClockMovies'])].reset_index(drop=True)
  logp = np.log(np.stack([probs[w] for w in df['warped_file']]) + 1e-12)
  t = df['actual_time'].map(to_min).values.astype(float)
  tune = (df['dataset'] == 'COCO').values
  hold = ~tune
  base_acc = np.mean(circ(np.argmax(logp[hold], 1) - t[hold]) <= 1)
  rng = np.random.default_rng(0)
  rows = []
  for sigma, miss, n_spur in product(args.sigmas, args.misses, args.spurs):
    L = simulate(t, sigma, miss, n_spur, rng)
    best = (-1, None)
    for mode, k, lam, mu, delta in product(['soft', 'targeted'], [3, 5, 10], [0.5, 1, 2, 4], [0, 1, 2], [1, 3, 5]):
      E = window_max(L[tune], delta)
      acc = np.mean(circ(rescore(logp[tune], E, mode, k, lam, mu)[:, 0] - t[tune]) <= 1)
      if acc > best[0]:
        best = (acc, (mode, k, lam, mu, delta))
    mode, k, lam, mu, delta = best[1]
    p = rescore(logp[hold], window_max(L[hold], delta), mode, k, lam, mu)[:, 0]
    acc = np.mean(circ(p - t[hold]) <= 1)
    rows.append({'sigma_deg': sigma, 'miss_rate': miss, 'n_spurious': n_spur, 'classifier_acc': base_acc,
                 'reranked_acc': acc, 'gain_pts': 100 * (acc - base_acc), 'mode': mode, 'k': k, 'lam': lam,
                 'mu': mu, 'delta': delta})
    print(rows[-1], flush=True)
  os.makedirs(args.out_dir, exist_ok=True)
  pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'sensitivity.csv'), index=False)


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--base_run', type=str, default='../results/full+++')
  parser.add_argument('--out_dir', type=str, default='../results/h2_sensitivity')
  parser.add_argument('--sigmas', type=float, nargs='+', default=[0.5, 2, 5, 10])
  parser.add_argument('--misses', type=float, nargs='+', default=[0.0, 0.3, 0.6])
  parser.add_argument('--spurs', type=int, nargs='+', default=[0, 2])
  main(parser.parse_args())
