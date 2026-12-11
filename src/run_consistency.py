"""H2: enforce hour-minute hand consistency on the base classifier at decoding time (no retraining).

Run from inside src/ after
    python eval_export.py --save_outputs      (720-way softmax per image)
    python run_geometric.py                   (hand-evidence profiles per image)
then
    python run_consistency.py

Every candidate time t implies two hand angles, theta_h = t / 2 and theta_m = 6 (t mod 60). The
geometric front end gives, per image, the hub-connected ridge length L(theta) (0 = nothing, 1 = reaches
the rim). The classifier's candidates are re-scored:

  soft:  score(t) = log p(t) + lam * [E(theta_h) + E(theta_m)] + mu * [E(theta_m) - E(theta_h)]
         where E(theta) = max of L within +-delta degrees, and only the top-k classifier candidates
         are eligible (k bounds how far the evidence can move the answer)
  veto:  among the top-k candidates, take the most probable one whose two hands both have
         evidence E >= tau; fall back to the classifier's top-1

The mu term encodes "the minute hand is the longer one", which is what separates t from its
hand-swapped twin when the angles alone are ambiguous.

Hyper-parameters are chosen on COCO only; OpenImages and Clock Movies are held out.
Writes <out_dir>/predictions.csv (eval_export schema), grid.csv and metrics.csv.
"""
import os
from argparse import ArgumentParser
from itertools import product

import numpy as np
import pandas as pd

from clockread.metrics import metrics_table, metrics
from clockread.timeutil import fmt, circ, to_min, swap

T = np.arange(720)
H_BIN = np.round(T / 2. / 0.5).astype(int) % 720             # hour-hand angle bin (0.5 deg bins)
M_BIN = np.round((T % 60) * 6. / 0.5).astype(int) % 720      # minute-hand angle bin


def window_max(L, delta_deg):
  """E(theta) = max of L over +-delta (circular), for every 0.5-degree bin. L: (N, 720)."""
  w = int(round(delta_deg / 0.5))
  E = L.copy()
  for s in range(1, w + 1):
    E = np.maximum(E, np.maximum(np.roll(L, s, axis=1), np.roll(L, -s, axis=1)))
  return E


def rescore(logp, E, mode, k, lam=0., mu=0., tau=0.):
  """Returns re-ranked predictions (N, 3) of minutes."""
  eh, em = E[:, H_BIN], E[:, M_BIN]                      # (N, 720) evidence for each candidate time
  order = np.argsort(-logp, axis=1)
  topk = np.zeros_like(logp, dtype=bool)
  np.put_along_axis(topk, order[:, :k], True, axis=1)
  if mode == 'targeted':
    # only the classifier's top-1 and its consistency twins (hand swap, +-1 hour) may win
    top1 = order[:, :1].astype(float)
    twins = np.concatenate([swap(top1), top1 + 60, top1 - 60], axis=1) % 720
    near = (circ(T[None, None, :] - twins[:, :, None]) <= 2).any(1)
    allowed = near | (T[None, :] == top1)
    topk &= allowed
    s = logp + lam * (eh + em) + mu * (em - eh)
  elif mode == 'soft':
    s = logp + lam * (eh + em) + mu * (em - eh)
  else:   # veto: keep classifier order, but demote candidates without evidence for both hands
    ok = (eh >= tau) & (em >= tau)
    s = logp + np.where(ok, 0., -1e3)
  s = np.where(topk, s, -np.inf)
  return np.argsort(-s, axis=1)[:, :3]


def main(args):
  base = pd.read_csv(os.path.join(args.base_run, 'predictions.csv'), keep_default_na=False, dtype=str)
  out = np.load(os.path.join(args.base_run, 'model_outputs.npz'))
  ev = np.load(os.path.join(args.evidence_run, 'evidence.npz'))
  probs = dict(zip(out['warped_file'], out['probs']))
  Ls = dict(zip(ev['warped_file'], ev['L']))
  df = base[base['warped_file'].isin(Ls.keys()) & base['dataset'].isin(['COCO', 'OpenImages', 'ClockMovies'])]
  df = df.reset_index(drop=True)
  logp = np.log(np.stack([probs[w] for w in df['warped_file']]) + 1e-12)
  L = np.stack([Ls[w] for w in df['warped_file']]).astype(np.float64)
  t = df['actual_time'].map(to_min).values.astype(float)
  tune = (df['dataset'] == args.tune_on).values

  base_pred = np.argmax(logp, axis=1)
  rows = [dict(mode='classifier', k=1, lam=0, mu=0, delta=0, tau=0,
               tune_acc=np.mean(circ(base_pred[tune] - t[tune]) <= 1))]
  best = (rows[0]['tune_acc'], rows[0])
  E_cache = {}
  for delta in args.deltas:
    E_cache[delta] = window_max(L, delta)
  for delta, k, lam, mu in product(args.deltas, args.ks, args.lams, args.mus):
    p = rescore(logp[tune], E_cache[delta][tune], 'soft', k, lam, mu)[:, 0]
    r = dict(mode='soft', k=k, lam=lam, mu=mu, delta=delta, tau=0, tune_acc=np.mean(circ(p - t[tune]) <= 1))
    rows.append(r)
    if r['tune_acc'] > best[0] + 1e-9:
      best = (r['tune_acc'], r)
  for delta, k, lam, mu in product(args.deltas, args.ks, args.lams, args.mus):
    p = rescore(logp[tune], E_cache[delta][tune], 'targeted', k, lam, mu)[:, 0]
    r = dict(mode='targeted', k=k, lam=lam, mu=mu, delta=delta, tau=0, tune_acc=np.mean(circ(p - t[tune]) <= 1))
    rows.append(r)
  for delta, k, tau in product(args.deltas, args.ks, args.taus):
    p = rescore(logp[tune], E_cache[delta][tune], 'veto', k, tau=tau)[:, 0]
    r = dict(mode='veto', k=k, lam=0, mu=0, delta=delta, tau=tau, tune_acc=np.mean(circ(p - t[tune]) <= 1))
    rows.append(r)
  grid = pd.DataFrame(rows).sort_values('tune_acc', ascending=False)
  os.makedirs(args.out_dir, exist_ok=True)
  grid.to_csv(os.path.join(args.out_dir, 'grid.csv'), index=False)
  b = best[1]
  print('best on {} (tuning set): {}'.format(args.tune_on, b))
  best_veto = grid[grid['mode'] == 'veto'].iloc[0].to_dict()
  print('best veto on {}: {}'.format(args.tune_on, {k: best_veto[k] for k in ['k', 'delta', 'tau', 'tune_acc']}))
  if args.mode:
    b = grid[grid['mode'] == args.mode].iloc[0].to_dict()
    print('using best {} setting: {}'.format(args.mode, b))

  # apply the chosen setting to every image
  top3 = rescore(logp, E_cache[b['delta']], b['mode'], int(b['k']), b['lam'], b['mu'], b['tau'])
  res = df[['dataset', 'image_name', 'image_path', 'actual_time', 'detector_iou50', 'warped_file']].copy()
  res['predicted_time'] = [fmt(x) for x in top3[:, 0]]
  res['top3_predictions'] = ['; '.join(fmt(x) for x in r) for r in top3]
  e = circ(top3[:, 0] - t)
  res['error_minutes'] = e.astype(int)
  res['correct'] = (e <= 1).astype(int)
  res['note'] = ''
  res['changed'] = (top3[:, 0] != base_pred).astype(int)
  res['classifier_time'] = [fmt(x) for x in base_pred]
  cols = ['dataset', 'image_name', 'image_path', 'predicted_time', 'actual_time', 'error_minutes', 'correct',
          'top3_predictions', 'detector_iou50', 'warped_file', 'note', 'changed', 'classifier_time']
  res[cols].to_csv(os.path.join(args.out_dir, 'predictions.csv'), index=False)

  res['pred_min'] = top3[:, 0].astype(float)
  res['actual_min'] = t
  tab = metrics_table(res)
  tab['split'] = np.where(tab['dataset'] == args.tune_on, 'tuning', np.where(tab['dataset'] == 'ALL', 'all', 'held-out'))
  base_tab = metrics_table(res.assign(pred_min=base_pred.astype(float)))
  tab['classifier_acc_tol1'] = base_tab['acc_tol1'].values
  tab['classifier_swapeq_tol1'] = base_tab['swapeq_tol1'].values
  tab['changed'] = [res[res['dataset'] == d]['changed'].sum() if d != 'ALL' else res['changed'].sum() for d in tab['dataset']]
  tab.to_csv(os.path.join(args.out_dir, 'metrics.csv'), index=False)
  print(tab[['dataset', 'split', 'n', 'classifier_acc_tol1', 'acc_tol1', 'classifier_swapeq_tol1', 'swapeq_tol1',
             'hour_acc', 'changed']].to_string(index=False, float_format=lambda x: '{:.4f}'.format(x)))


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--base_run', type=str, default='../results/full+++')
  parser.add_argument('--evidence_run', type=str, default='../results/geometric')
  parser.add_argument('--out_dir', type=str, default='../results/consistency')
  parser.add_argument('--tune_on', type=str, default='COCO')
  parser.add_argument('--mode', choices=['soft', 'targeted', 'veto'], default=None,
                      help='force a re-ranking mode (its best grid setting); default: best overall')
  parser.add_argument('--ks', type=int, nargs='+', default=[2, 3, 5, 10, 20])
  parser.add_argument('--lams', type=float, nargs='+', default=[0.25, 0.5, 1, 2, 4, 8])
  parser.add_argument('--mus', type=float, nargs='+', default=[0, 0.5, 1, 2])
  parser.add_argument('--deltas', type=float, nargs='+', default=[1, 2, 3, 5])
  parser.add_argument('--taus', type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.5])
  main(parser.parse_args())
