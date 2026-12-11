"""Accuracy metrics for clock reading.

Base paper (Yang et al. 2022): overall correct when the circular error is <= 1 minute;
hour accuracy = predicted hour digit correct; minute accuracy = minute within +-1.
TickTockVQA (Choi et al. 2026): minute tolerance +-2; "swap-equivalence" also counts a prediction
as correct when it equals the reading with hour and minute hands swapped. Their exact boundary
handling is not specified, so both a circular-total version (acc_tol2) and an hour-exact version
(tt_full) are reported.
"""
import numpy as np
import pandas as pd

from .timeutil import circ, swap_err


def metrics(p, t):
  """p, t: arrays of predicted / true minutes (0..719). Returns a dict of scalar metrics."""
  p = np.asarray(p, dtype=float)
  t = np.asarray(t, dtype=float)
  n = len(p)
  if n == 0:
    return {'n': 0}
  e = circ(p - t)
  hour_ok = (np.floor(p / 60) % 12) == (np.floor(t / 60) % 12)
  emin = circ(np.mod(p, 60) - np.mod(t, 60), 60)
  sw = swap_err(p, t)
  return {
      'n': n,
      'acc_tol1': np.mean(e <= 1),                      # base paper top-1
      'acc_tol2': np.mean(e <= 2),
      'swapeq_tol1': np.mean((e <= 1) | (sw <= 1)),
      'swapeq_tol2': np.mean((e <= 2) | (sw <= 2)),
      'tt_full': np.mean(hour_ok & (emin <= 2)),        # TickTockVQA-style full time
      'tt_full_swapeq': np.mean((hour_ok & (emin <= 2)) | (sw <= 2)),
      'hour_acc': np.mean(hour_ok),
      'minute_acc_tol1': np.mean(emin <= 1),
      'minute_acc_tol2': np.mean(emin <= 2),
      'mae_min': float(np.mean(e)),
      'median_err_min': float(np.median(e)),
  }


def metrics_table(df, group_cols=('dataset',), pred_col='pred_min', true_col='actual_min', extra=None):
  """Per-group metrics table. df must contain numeric pred/true minute columns (NaN rows dropped)."""
  d = df.dropna(subset=[pred_col, true_col])
  rows = []
  groups = list(d.groupby(list(group_cols))) if group_cols else []
  groups.append((('ALL',) * max(1, len(group_cols)), d))
  for key, g in groups:
    key = key if isinstance(key, tuple) else (key,)
    r = dict(zip(group_cols or ['group'], key))
    r.update(metrics(g[pred_col].values, g[true_col].values))
    if extra:
      r.update(extra(g))
    rows.append(r)
  return pd.DataFrame(rows)


def load_predictions(path):
  """Read a predictions.csv (eval_export schema) and add numeric pred_min / actual_min columns."""
  from .timeutil import to_min
  df = pd.read_csv(path, keep_default_na=False, dtype=str)
  df['pred_min'] = df['predicted_time'].map(to_min).astype(float)
  df['actual_min'] = df['actual_time'].map(to_min).astype(float)
  return df
