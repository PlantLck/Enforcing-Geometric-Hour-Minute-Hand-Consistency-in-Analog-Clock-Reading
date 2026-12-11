"""Evaluate the algorithmic reader on SynClock-GT (experiment E5, synthetic ladder).

Run from inside src/:
    python run_synclock.py --n 500                       # all levels, oracle rectification
    python run_synclock.py --levels 0 --n 50 --debug 20  # save debug figures

With oracle rectification the homography (levels >= 2) is undone with the known matrix and the
true hub and radius are given, so the experiment isolates hand extraction and decoding. Angle
errors are measured against the exact drawn hand angles.

Outputs in --out_dir (default ../results/synclock):
    per_clock.csv   one row per clock: level, truth, prediction, errors, hand-angle errors, flags
    summary.csv     per level: accuracy (+-1, +-2), hour/minute accuracy, median hand-angle errors
    debug/          debug figures (rectified dial with hands, polar image)
"""
import os
from argparse import ArgumentParser

import cv2
import numpy as np
import pandas as pd

from clockread.data.synclock_gt import gen_clock_gt, LEVELS
from clockread.reader import read_dial, draw_debug
from clockread import ellipse as ell_mod, rectify
from clockread.metrics import metrics
from clockread.timeutil import circ, wrap180, fmt


def oracle_rectify(s):
  img = s['img']
  if s['level'] >= 2:
    img = cv2.warpPerspective(img, np.linalg.inv(s['M']), (img.shape[1], img.shape[0]))
  return img, s['hub'], s['radius']


def project(M, p):
  q = M @ np.array([p[0], p[1], 1.])
  return q[:2] / q[2]


def estimate_rectify(s, mode):
  """Non-oracle rectification. Returns (dial image, hub, radius, true hub in the dial frame, ok)."""
  img = s['img']
  S = img.shape[0]
  true_hub_img = project(s['M'], s['hub'])
  if mode == 'ellipse':
    e = ell_mod.fit_dial_ellipse(img)
    if e is not None:
      dial, hub, R, A = ell_mod.ellipse_rectify(img, e, size=S)
      th = A @ np.array([true_hub_img[0], true_hub_img[1], 1.])
      hub = rectify.refine_hub(dial, hub, R)
      return dial, hub, R, th, True
  # 'none' or ellipse failure: use the image as it is, centre and canonical radius
  hub = np.array([S / 2., S / 2.])
  R = rectify.CANON_RADIUS * S / 2.
  return img, rectify.refine_hub(img, hub, R), R, true_hub_img, False


def main(args):
  os.makedirs(os.path.join(args.out_dir, 'debug'), exist_ok=True)
  rows = []
  for level in args.levels:
    for k in range(args.n):
      seed = 100000 * level + k
      s = gen_clock_gt(level=level, seed=seed)
      if args.rectify == 'oracle':
        img, hub, radius = oracle_rectify(s)
        true_hub, fit_ok = hub, True
      else:
        img, hub, radius, true_hub, fit_ok = estimate_rectify(s, args.rectify)
      r = read_dial(img, hub, radius)
      res = r['result']
      row = {'level': level, 'level_name': LEVELS[level], 'seed': seed, 't_label': s['t_label'],
             't_true': s['t_true'], 'actual_time': fmt(s['t_label']), 'n_cands': len(r['cands']),
             'has_second': s['theta_s'] is not None, 'rect_clock': s['rect_clock'],
             'hour_len': s['hour_len'], 'minute_len': s['minute_len'], 'fit_ok': int(fit_ok),
             'hub_err': float(np.hypot(*(np.asarray(hub) - true_hub)) / radius)}
      if res is None:
        row.update({'pred_min': np.nan, 'predicted_time': ''})
      else:
        row.update({'pred_min': res['t'], 'predicted_time': fmt(res['t']),
                    'err_min': float(circ(res['t'] - s['t_label'])),
                    'hour_angle_err': abs(float(wrap180(res['theta_hour'] - s['theta_h']))),
                    'minute_angle_err': abs(float(wrap180(res['theta_minute'] - s['theta_m']))),
                    'residual_deg': res['residual_deg'], 'ambiguous': res['ambiguous']})
      rows.append(row)
      if k < args.debug:
        cv2.imwrite(os.path.join(args.out_dir, 'debug', 'L{}_{:04d}.png'.format(level, k)),
                    draw_debug(img, r, gt=s['t_label']))
    print('level', level, 'done', flush=True)

  df = pd.DataFrame(rows)
  df.to_csv(os.path.join(args.out_dir, 'per_clock.csv'), index=False)
  summ = []
  for level, d in df.groupby('level'):
    ok = d.dropna(subset=['pred_min'])
    m = metrics(d['pred_min'].fillna(-1000).values, d['t_label'].values)
    m.update({'level': level, 'level_name': LEVELS[level], 'no_reading': int(d['pred_min'].isna().sum()),
              'median_hour_angle_err': ok['hour_angle_err'].median(),
              'median_minute_angle_err': ok['minute_angle_err'].median(),
              'ambiguous_rate': ok['ambiguous'].mean(), 'fit_rate': d['fit_ok'].mean(),
              'median_hub_err': d['hub_err'].median()})
    summ.append(m)
  summ = pd.DataFrame(summ)
  cols = ['level', 'level_name', 'n', 'acc_tol1', 'acc_tol2', 'swapeq_tol1', 'hour_acc', 'minute_acc_tol1',
          'mae_min', 'median_hour_angle_err', 'median_minute_angle_err', 'median_hub_err', 'fit_rate',
          'ambiguous_rate', 'no_reading']
  summ[cols].to_csv(os.path.join(args.out_dir, 'summary.csv'), index=False)
  print(summ[cols].to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--levels', type=int, nargs='+', default=[0, 1, 2, 3, 4])
  parser.add_argument('--n', type=int, default=300)
  parser.add_argument('--debug', type=int, default=0, help='debug figures per level')
  parser.add_argument('--out_dir', type=str, default='../results/synclock')
  parser.add_argument('--rectify', choices=['oracle', 'ellipse', 'none'], default='oracle',
                      help='oracle: undo the known homography; ellipse: fit the dial ellipse; none: no rectification')
  main(parser.parse_args())
