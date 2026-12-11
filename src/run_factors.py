"""Diagnosis: which single factor breaks the algorithmic reader? (SynClock-GT, one lever at a time)

Run from inside src/:
    python run_factors.py --n 150

Every condition starts from clean SynClock-GT clocks (level 0: upright, hour + minute hands only, no
artefacts) and changes exactly one factor. Geometry is oracle-rectified unless the factor is itself a
geometry error (hub offset, radius error, in-plane rotation, tilt), so each row isolates one cause.
Two reader configurations: 'run' (hub-connected runs, no geometry refinement) and 'final'
(15-deg pie slices + pivot from hand lines + orientation from 12/60-fold symmetry).

Stage diagnostics per condition:
  found_both   both true hands are among the candidates (within 6 deg)
  acc_tol1     time correct within +-1 minute
  acc_tol5     within +-5 minutes
  hour_acc     hour digit correct
  med_err_h/m  median angle error of the chosen hour / minute hand (deg)

Writes ../results/factors/factors.csv
"""
import os
from argparse import ArgumentParser

import cv2
import numpy as np
import pandas as pd

from clockread.data.synclock_gt import gen_clock_gt
from clockread.reader import read_dial
from clockread.timeutil import circ, wrap180

GRAY = lambda v: (v, v, v)

# name -> (force dict for the generator, geometry perturbation dict)
CONDITIONS = [
    ('baseline (clean)', {}, {}),
    ('hub offset 0.03 R', {}, {'hub_offset': 0.03}),
    ('hub offset 0.07 R', {}, {'hub_offset': 0.07}),
    ('hub offset 0.15 R', {}, {'hub_offset': 0.15}),
    ('radius x0.8', {}, {'radius_scale': 0.8}),
    ('radius x1.2', {}, {'radius_scale': 1.2}),
    ('in-plane rotation 10 deg', {'rotation_deg': 10}, {'keep_distortion': True}),
    ('in-plane rotation 30 deg', {'rotation_deg': 30}, {'keep_distortion': True}),
    ('tilt 30 deg (unrectified)', {'tilt_deg': 30}, {'keep_distortion': True}),
    ('tilt 50 deg (unrectified)', {'tilt_deg': 50}, {'keep_distortion': True}),
    ('resolution 128 px', {'resolution_px': 128}, {}),
    ('resolution 64 px', {'resolution_px': 64}, {}),
    ('resolution 32 px', {'resolution_px': 32}, {}),
    ('blur 5 px', {'blur_k': 5}, {}),
    ('blur 11 px', {'blur_k': 11}, {}),
    ('noise +-30', {'noise': 30}, {}),
    ('noise +-60', {'noise': 60}, {}),
    ('hand contrast high (0 on 220)', {'dial_colour': GRAY(220), 'hand_colour': GRAY(0)}, {}),
    ('hand contrast mid (120 on 220)', {'dial_colour': GRAY(220), 'hand_colour': GRAY(120)}, {}),
    ('hand contrast low (180 on 220)', {'dial_colour': GRAY(220), 'hand_colour': GRAY(180)}, {}),
    ('thin hands (3 px)', {'minute_thick': 3, 'hour_thick': 3}, {}),
    ('equal hand lengths (0.75)', {'hour_len': 0.75, 'minute_len': 0.75}, {}),
    ('second hand', {'second_hand': True}, {}),
    ('alarm hand', {'alarm_hand': True}, {}),
    ('hand shadows', {'artefacts': True, 'shadows': True, 'random_lines': 0}, {}),
    ('5 random lines', {'artefacts': True, 'shadows': False, 'random_lines': 5}, {}),
    ('large Roman numerals', {'numerals': True, 'roman': True, 'numeral_scale': 2.0}, {}),
    ('rectangular dial', {'rect_clock': True}, {}),
]


def geometry(s, pert, rng):
  """Oracle rectification, then the requested geometry error."""
  img = s['img']
  if not pert.get('keep_distortion'):
    img = cv2.warpPerspective(img, np.linalg.inv(s['M']), (img.shape[1], img.shape[0]))
  hub = s['hub'].copy()
  R = s['radius'] * pert.get('radius_scale', 1.0)
  if pert.get('hub_offset'):
    a = rng.uniform(0, 2 * np.pi)
    hub = hub + pert['hub_offset'] * s['radius'] * np.array([np.cos(a), np.sin(a)])
  return img, hub, R


def main(args):
  rng = np.random.default_rng(0)
  rows = []
  for name, force, pert in CONDITIONS:
    configs = [('run', dict(evidence='run')),
               ('final', dict(evidence='wedge', wedge_deg=args.wedge_deg, pivot_iters=3, orient=True))]
    for cname, kw in configs:
      res = []
      for k in range(args.n):
        s = gen_clock_gt(0, seed=k, force=force)
        img, hub, R = geometry(s, pert, rng)
        r = read_dial(img, hub, R, **kw)
        rot = r.get('rotation', 0.0)
        o = r['result']
        th, tm = s['theta_h'], s['theta_m']
        found_h = any(abs(wrap180(c['theta'] - th)) <= 6 for c in r['cands'])
        found_m = any(abs(wrap180(c['theta'] - tm)) <= 6 for c in r['cands'])
        e = circ(o['t'] - s['t_label']) if o else 720
        res.append({'found_both': found_h and found_m, 'acc_tol1': e <= 1, 'acc_tol5': e <= 5,
                    'hour_ok': o is not None and (o['t'] // 60) == (s['t_label'] // 60),
                    'err_h': abs(wrap180(o['theta_hour'] - th)) if o else np.nan,
                    'err_m': abs(wrap180(o['theta_minute'] - tm)) if o else np.nan})
      d = pd.DataFrame(res)
      rows.append({'condition': name, 'evidence': cname, 'n': args.n,
                   'found_both': d.found_both.mean(), 'acc_tol1': d.acc_tol1.mean(), 'acc_tol5': d.acc_tol5.mean(),
                   'hour_acc': d.hour_ok.mean(), 'med_err_h': d.err_h.median(), 'med_err_m': d.err_m.median()})
    print(name, 'done', flush=True)
  df = pd.DataFrame(rows)
  os.makedirs(args.out_dir, exist_ok=True)
  df.to_csv(os.path.join(args.out_dir, 'factors.csv'), index=False)
  wide = df.pivot_table(index='condition', columns='evidence', values=['acc_tol1', 'found_both'], sort=False)
  print(wide.round(3).to_string())


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--n', type=int, default=150)
  parser.add_argument('--wedge_deg', type=float, default=15.0)
  parser.add_argument('--out_dir', type=str, default='../results/factors')
  main(parser.parse_args())
