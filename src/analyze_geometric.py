"""Diagnosis of the algorithmic reader on real images, and an angle gallery.

Run from inside src/ after run_geometric.py:
    python analyze_geometric.py                                   # ../results/geometric
    python analyze_geometric.py --run ../results/geometric_wedge

Writes to <run>/analysis/:
  tolerance.csv        accuracy vs tolerance (+-1 .. +-60 min), hour-only, minute-only
  stages.csv           failure stage shares: both hands among candidates / one / none; decoded right
  angle_errors.csv     signed hour/minute angle errors when both chosen hands are near the truth
                       (is the error a common rotation of the dial, or independent per hand?)
  strata.csv           accuracy and both-found rate by crop size, dial tilt (ellipse axis ratio),
                       ellipse found, and TickTockVQA attributes (clock type, numerals, environment)
  angle_gallery.html   input crop | rectified dial with predicted (red hour, blue minute) and true
                       (green) hands | polar evidence; grouped by failure stage, with angles in the caption
"""
import glob
import html
import os
import random
from argparse import ArgumentParser
from urllib.parse import quote

import numpy as np
import pandas as pd

TOLS = [1, 2, 5, 10, 15, 30, 60]


def stage(r, tol=6.0):
  if r['cand_err_h'] == '' or pd.isna(r['cand_err_h']):
    return 'no candidates'
  h, m = float(r['cand_err_h']) <= tol, float(r['cand_err_m']) <= tol
  ok = str(r['correct']) == '1'
  if h and m:
    return 'both hands found, read correctly' if ok else 'both hands found, misread'
  if h or m:
    return 'one hand found' + (' (read correctly)' if ok else '')
  return 'neither hand found' + (' (read correctly)' if ok else '')


def ttvqa_attributes(data_dir):
  files = sorted(glob.glob(os.path.join(data_dir, 'test-*.parquet')))
  if not files:
    return None
  import pyarrow.parquet as pq
  cols = ['image_name', 'clock_type', 'design', 'environment', 'transformation']
  t = pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in files])
  t['design'] = t['design'].map(lambda x: ', '.join(x) if x is not None else '')
  return t.drop_duplicates('image_name')


def main(args):
  run = args.run
  out = os.path.join(run, 'analysis')
  os.makedirs(out, exist_ok=True)
  d = pd.read_csv(os.path.join(run, 'predictions.csv'), keep_default_na=False)
  num = lambda c: pd.to_numeric(d[c], errors='coerce')
  err = num('error_minutes').fillna(720)
  pt, tt = num('pred_theta_h'), num('true_theta_h')

  # 1. tolerance curve
  rows = []
  for ds, g in list(d.groupby('dataset')) + [('ALL', d)]:
    e = err[g.index]
    r = {'dataset': ds, 'n': len(g)}
    for t in TOLS:
      r['acc_tol{}'.format(t)] = float((e <= t).mean())
    r['hour_acc'] = float((np.abs(((num('dtheta_h')[g.index] + 180) % 360) - 180) <= 15).mean())
    r['minute_hand_within_6deg'] = float((num('dtheta_m')[g.index].abs() <= 6).mean())
    rows.append(r)
  tol = pd.DataFrame(rows)
  tol.to_csv(os.path.join(out, 'tolerance.csv'), index=False)

  # 2. stages
  d['stage'] = d.apply(stage, axis=1)
  st = d.groupby('stage').size().rename('n').to_frame()
  st['share'] = st['n'] / len(d)
  st.to_csv(os.path.join(out, 'stages.csv'))

  # 3. angle error structure (both chosen hands within 30 deg of the truth)
  dh, dm = num('dtheta_h'), num('dtheta_m')
  near = (dh.abs() <= 30) & (dm.abs() <= 30)
  sub = pd.DataFrame({'dtheta_h': dh[near], 'dtheta_m': dm[near]})
  ang = {'n_near': int(near.sum()), 'corr_h_m': float(sub.corr().iloc[0, 1]) if len(sub) > 5 else np.nan,
         'median_abs_h': float(sub.dtheta_h.abs().median()), 'median_abs_m': float(sub.dtheta_m.abs().median()),
         'mean_h': float(sub.dtheta_h.mean()), 'mean_m': float(sub.dtheta_m.mean()),
         'share_min_hand_over_6deg': float((sub.dtheta_m.abs() > 6).mean()),
         'share_common_rotation': float(((np.sign(sub.dtheta_h) == np.sign(sub.dtheta_m)) &
                                         (sub.dtheta_m.abs() > 3)).mean())}
  pd.DataFrame([ang]).to_csv(os.path.join(out, 'angle_errors.csv'), index=False)
  sub.to_csv(os.path.join(out, 'angle_errors_points.csv'), index=False)

  # 4. strata
  d['found_both'] = d['stage'].str.startswith('both')
  d['ok'] = err <= 1
  strata = []
  def add(name, key):
    for v, g in d.groupby(key, observed=True):
      strata.append({'factor': name, 'value': str(v), 'n': len(g), 'acc_tol1': g['ok'].mean(),
                     'acc_tol5': (err[g.index] <= 5).mean(), 'found_both': g['found_both'].mean()})
  d['crop_bin'] = pd.cut(num('crop_px'), [0, 64, 128, 256, 512, 1e5], labels=['<64', '64-128', '128-256', '256-512', '>512'])
  add('crop size (px)', 'crop_bin')
  d['tilt_bin'] = pd.cut(num('ellipse_ratio'), [0, 0.6, 0.8, 0.9, 1.01], labels=['<0.6', '0.6-0.8', '0.8-0.9', '>0.9'])
  add('ellipse minor/major (1 = frontal)', 'tilt_bin')
  add('ellipse found', 'ellipse_ok')
  attrs = ttvqa_attributes(args.ttvqa_dir)
  if attrs is not None:
    d = d.merge(attrs, on='image_name', how='left')
    d['ok'] = d['ok'].astype(bool)
    for c in ['clock_type', 'design', 'environment', 'transformation']:
      d[c] = d[c].fillna('(not in TickTockVQA)')
      add('TickTockVQA ' + c, c)
  pd.DataFrame(strata).to_csv(os.path.join(out, 'strata.csv'), index=False)

  # 5. gallery
  write_gallery(d, run, out, args.per_stage, args.seed)

  pd.set_option('display.width', 200)
  print(tol.to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))
  print(st.to_string(float_format=lambda x: '{:.3f}'.format(x)))
  print(pd.DataFrame([ang]).to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))
  print(pd.DataFrame(strata).to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))
  print('open', os.path.abspath(os.path.join(out, 'angle_gallery.html')))


def write_gallery(d, run, out, per_stage, seed):
  rng = random.Random(seed)
  order = ['both hands found, read correctly', 'both hands found, misread', 'one hand found',
           'one hand found (read correctly)', 'neither hand found', 'neither hand found (read correctly)', 'no candidates']
  css = """body{font-family:system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
  header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:2}
  header a{margin-right:14px;color:#1a5fb4;text-decoration:none;font-size:14px}
  h2{margin:22px 16px 4px} p{margin:0 16px 8px;color:#555;font-size:14px}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:12px;padding:0 16px}
  .card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:8px;font-size:12px}
  .row{display:flex;gap:6px;align-items:flex-start} .row img.crop{width:150px;height:150px;object-fit:cover}
  .row img.dbg{width:350px} .name{font-weight:600;word-break:break-all;margin-top:4px}
  table{border-collapse:collapse;margin-top:4px} td,th{border:1px solid #ddd;padding:2px 6px;text-align:right}"""
  parts = ['<!doctype html><html><head><meta charset="utf-8"><title>Algorithmic reader: angle gallery</title>',
           '<style>{}</style></head><body><header>'.format(css)]
  present = [s for s in order if (d['stage'] == s).any()]
  for s in present:
    parts.append('<a href="#{}">{} ({})</a>'.format(quote(s), html.escape(s), int((d['stage'] == s).sum())))
  parts.append('</header><p style="margin-top:10px">Each card: input crop | rectified dial with predicted hour '
               '(red) and minute (blue) hands, true hands (thin green), candidate rays (grey), and below it the '
               'polar evidence image (hub at top, rim at bottom, green curve = hub-connected length).</p>')
  for s in present:
    idx = list(d.index[d['stage'] == s])
    shown = sorted(rng.sample(idx, min(per_stage, len(idx))))
    parts.append('<h2 id="{}">{}</h2><p>{} images, showing {}</p><div class="grid">'.format(
        quote(s), html.escape(s), len(idx), len(shown)))
    for i in shown:
      r = d.loc[i]
      name = os.path.splitext(os.path.basename(r['warped_file']))[0]
      f = lambda v: '' if v == '' or pd.isna(v) else '{:.1f}'.format(float(v))
      parts.append(
          '<div class="card"><div class="row"><img class="crop" loading="lazy" src="{c}">'
          '<img class="dbg" loading="lazy" src="{g}"></div><div class="name">{n}</div>'
          '<table><tr><th></th><th>hour hand</th><th>minute hand</th><th>time</th></tr>'
          '<tr><th>predicted</th><td>{ph}&deg;</td><td>{pm}&deg;</td><td>{pt}</td></tr>'
          '<tr><th>actual</th><td>{th}&deg;</td><td>{tm}&deg;</td><td>{at}</td></tr>'
          '<tr><th>error</th><td>{dh}&deg;</td><td>{dm}&deg;</td><td>{em} min</td></tr></table>'
          '<div>{ds} &middot; crop {cp}px &middot; ellipse {eo}</div></div>'.format(
              c=quote('../crops/{}.jpg'.format(name)), g=quote('../debug/{}.jpg'.format(name)),
              n=html.escape(str(r['image_name'])), ph=f(r['pred_theta_h']), pm=f(r['pred_theta_m']),
              pt=html.escape(str(r['predicted_time'])), th=f(r['true_theta_h']), tm=f(r['true_theta_m']),
              at=html.escape(str(r['actual_time'])), dh=f(r['dtheta_h']), dm=f(r['dtheta_m']),
              em=html.escape(str(r['error_minutes'])), ds=html.escape(str(r['dataset'])),
              cp=html.escape(str(r['crop_px'])), eo='found (ratio {})'.format(r['ellipse_ratio']) if str(r['ellipse_ok']) == '1' else 'not found (STN)'))
    parts.append('</div>')
  parts.append('</body></html>')
  with open(os.path.join(out, 'angle_gallery.html'), 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(parts))


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--run', type=str, default='../results/geometric')
  parser.add_argument('--ttvqa_dir', type=str, default='../data/ticktockvqa')
  parser.add_argument('--per_stage', type=int, default=40)
  parser.add_argument('--seed', type=int, default=0)
  main(parser.parse_args())
