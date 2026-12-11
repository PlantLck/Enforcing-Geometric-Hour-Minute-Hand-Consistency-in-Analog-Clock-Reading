"""Generate all report figures from the result CSVs (run from inside src/ after the experiments).

    python make_figures.py                 # -> ../report/figures/*.pdf (+ .png for slides)

Figures
  fig_pipeline        algorithmic reader on one real image: crop + rim, rectified dial, polar image,
                      pie-slice profile, decoded hands
  fig_ticktock        It's About Time on TickTockVQA: whole image vs detector crop (vs VLMs)
  fig_taxonomy        classifier error types per benchmark
  fig_sensitivity     H2 gain vs hand-evidence quality (heatmap)
  fig_ablation        algorithmic reader: cumulative improvements on the real benchmarks
  fig_wedge           pie-slice width sweep
  fig_factors         single-factor sweep on SynClock (first vs final reader)
  fig_strata          accuracy vs dial tilt and clock type
  fig_qualitative     angle-gallery examples (successes and failures)
  fig_label_noise     one image, two annotations, model prediction
"""
import ast
import os
from argparse import ArgumentParser

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = '../results'
plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.bbox': 'tight', 'savefig.dpi': 220})
C_CLS, C_GEO, C_ALT, C_GREY = '#1f5aa6', '#c8553d', '#5c946e', '#8c8c8c'


def save(fig, out, name):
  fig.savefig(os.path.join(out, name + '.pdf'))
  fig.savefig(os.path.join(out, name + '.png'))
  plt.close(fig)
  print('wrote', name)


def acc_all(run):
  p = os.path.join(R, run, 'metrics.csv')
  if not os.path.exists(p):
    return np.nan
  m = pd.read_csv(p)
  return 100 * float(m.loc[m['dataset'] == 'ALL', 'acc_tol1'].iloc[0])


def fig_ticktock(out):
  m = pd.read_csv(os.path.join(R, 'ticktock', 'metrics.csv'))
  a = m[(m['source'] == 'ALL') & (m['subset'] == 'all')].set_index('mode')
  labels = ['Zero-shot VLMs\n(best, Qwen2.5-VL)', 'It\'s About Time\nreported [TTVQA]', 'It\'s About Time\nwhole image (ours)',
            'Fine-tuned VLM\nITGR (Llama-11B)', 'It\'s About Time\n+ detector crop (ours)']
  vals = [6.04, 18.54, 100 * a.loc['whole', 'tt_full'], 46.22, 100 * a.loc['det', 'tt_full']]
  cols = [C_GREY, C_GREY, C_CLS, C_GREY, C_GEO]
  fig, ax = plt.subplots(figsize=(3.4, 2.2))
  ax.barh(range(5), vals, color=cols)
  for i, v in enumerate(vals):
    ax.text(v + 1, i, '{:.1f}'.format(v), va='center', fontsize=8)
  ax.set_yticks(range(5)); ax.set_yticklabels(labels, fontsize=7)
  ax.set_xlabel('TickTockVQA test full-time accuracy (%)'); ax.set_xlim(0, 85)
  save(fig, out, 'fig_ticktock')


def fig_taxonomy(out):
  p = os.path.join(R, 'full+++', 'analysis', 'error_types_by_dataset_pct.csv')
  t = pd.read_csv(p, index_col=0).drop(index=['Correct'], errors='ignore')
  order = ['Near miss', 'Hour off by one', 'Hands swapped', 'Hour wrong (other)', 'Minute wrong', 'Mirrored',
           'Upside down', 'Vertical flip', 'Rotated 90 CW', 'Rotated 90 CCW', 'Other']
  t = t.reindex([o for o in order if o in t.index])
  fig, ax = plt.subplots(figsize=(3.4, 2.3))
  x = np.arange(len(t)); w = 0.27
  for k, (ds, c) in enumerate(zip(['COCO', 'OpenImages', 'ClockMovies'], [C_CLS, C_GEO, C_ALT])):
    ax.bar(x + (k - 1) * w, t[ds], w, label=ds.replace('ClockMovies', 'Clock Movies'), color=c)
  ax.set_xticks(x); ax.set_xticklabels(t.index, rotation=55, ha='right', fontsize=7)
  ax.set_ylabel('% of images'); ax.legend(fontsize=7, frameon=False)
  save(fig, out, 'fig_taxonomy')


def fig_sensitivity(out):
  d = pd.read_csv(os.path.join(R, 'h2_sensitivity', 'sensitivity.csv'))
  d = d[d['n_spurious'] == 0].pivot_table(index='miss_rate', columns='sigma_deg', values='gain_pts')
  fig, ax = plt.subplots(figsize=(3.0, 1.9))
  im = ax.imshow(d.values, cmap='RdYlGn', vmin=-8, vmax=8, aspect='auto')
  for i in range(d.shape[0]):
    for j in range(d.shape[1]):
      ax.text(j, i, '{:+.1f}'.format(d.values[i, j]), ha='center', va='center', fontsize=8)
  ax.set_xticks(range(d.shape[1])); ax.set_xticklabels(['{:g}'.format(c) for c in d.columns])
  ax.set_yticks(range(d.shape[0])); ax.set_yticklabels(['{:.0%}'.format(r) for r in d.index])
  ax.set_xlabel('hand-angle noise sigma (deg)'); ax.set_ylabel('hands missed')
  fig.colorbar(im, ax=ax, label='gain (points)', fraction=0.05)
  save(fig, out, 'fig_sensitivity')


def fig_ablation(out, final_run):
  steps = [('STN rectification,\nhub-connected runs', 12.2),     # first full run (STN front end), see RESULTS.md E5
           ('+ ellipse rim fit,\nconcentric hub', acc_all('geometric_ellipse')),
           ('+ split-hand merge', acc_all('geo_ab_A')),
           ('+ orientation\n(12/60-fold phase)', acc_all('geo_ab_B')),
           ('+ pivot from\nhand lines', acc_all('geo_ab_D')),
           ('+ box fallback', acc_all('geo_ab_E')),
           ('+ pie slices 10 deg', acc_all('geo_ab_G')),
           ('+ pie slices 15 deg', acc_all('geo_wedge_15')),
           ('+ fit check\n(max quality, 4 warps)', acc_all('geo_v_Q'))]
  fin = acc_all(final_run)
  if not np.isnan(fin) and abs(fin - steps[-1][1]) > 0.05:
    steps.append(('+ consensus over\n4 warps x 3 widths', fin))
  fig, ax = plt.subplots(figsize=(3.4, 2.4))
  ax.bar(range(len(steps)), [s[1] for s in steps], color=[C_GREY] + [C_GEO] * (len(steps) - 1))
  ax.axhline(9.7, color='k', ls=':', lw=0.8)
  ax.text(len(steps) - 0.5, 10.3, 'Sobel+Hough baseline (COCO 9.7)', ha='right', fontsize=6.5)
  for i, s in enumerate(steps):
    ax.text(i, s[1] + 0.5, '{:.1f}'.format(s[1]), ha='center', fontsize=7)
  ax.set_xticks(range(len(steps))); ax.set_xticklabels([s[0] for s in steps], rotation=60, ha='right', fontsize=6.5)
  ax.set_ylabel('top-1 accuracy, all 4,470 images (%)'); ax.set_ylim(0, max(s[1] for s in steps) + 5)
  save(fig, out, 'fig_ablation')


def fig_wedge(out):
  ws = [6, 10, 15, 20, 25, 30]
  runs = {6: 'geo_wedge_6', 10: 'geo_ab_G', 15: 'geo_wedge_15', 20: 'geo_wedge_20', 25: 'geo_wedge_25', 30: 'geo_wedge_30'}
  vals = [acc_all(runs[w]) for w in ws]
  fig, ax = plt.subplots(figsize=(2.4, 1.7))
  ax.plot(ws, vals, 'o-', color=C_GEO)
  ax.set_xlabel('pie-slice width (deg)'); ax.set_ylabel('accuracy (%)')
  save(fig, out, 'fig_wedge')


def fig_factors(out):
  d = pd.read_csv(os.path.join(R, 'factors', 'factors.csv'))
  w = d.pivot_table(index='condition', columns='evidence', values='acc_tol1', sort=False) * 100
  fig, ax = plt.subplots(figsize=(3.4, 4.6))
  y = np.arange(len(w))[::-1]
  ax.barh(y + 0.2, w['run'], 0.4, color=C_GREY, label='first reader (runs)')
  ax.barh(y - 0.2, w['final'], 0.4, color=C_GEO, label='final reader')
  ax.set_yticks(y); ax.set_yticklabels(w.index, fontsize=6.5)
  ax.set_xlabel('top-1 accuracy on SynClock (%)'); ax.legend(fontsize=7, frameon=False, loc='lower right')
  save(fig, out, 'fig_factors')


def fig_strata(out, final_run):
  s = pd.read_csv(os.path.join(R, final_run, 'analysis', 'strata.csv'))
  tilt = s[s['factor'].str.startswith('ellipse minor')]
  ct = s[(s['factor'] == 'TickTockVQA clock_type') & (~s['value'].str.contains('not in')) & (s['n'] >= 100)]
  fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.9), gridspec_kw={'width_ratios': [1, 1.3]})
  axs[0].bar(tilt['value'], 100 * tilt['acc_tol1'], color=C_GEO)
  axs[0].set_xlabel('rim axis ratio'); axs[0].set_ylabel('accuracy (%)')
  axs[0].tick_params(axis='x', labelsize=6.5)
  ct = ct.sort_values('acc_tol1')
  axs[1].barh(ct['value'].str.replace(' clocks', ''), 100 * ct['acc_tol1'], color=C_GEO)
  axs[1].tick_params(axis='y', labelsize=6.5); axs[1].set_xlabel('accuracy (%)')
  fig.tight_layout()
  save(fig, out, 'fig_strata')


def fig_qualitative(out, final_run, names):
  d = pd.read_csv(os.path.join(R, final_run, 'predictions.csv'), keep_default_na=False)
  tiles = []
  for n in names:
    r = d[d['image_name'] == n]
    if r.empty:
      continue
    r = r.iloc[0]
    base = os.path.splitext(os.path.basename(r['warped_file']))[0]
    crop = cv2.imdecode(np.fromfile(os.path.join(R, final_run, 'crops', base + '.jpg'), np.uint8), 1)
    dbg = cv2.imdecode(np.fromfile(os.path.join(R, final_run, 'debug', base + '.jpg'), np.uint8), 1)
    dial = dbg[:320, :320]
    tiles.append((cv2.cvtColor(cv2.resize(crop, (320, 320)), cv2.COLOR_BGR2RGB), cv2.cvtColor(dial, cv2.COLOR_BGR2RGB),
                  '{}  true {}  read {}'.format(n.replace('.png', '').replace('.jpg', '')[:28], r['actual_time'], r['predicted_time'])))
  if not tiles:
    return
  cols = 2
  rows = (len(tiles) + cols - 1) // cols
  fig, axs = plt.subplots(rows, cols * 2, figsize=(7.0, 1.75 * rows))
  axs = np.atleast_2d(axs)
  for k in range(rows * cols):
    a1, a2 = axs[k // cols, 2 * (k % cols)], axs[k // cols, 2 * (k % cols) + 1]
    a1.axis('off'); a2.axis('off')
    if k < len(tiles):
      c, g, t = tiles[k]
      a1.imshow(c); a2.imshow(g)
      a1.set_title(t, fontsize=6.5, loc='left')
  fig.tight_layout(pad=0.3)
  save(fig, out, 'fig_qualitative')


def fig_pipeline(out, final_run, name):
  import sys
  sys.path.insert(0, '.')
  from data import crop_with_context
  from eval_export import imread_unicode, load_annotations, lookup_key
  from clockread import ellipse, rectify, polar, hands
  from clockread.reader import read_dial
  from clockread.timeutil import to_min, fmt
  d = pd.read_csv(os.path.join(R, final_run, 'predictions.csv'), keep_default_na=False)
  r = d[d['image_name'] == name].iloc[0]
  hit = load_annotations('../data')[lookup_key(name)]
  img = cv2.cvtColor(imread_unicode(r['image_path']), cv2.COLOR_BGR2RGB)
  crop = crop_with_context(img, ast.literal_eval(hit[1]['bbox_det']))
  ell = ellipse.fit_dial_ellipse(crop)
  dial, hub0, Rr, _ = ellipse.ellipse_rectify(crop, ell, size=448)
  hub = rectify.refine_hub(dial, hub0, Rr)
  res = read_dial(dial, hub, Rr, evidence='wedge', wedge_deg=15, pivot_iters=3, orient=True)
  t = to_min(r['actual_time'])
  fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.95), gridspec_kw={'width_ratios': [1, 1, 1.6, 1.6]})
  c2 = crop.copy()
  (cx, cy), (A, B), ang = ell['center'], ell['axes'], ell['angle_deg']
  cv2.ellipse(c2, ((float(cx), float(cy)), (float(A), float(B)), float(ang)), (255, 200, 0), max(2, crop.shape[0] // 150))
  axs[0].imshow(c2); axs[0].set_title('(a) crop + rim ellipse', fontsize=7.5)
  dd = dial.copy()
  hh = res['hub']; rot = res['rotation']
  for c in res['cands']:
    a = np.deg2rad(c['theta'] + rot)
    cv2.line(dd, tuple(int(v) for v in hh), (int(hh[0] + Rr * np.sin(a)), int(hh[1] - Rr * np.cos(a))), (150, 150, 150), 2)
  o = res['result']
  for th, L, col, w in [(o['theta_hour'], 0.5, (220, 30, 30), 7), (o['theta_minute'], 0.85, (30, 80, 230), 5)]:
    a = np.deg2rad(th + rot)
    cv2.line(dd, tuple(int(v) for v in hh), (int(hh[0] + L * Rr * np.sin(a)), int(hh[1] - L * Rr * np.cos(a))), col, w)
  cv2.circle(dd, tuple(int(v) for v in hh), 6, (255, 200, 0), -1)
  axs[1].imshow(dd); axs[1].set_title('(b) rectified, hub, hands', fontsize=7.5)
  P = res['P']
  axs[2].imshow(P, aspect='auto', cmap='gray_r', extent=[0, 360, 1, 0], vmin=0, vmax=1)
  for v in (0.12, 0.45):
    axs[2].axhline(v, color=C_GEO, lw=0.8, ls='--')
  axs[2].set_xlabel('direction (deg from 12)'); axs[2].set_ylabel('r / R')
  axs[2].set_title('(c) thick-ray polar image', fontsize=7.5)
  ex = res['info']['ex_in']
  th = np.arange(len(ex)) * 360. / len(ex)
  axs[3].plot(th, ex, color='k', lw=0.8)
  axs[3].axvline(t / 2. % 360 + rot, color=C_ALT, lw=1, ls=':')
  axs[3].axvline((t % 60) * 6. + rot, color=C_ALT, lw=1, ls=':')
  axs[3].axvline(o['theta_hour'] + rot, color='#dc1e1e', lw=1.2)
  axs[3].axvline(o['theta_minute'] + rot, color='#1e50e6', lw=1.2)
  axs[3].set_xlabel('direction (deg)'); axs[3].set_yticks([])
  axs[3].set_title('(d) pie-slice excess: read {} (true {})'.format(fmt(o['t']), fmt(t)), fontsize=7.5)
  for a in axs[:2]:
    a.axis('off')
  fig.tight_layout(pad=0.3)
  save(fig, out, 'fig_pipeline')


def fig_label_noise(out):
  from data import crop_with_context
  img = cv2.cvtColor(cv2.imread('../data/coco/trainval_images/000000014412.jpg'), cv2.COLOR_BGR2RGB)
  bb = ast.literal_eval(pd.read_csv('../data/coco_final.csv').set_index('file_name').loc['000000014412.jpg', 'bbox_det'])
  c = crop_with_context(img, bb)
  fig, ax = plt.subplots(figsize=(1.7, 1.9))
  ax.imshow(c); ax.axis('off')
  ax.set_title('base label 6:06\nTickTockVQA 6:26\nmodel 6:25', fontsize=7)
  save(fig, out, 'fig_label_noise')


def main(args):
  os.makedirs(args.out, exist_ok=True)
  for f in [fig_ticktock, fig_taxonomy, fig_sensitivity, fig_wedge, fig_factors, fig_label_noise]:
    try:
      f(args.out)
    except Exception as e:
      print('skipped', f.__name__, e)
  for f, extra in [(fig_ablation, ()), (fig_strata, ()),
                   (fig_qualitative, (args.qual,)), (fig_pipeline, (args.example,))]:
    try:
      f(args.out, args.final_run, *extra)
    except Exception as e:
      print('skipped', f.__name__, e)


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--out', type=str, default='../report/figures')
  parser.add_argument('--final_run', type=str, default='geometric')
  parser.add_argument('--example', type=str, default='3ae229f065cd207d.jpg')
  parser.add_argument('--qual', nargs='+', default=["My Night at Maud's 11.44 a.m.png",
                                                     "I'm All Right Jack 7.29 a.m. 1.png",
                                                     'Creepshow 10.25 p.m.png', 'Miracle on 34th Street 11.59 a.m.png',
                                                     'Fox and His Friends 5.36 p.m.png', 'Army of Shadows 5.30 p.m.png'])
  main(parser.parse_args())
