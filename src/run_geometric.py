"""Run the algorithmic (geometric) reader on the real benchmarks (experiments E5 real / E6).

Run from inside src/ after `python eval_export.py --save_outputs` (the STN homographies are reused):
    python run_geometric.py                         # all labelled images, STN rectification
    python run_geometric.py --rectify none          # ablation: no rectification
    python run_geometric.py --limit 300 --debug_all

Pipeline per image: detector crop (CSV box, 20% context) -> rectification (STN homography at
native resolution | none) -> rim radius and hub refinement -> thick-ray polar scan -> hand candidates
-> consistency decoding. The learned 720-way classifier is never used.

Writes <out_dir>/predictions.csv in the eval_export schema (so analyze.py / compare_runs.py work),
with extra columns, and debug figures to <out_dir>/debug/ (warped_file points at them, so the
analyze.py gallery shows the debug figure for every example).
"""
import ast
import os
import time
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from clockread import rectify, ellipse
from clockread.reader import read_dial, draw_debug
from clockread.timeutil import fmt, circ, to_min
from clockread.metrics import metrics_table

SIZE = 448


def rectification_hypotheses(img, crop, bbox, Minv, args):
  """Candidate dial models, in the order of the 'first' policy:
  ellipse (rim fitted in the crop), box (ellipse inscribed in the detector box), stn (base-model
  homography), raw (crop as-is, dial assumed centred and filling the detector box).
  With --select quality every hypothesis is read and the one giving the strongest, most consistent
  hand evidence (reader 'quality') wins; this guards against bad fits such as an inner ring taken
  for the rim (over-cropping) or a bezel taken for the dial."""
  hyps = []
  ells = ellipse.fit_dial_ellipses(crop, k=args.get('n_ellipses', 1)) if args['rectify'] in ('ellipse',) else []
  for k, ell in enumerate(ells):
    d, h, R, _ = ellipse.ellipse_rectify(crop, ell, size=SIZE)
    hyps.append(('ellipse' if k == 0 else 'ellipse{}'.format(k + 1), d, h, R, ell))
  if bbox is not None and args['fallback'] == 'box':
    b = ellipse.box_ellipse(ellipse.crop_box_in_crop(img.shape, bbox))
    d, h, R, _ = ellipse.ellipse_rectify(crop, b, size=SIZE)
    hyps.append(('box', d, h, R, b))
  if Minv is not None and not args.get('no_stn') and (args['rectify'] == 'stn' or args['select'] != 'first' or not hyps):
    d = rectify.stn_rectify(crop, Minv, SIZE)
    c = np.array([SIZE / 2., SIZE / 2.])
    hyps.append(('stn', d, c, rectify.estimate_radius(d, c, rectify.CANON_RADIUS * SIZE / 2.), None))
  if args['select'] != 'first' or not hyps:
    d = cv2.resize(crop, (SIZE, SIZE))
    hyps.append(('raw', d, np.array([SIZE / 2., SIZE / 2.]), 0.7 * SIZE / 2., None))
  if args['rectify'] == 'stn':   # STN first when explicitly requested
    hyps.sort(key=lambda x: x[0] != 'stn')
  return hyps


def process(task):
  i, row, bbox, Minv, args = task
  from data import crop_with_context
  from eval_export import imread_unicode
  out = {'idx': i}
  img = imread_unicode(row['image_path'])
  if img is None:
    out['note'] = 'unreadable'
    return out
  img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
  crop = crop_with_context(img, bbox) if bbox is not None else img
  if crop.shape[0] < 2 or crop.shape[1] < 2:
    crop = img
  out['crop_px'] = int(min(crop.shape[:2]))
  hyps = rectification_hypotheses(img, crop, bbox, Minv, args)
  if args['select'] == 'first':
    hyps = hyps[:1]
  readings = []
  widths = args.get('wedge_list') or [args['wedge_deg']]
  for name, dial, hub0, R, ell in hyps:
    hub_h = rectify.refine_hub(dial, hub0, R, search=args['hub_search']) if args['refine_hub'] else hub0
    for wd in widths:
      r_h = read_dial(dial, hub_h, R, evidence=args['evidence'], wedge_deg=wd, field=args.get('field', 'global'),
                      pivot_iters=args['pivot_iters'], orient=args['orient'], angle_mode=args['angle_mode'])
      out['q_' + name] = max(out.get('q_' + name, -1e9), round(r_h['quality'], 2))
      res_h = r_h['result']
      if res_h is not None:   # every hypothesis' reading, for offline selection-rule studies
        ch, cm = r_h['cands'][res_h['hour_idx']], r_h['cands'][res_h['minute_idx']]
        out.setdefault('hyp_log', []).append(
            '{}|{:g}|{}|{:.2f}|{:.2f}|{:.2f}|{:.2f}|{:.2f}|{:d}|{:.3f}|{:.3f}'.format(
                name, wd, int(res_h['t']), ch.get('pnr', 0.), cm.get('pnr', 0.), res_h['residual_deg'],
                r_h['rot_conf'], r_h['quality'], int(res_h['ambiguous']), ch.get('longness', 0.), cm.get('longness', 0.)))
      readings.append((r_h['quality'], name, dial, hub0, hub_h, R, ell, r_h, wd))
  # selection: max reading quality, or consensus (the time most hypotheses agree on within +-2 min,
  # ties broken by quality). Consensus needs no learned parameters.
  valid = [x for x in readings if x[7]['result'] is not None]
  has_reading = bool(valid)
  valid = valid or readings
  if args['select'] == 'consensus' and has_reading and len(valid) > 1:
    ts = np.array([x[7]['result']['t'] for x in valid], float)
    d = np.abs(ts[:, None] - ts[None, :]) % 720
    support = (np.minimum(d, 720 - d) <= 2).sum(1) - 1
    k = int(np.argmax(support + 1e-3 * np.array([x[0] for x in valid])))
    out['consensus_support'] = int(support[k])
    best = valid[k]
  else:
    best = max(valid, key=lambda x: x[0])
  _, name, dial, hub0, hub, R, ell, r, out['wedge_used'] = best
  out['dial_model'] = name
  out['n_hypotheses'] = len(hyps)
  out['ellipse_ok'] = int(name.startswith('ellipse'))
  if ell is not None and (name.startswith('ellipse') or name == 'box'):
    out['ellipse_ratio'] = round(ell['ratio'], 3)
    out['ellipse_support'] = round(ell['support'], 3)
  out['dial_found'] = int(name.startswith('ellipse') or name == 'box')
  out['rotation'] = round(r['rotation'], 2)
  out['rot_conf'] = round(r['rot_conf'], 2)
  out['hub_moves'] = r['hub_moves']
  res = r['result']
  gray = cv2.cvtColor(dial, cv2.COLOR_RGB2GRAY)
  out['sharpness'] = float(cv2.Laplacian(cv2.resize(gray, (224, 224)), cv2.CV_64F).var())
  out['radius_frac'] = R / (SIZE / 2.)
  out['hub_shift'] = float(np.hypot(*(hub - hub0)) / R)
  out['n_cands'] = len(r['cands'])
  # hand-evidence profiles for consistency re-ranking (run_consistency.py), 0.5 deg bins
  P = r['P']
  rs = r['info']['r_start']
  out['ev_L'] = r['info']['L'].astype(np.float32)                      # hub-connected run length
  out['ev_C'] = P[rs:int(0.9 * P.shape[0])].mean(0).astype(np.float32)  # mean contrast along the ray
  # diagnostics: angular distance from the true hands to the nearest candidate
  gt_t = to_min(row['actual_time'])
  if gt_t is not None and r['cands']:
    th, tm = gt_t / 2. % 360, (gt_t % 60) * 6.
    out['cand_err_h'] = round(min(abs(((c['theta'] - th + 180) % 360) - 180) for c in r['cands']), 1)
    out['cand_err_m'] = round(min(abs(((c['theta'] - tm + 180) % 360) - 180) for c in r['cands']), 1)
  if gt_t is not None:
    out['true_theta_h'], out['true_theta_m'] = round(gt_t / 2. % 360, 2), round((gt_t % 60) * 6., 2)
  if res is not None:
    out['pred_theta_h'], out['pred_theta_m'] = round(res['theta_hour'], 2), round(res['theta_minute'], 2)
    if gt_t is not None:   # signed angle errors (pred - true, wrapped to [-180, 180))
      out['dtheta_h'] = round(((res['theta_hour'] - gt_t / 2. + 180) % 360) - 180, 2)
      out['dtheta_m'] = round(((res['theta_minute'] - (gt_t % 60) * 6. + 180) % 360) - 180, 2)
    out.update({'pred_min': res['t'], 'residual_deg': round(res['residual_deg'], 2),
                'ambiguous': int(res['ambiguous']), 'swap_margin': res['swap_margin']})
  if args['debug']:
    gt = to_min(row['actual_time'])
    fig = draw_debug(dial, r, gt=gt, size=320)
    ok, buf = cv2.imencode('.jpg', fig, [cv2.IMWRITE_JPEG_QUALITY, 85])
    buf.tofile(os.path.join(args['out_dir'], 'debug', row['_name'] + '.jpg'))
    th = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), (224, 224), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', th, [cv2.IMWRITE_JPEG_QUALITY, 85])
    buf.tofile(os.path.join(args['out_dir'], 'crops', row['_name'] + '.jpg'))
  return out


def main(args):
  from eval_export import load_annotations, lookup_key
  out_dir = args.out_dir
  os.makedirs(os.path.join(out_dir, 'debug'), exist_ok=True)
  os.makedirs(os.path.join(out_dir, 'crops'), exist_ok=True)
  base = pd.read_csv(os.path.join(args.base_run, 'predictions.csv'), keep_default_na=False, dtype=str)
  outputs = np.load(os.path.join(args.base_run, 'model_outputs.npz'))
  minv = dict(zip(outputs['warped_file'], outputs['Minv']))
  lookup = load_annotations(args.anno_dir)
  base = base[base['dataset'].isin(['COCO', 'OpenImages', 'ClockMovies'])].reset_index(drop=True)
  if args.limit:
    base = base.sample(n=min(args.limit, len(base)), random_state=0).reset_index(drop=True)

  tasks = []
  for i, row in base.iterrows():
    hit = lookup.get(lookup_key(row['image_name']))
    bbox = ast.literal_eval(hit[1]['bbox_det']) if hit else None
    row = row.to_dict()
    row['_name'] = os.path.splitext(os.path.basename(row['warped_file']))[0]
    tasks.append((i, row, bbox, minv.get(row['warped_file']),
                  {'rectify': args.rectify, 'refine_hub': not args.no_hub_refine, 'debug': True,
                   'out_dir': out_dir, 'dial': args.dial, 'hub_search': args.hub_search,
                   'evidence': args.evidence, 'wedge_deg': args.wedge_deg, 'fallback': args.fallback,
                   'pivot_iters': args.pivot_iters, 'orient': args.orient, 'select': args.select,
                   'angle_mode': args.angle_mode, 'no_stn': args.no_stn, 'n_ellipses': args.n_ellipses,
                   'wedge_list': args.wedge_list, 'field': args.field}))

  t0 = time.time()
  results = {}
  with ProcessPoolExecutor(max_workers=args.workers) as ex:
    for n, res in enumerate(ex.map(process, tasks, chunksize=8)):
      results[res['idx']] = res
      if n % 250 == 0:
        print('{}/{}  {:.0f}s'.format(n, len(tasks), time.time() - t0), flush=True)

  rows = []
  for i, row in base.iterrows():
    res = results.get(i, {})
    t = to_min(row['actual_time'])
    p = res.get('pred_min')
    r = {k: row[k] for k in ['dataset', 'image_name', 'image_path', 'actual_time', 'detector_iou50']}
    r['predicted_time'] = fmt(p) if p is not None else ''
    if p is not None and t is not None:
      e = int(circ(p - t))
      r['error_minutes'], r['correct'] = e, int(e <= 1)
    else:
      r['error_minutes'], r['correct'] = '', 0 if t is not None else ''
    r['top3_predictions'] = r['predicted_time']
    r['warped_file'] = 'debug/{}.jpg'.format(os.path.splitext(os.path.basename(row['warped_file']))[0])
    r['note'] = res.get('note', '' if p is not None else 'no hands found')
    r['hyp_log'] = ';'.join(res.get('hyp_log', []))
    for k in ['consensus_support', 'wedge_used', 'n_hypotheses', 'q_ellipse', 'q_box', 'q_stn', 'q_raw', 'dial_model', 'rotation', 'rot_conf', 'hub_moves', 'true_theta_h', 'true_theta_m', 'pred_theta_h', 'pred_theta_m', 'dtheta_h', 'dtheta_m', 'ellipse_ok', 'ellipse_ratio', 'ellipse_support', 'cand_err_h', 'cand_err_m', 'dial_found', 'crop_px', 'sharpness', 'radius_frac', 'hub_shift', 'n_cands', 'residual_deg', 'ambiguous', 'swap_margin']:
      r[k] = res.get(k, '')
    rows.append(r)
  df = pd.DataFrame(rows)
  ev_keys = [row['warped_file'] for _, row in base.iterrows()]
  zero = np.zeros(720, np.float32)
  np.savez_compressed(os.path.join(out_dir, 'evidence.npz'), warped_file=np.array(ev_keys),
                      L=np.stack([results.get(i, {}).get('ev_L', zero) for i in range(len(base))]),
                      C=np.stack([results.get(i, {}).get('ev_C', zero) for i in range(len(base))]))
  cols = ['dataset', 'image_name', 'image_path', 'predicted_time', 'actual_time', 'error_minutes', 'correct',
          'top3_predictions', 'detector_iou50', 'warped_file', 'note', 'hyp_log', 'consensus_support', 'wedge_used', 'n_hypotheses', 'q_ellipse', 'q_box', 'q_stn', 'q_raw', 'dial_model', 'rotation', 'rot_conf', 'hub_moves', 'true_theta_h', 'true_theta_m', 'pred_theta_h', 'pred_theta_m', 'dtheta_h', 'dtheta_m', 'ellipse_ok', 'ellipse_ratio', 'ellipse_support', 'cand_err_h', 'cand_err_m', 'dial_found', 'crop_px', 'sharpness', 'radius_frac',
          'hub_shift', 'n_cands', 'residual_deg', 'ambiguous', 'swap_margin']
  df[cols].to_csv(os.path.join(out_dir, 'predictions.csv'), index=False)

  df['pred_min'] = df['predicted_time'].map(to_min).astype(float).fillna(-1000)
  df['actual_min'] = df['actual_time'].map(to_min).astype(float)
  tab = metrics_table(df)
  tab.to_csv(os.path.join(out_dir, 'metrics.csv'), index=False)
  print(tab[['dataset', 'n', 'acc_tol1', 'acc_tol2', 'swapeq_tol1', 'hour_acc', 'minute_acc_tol1', 'mae_min']]
        .to_string(index=False, float_format=lambda x: '{:.3f}'.format(x)))
  print('time {:.0f}s, wrote {}'.format(time.time() - t0, out_dir))


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--base_run', type=str, default='../results/full+++')
  parser.add_argument('--anno_dir', type=str, default='../data')
  parser.add_argument('--out_dir', type=str, default='../results/geometric')
  parser.add_argument('--rectify', choices=['stn', 'ellipse', 'stn_ellipse', 'none'], default='ellipse',
                      help='stn: base STN homography; ellipse: dial ellipse fit in the crop (STN fallback); '
                           'stn_ellipse: STN then ellipse fit in its output; none')
  parser.add_argument('--no_hub_refine', action='store_true')
  parser.add_argument('--evidence', choices=['run', 'wedge', 'hybrid'], default='wedge',
                      help='hand evidence: hub-connected runs or pie-slice (wedge) contrast')
  parser.add_argument('--wedge_deg', type=float, default=15.0, help='pie-slice width (15 = best on COCO)')
  parser.add_argument('--fallback', choices=['box', 'stn'], default='box',
                      help='when no dial ellipse is found: ellipse inscribed in the detector box, or the STN')
  parser.add_argument('--pivot_iters', type=int, default=3, help='hub re-estimation from hand-line intersections')
  parser.add_argument('--select', choices=['first', 'quality', 'consensus'], default='consensus',
                      help='first: ellipse > box > STN only; quality: read every hypothesis, keep the highest '
                           'quality; consensus: keep the time most hypotheses agree on (default)')
  parser.add_argument('--field', choices=['global', 'tophat'], default='global',
                      help='hand-evidence field: Lab distance to the dial colour, or local top/black-hat contrast')
  parser.add_argument('--n_ellipses', type=int, default=1, help='dial-ellipse hypotheses (bezel / inner face)')
  parser.add_argument('--wedge_list', type=float, nargs='*', default=[10.0, 15.0, 20.0],
                      help='read with several pie-slice widths and keep the best quality (default: --wedge_deg only)')
  parser.add_argument('--no_stn', action='store_true',
                      help='classical-only reader: no STN (learned) rectification hypothesis')
  parser.add_argument('--angle_mode', choices=['centroid', 'cluster'], default='centroid',
                      help='hand angle: contrast centroid, or middle of the directional cluster (ornate hands)')
  parser.add_argument('--no_orient', dest='orient', action='store_false',
                      help='disable dial-rotation correction from 12/60-fold symmetry')
  parser.add_argument('--dial', choices=['hough', 'canonical', 'lines'], default='canonical',
                      help='dial centre/radius: Hough circle in the rectified image, or the STN canonical frame')
  parser.add_argument('--hub_search', type=float, default=0.12, help='hub search half-window, fraction of radius')
  parser.add_argument('--limit', type=int, default=0, help='random subset size (0 = all)')
  parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
  main(parser.parse_args())
