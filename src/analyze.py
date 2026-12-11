"""Error analysis of a predictions.csv written by eval_export.py.

Run from inside src/:
    python analyze.py                                   # ../results/full+++/predictions.csv
    python analyze.py --pred ../results_legacy/full+++/predictions.csv --buffer 3

Writes to <predictions folder>/analysis/:
    per_image.csv                every image + minute values, transformed truths, error_type
    accuracy_summary.csv         per-dataset accuracy (paper +-1 criterion, buffer, top-3, hour, minute, AP50)
    error_types_by_dataset.csv   pivot: error_type x dataset (counts), plus *_pct.csv
    error_types_by_iou50.csv     pivot: error_type x detector hit (COCO / OpenImages only)
    error_histogram.csv          distribution of circular error in minutes
    invert_table.csv             0..719 -> mirrored / upside-down / vertical-flip / rotated / hands-swapped
    examples/<error_type>.csv    full list per error type
    gallery.html                 open in a browser: input crop + STN-warped image per example

Error types (first match wins, in this order; every match is listed in `also_matches`).
All times are minutes on a 12-hour dial (0..719), errors are circular; B = --buffer (default 3):
    Correct              error <= 1 (paper criterion)
    Near miss            error <= B
    Hour off by one      prediction within B of truth +-60 min (minute right, hour hand misread by one)
    Mirrored             within B of 720 - t                (left-right flip)
    Upside down          within B of t + 390                (rotated 180 deg: hour +6, minute +30)
    Vertical flip        within B of 390 - t                (top-bottom flip)
    Rotated 90 CW        within B of t + 195                (dial rotated 90 deg clockwise: hour +3, minute +15)
    Rotated 90 CCW       within B of t - 195
    Hands swapped        within B of the time read with hour/minute hands exchanged
    Hour wrong (other)   minute within B, hour off by 2..6
    Minute wrong         hour digit right, minute off by more than B
    Other                anything else
"""
import os
import html
import random
from argparse import ArgumentParser
from urllib.parse import quote

import numpy as np
import pandas as pd

CATEGORIES = ['Correct', 'Near miss', 'Hour off by one', 'Mirrored', 'Upside down', 'Vertical flip',
              'Rotated 90 CW', 'Rotated 90 CCW', 'Hands swapped', 'Hour wrong (other)', 'Minute wrong', 'Other']
DATASETS = ['COCO', 'OpenImages', 'ClockMovies']
PAPER_COUNTS = {'COCO': 1911, 'OpenImages': 1317, 'ClockMovies': 1244}


def to_min(s):
  """'H:MM' (12 shown for hour 0) -> minutes 0..719; '' -> None."""
  if not isinstance(s, str) or ':' not in s:
    return None
  h, m = s.split(':')
  return (int(h) % 12) * 60 + int(m)


def fmt(m):
  m = int(round(m)) % 720
  h = m // 60
  return '{}:{:02d}'.format(12 if h == 0 else h, m % 60)


def circ(a, period=720):
  a = a % period
  return min(a, period - a)


def mirrored(t): return (720 - t) % 720
def upside_down(t): return (t + 390) % 720
def vertical_flip(t): return (390 - t) % 720
def rot_cw(t): return (t + 195) % 720
def rot_ccw(t): return (t - 195) % 720


def hands_swapped(t):
  """Time read when the hour hand is taken as the minute hand and vice versa.
  Minute hand at minute m points at hour m/5; hour hand at time t points at minute t/12."""
  minute = t % 60
  return (int(minute // 5) * 60 + t / 12.) % 720


def swapped_err(p, t):
  # Also try rounding the hour (the hour digit is ambiguous near a boundary).
  minute = t % 60
  alt = (int(round(minute / 5.)) % 12 * 60 + t / 12.) % 720
  return min(circ(p - hands_swapped(t)), circ(p - alt))


def classify(p, t, B):
  """Return (error_type, [all matching types])."""
  e = circ(p - t)
  checks = [
      ('Correct', e <= 1),
      ('Near miss', e <= B),
      ('Hour off by one', min(circ(p - t - 60), circ(p - t + 60)) <= B),
      ('Mirrored', circ(p - mirrored(t)) <= B),
      ('Upside down', circ(p - upside_down(t)) <= B),
      ('Vertical flip', circ(p - vertical_flip(t)) <= B),
      ('Rotated 90 CW', circ(p - rot_cw(t)) <= B),
      ('Rotated 90 CCW', circ(p - rot_ccw(t)) <= B),
      ('Hands swapped', swapped_err(p, t) <= B),
      ('Hour wrong (other)', any(circ(p - t - 60 * k) <= B for k in range(2, 11))),
      ('Minute wrong', p // 60 == t // 60 and e > B),
  ]
  matches = [name for name, ok in checks if ok]
  if not matches:
    return 'Other', []
  return matches[0], matches


def build_per_image(df, B):
  df = df.copy()
  df['pred_min'] = df['predicted_time'].map(to_min)
  df['actual_min'] = df['actual_time'].map(to_min)
  labeled = df['actual_min'].notna()
  t = df['actual_min']
  for col, f in [('mirrored_min', mirrored), ('upside_down_min', upside_down),
                 ('vertical_flip_min', vertical_flip), ('rot90cw_min', rot_cw),
                 ('rot90ccw_min', rot_ccw), ('hands_swapped_min', hands_swapped)]:
    df[col] = [int(round(f(int(x)))) % 720 if pd.notna(x) else '' for x in t]
  types, also, top3 = [], [], []
  for _, r in df.iterrows():
    if pd.isna(r['actual_min']):
      types.append(r['dataset'] if r['dataset'] in ('Unlabeled', 'Unreadable') else 'Unlabeled')
      also.append('')
      top3.append('')
      continue
    p, tt = int(r['pred_min']), int(r['actual_min'])
    et, m = classify(p, tt, B)
    types.append(et)
    also.append('; '.join(x for x in m if x != et))
    cands = [to_min(s.strip()) for s in str(r['top3_predictions']).split(';')]
    top3.append(int(any(c is not None and circ(c - tt) <= 1 for c in cands)))
  df['error_min'] = [int(circ(p - a)) if pd.notna(a) else '' for p, a in zip(df['pred_min'], df['actual_min'])]
  df['error_type'] = types
  df['also_matches'] = also
  df['correct_in_top3'] = top3
  df['pred_min'] = df['pred_min'].map(lambda x: '' if pd.isna(x) else int(x))
  df['actual_min'] = df['actual_min'].map(lambda x: '' if pd.isna(x) else int(x))
  return df, labeled


def accuracy_summary(df, B):
  rows = []
  for ds in DATASETS:
    d = df[df['dataset'] == ds]
    if len(d) == 0:
      continue
    p = d['pred_min'].astype(int)
    t = d['actual_min'].astype(int)
    err = d['error_min'].astype(int)
    top1 = int((err <= 1).sum())
    row = {
        'dataset': ds, 'images': len(d),
        'top1_pm1': top1 / len(d),
        'top1_pm1_paper_count': top1 / PAPER_COUNTS[ds],
        'top1_within_buffer_{}'.format(B): (err <= B).mean(),
        'top3_pm1': d['correct_in_top3'].astype(int).mean(),
        'hour_acc': ((p // 60) == (t // 60)).mean(),
        'minute_acc_pm1': np.mean([circ(a - b, 60) <= 1 for a, b in zip(p % 60, t % 60)]),
        'mean_error_min': err.mean(), 'median_error_min': err.median(),
    }
    iou = d['detector_iou50'].astype(str)
    if (iou != '').any():
      hit = d[iou.isin(['1', '1.0'])]
      row['detector_iou50_rate'] = len(hit) / len(d)
      row['top1_pm1_on_iou50_hits'] = (hit['error_min'].astype(int) <= 1).mean() if len(hit) else np.nan
    rows.append(row)
  return pd.DataFrame(rows)


def write_gallery(df, out_dir, warped_root, shown_by_type):
  order = CATEGORIES + ['Unlabeled', 'Unreadable']
  present = [c for c in order if (df['error_type'] == c).any()]
  css = """
  body{font-family:system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
  header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:2}
  header a{margin-right:12px;text-decoration:none;color:#1a5fb4;font-size:14px;white-space:nowrap}
  h2{margin:24px 16px 4px} p.desc{margin:0 16px 8px;color:#555;font-size:14px}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px;padding:0 16px}
  .card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:8px;font-size:12px}
  .imgs{display:flex;gap:4px} .imgs figure{margin:0;flex:1;text-align:center}
  .imgs img{width:100%;aspect-ratio:1;object-fit:cover;background:#eee;border-radius:3px}
  figcaption{color:#777;font-size:11px} .name{font-weight:600;word-break:break-all}
  .bad{color:#b3261e;font-weight:600} .ok{color:#1b7f3b;font-weight:600}
  select{margin-left:12px}
  """
  js = """
  function filt(v){document.querySelectorAll('.card').forEach(c=>{c.style.display=(v==='all'||c.dataset.ds===v)?'':'none'})}
  """
  parts = ['<!doctype html><html><head><meta charset="utf-8"><title>Clock reading error gallery</title>',
           '<style>{}</style><script>{}</script></head><body><header>'.format(css, js)]
  for c in present:
    parts.append('<a href="#{}">{} ({})</a>'.format(quote(c), html.escape(c), int((df['error_type'] == c).sum())))
  parts.append('<select onchange="filt(this.value)"><option value="all">all datasets</option>')
  for ds in DATASETS + ['Unlabeled']:
    parts.append('<option value="{0}">{0}</option>'.format(ds))
  parts.append('</select></header>')

  for c in present:
    sub = df[df['error_type'] == c]
    idx = list(sub.index)
    shown = shown_by_type[c]
    parts.append('<h2 id="{}">{}</h2><p class="desc">{} images, showing {}. Full list: examples/{}.csv</p><div class="grid">'.format(
        quote(c), html.escape(c), len(idx), len(shown), html.escape(file_safe(c))))
    for i in shown:
      r = df.loc[i]
      warped = rel_url(os.path.join(warped_root, r['warped_file']), out_dir)
      crop = r.get('crop_file', '')
      crop_html = '<figure><img loading="lazy" src="{}"><figcaption>input crop</figcaption></figure>'.format(
          rel_url(os.path.join(out_dir, crop), out_dir)) if crop else ''
      err = r['error_min']
      cls = 'ok' if err != '' and int(err) <= 1 else 'bad'
      parts.append(
          '<div class="card" data-ds="{ds}"><div class="imgs">{crop}<figure><img loading="lazy" src="{w}">'
          '<figcaption>STN-warped (model input)</figcaption></figure></div>'
          '<div class="name">{name}</div><div>{ds} &middot; actual <b>{a}</b> &middot; predicted <span class="{cls}">{p}</span>'
          ' &middot; error {e} min</div><div>top-3: {t3}</div>{also}{iou}</div>'.format(
              ds=html.escape(str(r['dataset'])), crop=crop_html, w=warped, name=html.escape(str(r['image_name'])),
              a=html.escape(str(r['actual_time']) or '?'), p=html.escape(str(r['predicted_time'])), cls=cls,
              e=html.escape(str(err) or '-'), t3=html.escape(str(r['top3_predictions'])),
              also='<div>also matches: {}</div>'.format(html.escape(r['also_matches'])) if r['also_matches'] else '',
              iou='<div>detector IoU&ge;0.5: {}</div>'.format(r['detector_iou50']) if str(r['detector_iou50']) != '' else ''))
    parts.append('</div>')
  parts.append('</body></html>')
  with open(os.path.join(out_dir, 'gallery.html'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(parts))


def rel_url(path, start):
  return quote(os.path.relpath(path, start).replace(os.sep, '/'))


def file_safe(s):
  return ''.join(ch if ch.isalnum() or ch in ' -_()' else '_' for ch in s).strip()


def make_crops(df, rows, out_dir, anno_dir):
  """Save the 224x224 detector crop (what the STN sees) for the gallery examples."""
  import cv2
  import ast
  from data import crop_with_context
  from eval_export import load_annotations, lookup_key, imread_unicode, imwrite_unicode
  lookup = load_annotations(anno_dir)
  os.makedirs(os.path.join(out_dir, 'crops'), exist_ok=True)
  for i in rows:
    r = df.loc[i]
    name = os.path.splitext(os.path.basename(r['warped_file']))[0]
    rel = 'crops/{}.jpg'.format(name)
    dst = os.path.join(out_dir, rel)
    if not os.path.exists(dst):
      img = imread_unicode(r['image_path'])
      if img is None:
        continue
      hit = lookup.get(lookup_key(str(r['image_name'])))
      if hit is not None:
        crop = crop_with_context(img, ast.literal_eval(hit[1]['bbox_det']))
        if crop.shape[0] >= 2 and crop.shape[1] >= 2:
          img = crop
      ok, buf = cv2.imencode('.jpg', cv2.resize(img, (224, 224)), [cv2.IMWRITE_JPEG_QUALITY, 90])
      buf.tofile(dst)
    df.at[i, 'crop_file'] = rel


def main(args):
  pred_path = args.pred
  run_dir = os.path.dirname(pred_path)
  out_dir = args.out_dir or os.path.join(run_dir, 'analysis')
  os.makedirs(os.path.join(out_dir, 'examples'), exist_ok=True)

  df = pd.read_csv(pred_path, keep_default_na=False, dtype=str)
  df, labeled = build_per_image(df, args.buffer)
  df['crop_file'] = ''

  # choose gallery examples now so crops are only made for those
  shown_by_type = {}
  for c in df['error_type'].unique():
    idx = list(df.index[df['error_type'] == c])
    if args.max_examples > 0 and len(idx) > args.max_examples:
      idx = sorted(random.Random(args.seed).sample(idx, args.max_examples))
    shown_by_type[c] = idx
  if not args.no_crops:
    shown = [i for v in shown_by_type.values() for i in v]
    print('making {} input crops for the gallery ...'.format(len(shown)))
    make_crops(df, shown, out_dir, args.anno_dir)

  df.to_csv(os.path.join(out_dir, 'per_image.csv'), index=False)

  lab = df[labeled]
  acc = accuracy_summary(lab, args.buffer)
  acc.to_csv(os.path.join(out_dir, 'accuracy_summary.csv'), index=False, float_format='%.4f')

  piv = pd.crosstab(df['error_type'], df['dataset'], margins=True, margins_name='Total')
  order = [c for c in CATEGORIES + ['Unlabeled', 'Unreadable'] if c in piv.index] + ['Total']
  cols = [c for c in DATASETS + ['Unlabeled', 'Unreadable'] if c in piv.columns] + ['Total']
  piv = piv.loc[order, cols]
  piv.to_csv(os.path.join(out_dir, 'error_types_by_dataset.csv'))
  lab_piv = piv.drop(index=[x for x in ['Unlabeled', 'Unreadable', 'Total'] if x in piv.index],
                     columns=[x for x in ['Unlabeled', 'Unreadable'] if x in piv.columns])
  (lab_piv / lab_piv.sum(axis=0) * 100).round(2).to_csv(os.path.join(out_dir, 'error_types_by_dataset_pct.csv'))

  det = lab[lab['detector_iou50'] != '']
  if len(det):
    hit = det['detector_iou50'].map(lambda s: 'detector hit (IoU>=0.5)' if s in ('1', '1.0') else 'detector miss (IoU<0.5)')
    pd.crosstab(det['error_type'], [det['dataset'], hit]).to_csv(os.path.join(out_dir, 'error_types_by_iou50.csv'))

  bins = [-1, 0, 1, 3, 5, 10, 30, 60, 120, 360]
  labels = ['0', '1', '2-3', '4-5', '6-10', '11-30', '31-60', '61-120', '121-360']
  e = lab['error_min'].astype(int)
  pd.crosstab(pd.cut(e, bins=bins, labels=labels), lab['dataset']).to_csv(os.path.join(out_dir, 'error_histogram.csv'))

  t = np.arange(720)
  pd.DataFrame({
      'minutes': t, 'time': [fmt(x) for x in t],
      'mirrored_min': [mirrored(x) for x in t], 'mirrored_time': [fmt(mirrored(x)) for x in t],
      'upside_down_min': [upside_down(x) for x in t], 'upside_down_time': [fmt(upside_down(x)) for x in t],
      'vertical_flip_min': [vertical_flip(x) for x in t], 'vertical_flip_time': [fmt(vertical_flip(x)) for x in t],
      'rot90cw_min': [rot_cw(x) for x in t], 'rot90cw_time': [fmt(rot_cw(x)) for x in t],
      'rot90ccw_min': [rot_ccw(x) for x in t], 'rot90ccw_time': [fmt(rot_ccw(x)) for x in t],
      'hands_swapped_min': [int(hands_swapped(x)) for x in t], 'hands_swapped_time': [fmt(int(hands_swapped(x))) for x in t],
  }).to_csv(os.path.join(out_dir, 'invert_table.csv'), index=False)

  for c, sub in df.groupby('error_type'):
    sub.to_csv(os.path.join(out_dir, 'examples', file_safe(c) + '.csv'), index=False)

  write_gallery(df, out_dir, run_dir, shown_by_type)

  pd.set_option('display.width', 200)
  print('\n=== Accuracy (buffer {} min) ==='.format(args.buffer))
  print(acc.to_string(index=False, float_format=lambda x: '{:.4f}'.format(x)))
  print('\n=== Error types by dataset ===')
  print(piv.to_string())
  print('\nwrote', out_dir)
  print('open', os.path.abspath(os.path.join(out_dir, 'gallery.html')))


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--pred', type=str, default='../results/full+++/predictions.csv')
  parser.add_argument('--anno_dir', type=str, default='../data')
  parser.add_argument('--out_dir', type=str, default='', help='default: <pred folder>/analysis')
  parser.add_argument('--buffer', type=int, default=3, help='minutes of slack for near-miss / transform matches')
  parser.add_argument('--max_examples', type=int, default=60, help='gallery examples per error type (0 = all)')
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--no_crops', action='store_true', help='skip making input-crop thumbnails')
  main(parser.parse_args())
