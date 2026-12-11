"""Run the pretrained STN + classifier over every evaluation image and export
a per-image predictions CSV plus the STN-warped 224x224 image the classifier reads.

Run from inside src/:  python eval_export.py [--save_crops]

Differences from a plain os.listdir() approach, needed for this data layout:
  * --dir is searched recursively; folder names in --exclude are skipped
    (default: demo, cropped_images, i.e. the pre-cropped copies of the Clock Movies frames).
  * File names extracted on Windows from the authors' zips are mojibake
    (UTF-8 bytes read as CP437, e.g. '8┬╜' for '8½') and have Windows-forbidden
    characters such as '"' replaced by '_'. Names are decoded before the CSV lookup;
    files on disk are left untouched.
  * cv2.imread/imwrite cannot open non-ASCII paths on Windows, so images are read via
    np.fromfile + cv2.imdecode and written via cv2.imencode + tofile (identical pixels).
"""
import os
import re
import ast
import csv
import unicodedata
from argparse import ArgumentParser
from collections import defaultdict

import cv2
import einops
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from natsort import natsorted

from data import crop_with_context, get_iou
from utils import warp

ANNOTATIONS = [('COCO', 'coco_final.csv'),
               ('OpenImages', 'openimg_final.csv'),
               ('ClockMovies', 'movies_final.csv')]
PAPER_COUNTS = {'COCO': 1911, 'OpenImages': 1317, 'ClockMovies': 1244}  # utils.print_eval_log
IMG_EXTS = ('.jpg', '.jpeg', '.png')
COLUMNS = ['dataset', 'image_name', 'image_path', 'predicted_time', 'actual_time', 'error_minutes',
           'correct', 'top3_predictions', 'detector_iou50', 'warped_file', 'note']


def decode_name(name):
  """Undo CP437 mojibake from zip extraction and normalise to NFC."""
  try:
    name = name.encode('cp437').decode('utf-8')
  except (UnicodeEncodeError, UnicodeDecodeError):
    pass
  return unicodedata.normalize('NFC', name)


def lookup_key(name):
  """Key that matches a CSV file_name to its on-disk (Windows-safe) form."""
  return re.sub(r'[\\/:*?"<>|]', '_', unicodedata.normalize('NFC', name))


def load_annotations(anno_dir):
  lookup = {}
  for dataset, fn in ANNOTATIONS:
    df = pd.read_csv(os.path.join(anno_dir, fn), keep_default_na=False)
    for row in df.to_dict('records'):
      key = lookup_key(row['file_name'])
      assert key not in lookup, 'duplicate annotation file name: ' + row['file_name']
      lookup[key] = (dataset, row)
  return lookup


def find_images(root, exclude):
  paths = []
  for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = [d for d in dirnames if d != '__MACOSX' and d not in exclude]
    for f in filenames:
      if f.startswith('._') or not f.lower().endswith(IMG_EXTS):
        continue
      paths.append(os.path.join(dirpath, f))
  return natsorted(paths)


def imread_unicode(path):
  data = np.fromfile(path, dtype=np.uint8)
  if data.size == 0:
    return None
  return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
  ok, buf = cv2.imencode('.png', img)
  if not ok:
    raise IOError('could not encode ' + path)
  buf.tofile(path)


def to_bgr_uint8(t):
  img = einops.rearrange(t[0], 'c h w -> h w c').cpu().numpy()[:, :, ::-1] * 255
  return np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))


def fmt_time(m):
  m = int(m) % 720
  h = m // 60
  return '{}:{:02d}'.format(12 if h == 0 else h, m % 60)


def main(args):
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  print('device:', device)

  lookup = load_annotations(args.anno_dir)
  exclude = set(x for x in args.exclude.split(',') if x)
  paths = find_images(args.dir, exclude)

  # Duplicates: keep only the largest copy of an annotated file name (the full frame).
  groups = defaultdict(list)
  for p in paths:
    key = lookup_key(decode_name(os.path.basename(p)))
    if key in lookup:
      groups[key].append(p)
  skip = set()
  for key, ps in groups.items():
    if len(ps) > 1:
      keep = max(ps, key=os.path.getsize)
      skip.update(p for p in ps if p != keep)
  paths = [p for p in paths if p not in skip]
  print('{} images to process ({} duplicate copies skipped)'.format(len(paths), len(skip)))

  # MODEL
  model_stn = models.resnet50()
  model_stn.fc = nn.Linear(2048, 8)
  model = models.resnet50()
  model.fc = nn.Linear(2048, 720)
  model.load_state_dict(torch.load('../models/{}.pth'.format(args.verbose), map_location=device))
  model_stn.load_state_dict(torch.load('../models/{}_st.pth'.format(args.verbose), map_location=device))
  model_stn.to(device).eval()
  model.to(device).eval()

  out_dir = os.path.join(args.out_dir, args.verbose)
  os.makedirs(os.path.join(out_dir, 'warped'), exist_ok=True)
  if args.save_crops:
    os.makedirs(os.path.join(out_dir, 'crops'), exist_ok=True)

  rows = []
  saved = {'warped_file': [], 'probs': [], 'Minv': []}  # --save_outputs
  stats = defaultdict(lambda: [0, 0])  # dataset -> [n, correct]
  unlabeled = []
  for n, path in enumerate(paths):
    if n % 100 == 0:
      print('{}/{}'.format(n, len(paths)), flush=True)
    rel = os.path.relpath(path, args.dir)
    base = decode_name(os.path.basename(path))
    r = dict.fromkeys(COLUMNS, '')
    r['image_path'] = path
    r['image_name'] = base

    img = imread_unicode(path)
    if img is None:
      r['dataset'] = 'Unreadable'
      rows.append(r)
      print('WARNING: unreadable image', path)
      continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    gt_min = None
    hit = lookup.get(lookup_key(base))
    if hit is not None:
      dataset, anno = hit
      r['dataset'] = dataset
      r['image_name'] = anno['file_name']
      bbox = ast.literal_eval(anno['bbox_det'])
      crop = crop_with_context(img, bbox)
      if crop.shape[0] < 2 or crop.shape[1] < 2:
        r['note'] = 'detector box outside image; full image used'
        print('WARNING: {}: {}'.format(r['note'], path))
      else:
        img = crop
      gt_min = (int(anno['hour']) % 12) * 60 + (int(anno['minute']) % 60)
      if anno.get('bbox_gt', ''):
        r['detector_iou50'] = int(get_iou(bbox, ast.literal_eval(anno['bbox_gt'])) >= 0.5)
    else:
      r['dataset'] = 'Unlabeled'
      unlabeled.append(path)

    # Preprocess exactly as ClockEval
    x = cv2.resize(img, (224, 224))
    x = einops.rearrange(x, 'h w c -> c h w') / 255.
    x = torch.from_numpy(x).float().unsqueeze(0).to(device)

    with torch.no_grad():
      pred_st = model_stn(x)
      pred_st = torch.cat([pred_st, torch.ones(1, 1).to(device)], 1)
      Minv_pred = torch.reshape(pred_st, (-1, 3, 3))
      x_warped = warp(x, Minv_pred)
      pred = model(x_warped)

    if args.save_outputs:
      saved['probs'].append(torch.softmax(pred, dim=1)[0].cpu().numpy().astype(np.float32))
      saved['Minv'].append(Minv_pred[0].cpu().numpy().astype(np.float32))
    top3 = torch.argsort(pred, dim=1, descending=True)[0, :3].cpu().tolist()
    pred_min = top3[0]
    r['predicted_time'] = fmt_time(pred_min)
    r['top3_predictions'] = '; '.join(fmt_time(m) for m in top3)
    if gt_min is not None:
      d = abs(pred_min - gt_min)
      err = min(d, 720 - d)
      r['actual_time'] = fmt_time(gt_min)
      r['error_minutes'] = err
      r['correct'] = int(err <= 1)
      stats[r['dataset']][0] += 1
      stats[r['dataset']][1] += r['correct']

    # <relative path without extension>, os.sep -> '__', decoded and made Windows-safe
    out_name = '__'.join(lookup_key(decode_name(p)) for p in os.path.splitext(rel)[0].split(os.sep))
    r['warped_file'] = 'warped/{}.png'.format(out_name)
    if args.save_outputs:
      saved['warped_file'].append(r['warped_file'])
    imwrite_unicode(os.path.join(out_dir, 'warped', out_name + '.png'), to_bgr_uint8(x_warped))
    if args.save_crops:
      imwrite_unicode(os.path.join(out_dir, 'crops', out_name + '.png'), to_bgr_uint8(x))
    rows.append(r)

  csv_path = os.path.join(out_dir, 'predictions.csv')
  with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    w.writerows(rows)
  if args.save_outputs:
    np.savez_compressed(os.path.join(out_dir, 'model_outputs.npz'),
                        warped_file=np.array(saved['warped_file']), probs=np.stack(saved['probs']),
                        Minv=np.stack(saved['Minv']))
    print('wrote', os.path.join(out_dir, 'model_outputs.npz'))
  print('{}/{} done'.format(len(paths), len(paths)))
  print('wrote', csv_path)

  print('\n=== Summary ({}) ==='.format(args.verbose))
  for dataset, _ in ANNOTATIONS:
    cnt, cor = stats[dataset]
    acc = cor / cnt if cnt else float('nan')
    print('{:12s} images={:5d}  top1={:.4f} (over processed)  top1={:.4f} (over paper count {})'.format(
        dataset, cnt, acc, cor / PAPER_COUNTS[dataset], PAPER_COUNTS[dataset]))
  print('Unlabeled images: {}'.format(len(unlabeled)))
  for p in unlabeled[:20]:
    print('  ' + p)
  unreadable = sum(r['dataset'] == 'Unreadable' for r in rows)
  if unreadable:
    print('Unreadable images: {}'.format(unreadable))
  print('Skipped duplicate copies: {}'.format(len(skip)))


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--dir', type=str, default='../data')
  parser.add_argument('--anno_dir', type=str, default='../data')
  parser.add_argument('--out_dir', type=str, default='../results')
  parser.add_argument('--verbose', type=str, default='full+++')
  parser.add_argument('--exclude', type=str, default='demo,cropped_images',
                      help='comma-separated folder names to skip while searching --dir')
  parser.add_argument('--save_crops', action='store_true')
  parser.add_argument('--save_outputs', action='store_true',
                      help='also save 720-way softmax and STN homography per image to model_outputs.npz')
  main(parser.parse_args())
