"""Check the environment, weights and data before running anything.

Run from inside src/:  python check_setup.py

Prints one line per check (OK / WARN / MISSING) and a summary of what can be run. Nothing is modified.
Image matching uses the same rules as eval_export.py (recursive search under ../data, CP437-mojibake
decoding of file names, demo/ and cropped_images/ skipped).
"""
import importlib
import os
import sys

# Versions the results in RESULTS.md were produced with (main environment).
TESTED = {
  'torch': '2.14.1', 'torchvision': '0.29.1', 'kornia': '0.9.2', 'einops': '0.8.2', 'numpy': '2.4.4',
  'cv2': '5.1.0', 'pandas': '3.0.2', 'sklearn': '1.8.0', 'scipy': '1.17.1', 'matplotlib': '3.11.2',
  'natsort': '8.4.0', 'tensorboardX': '2.6.5', 'pyarrow': '26.0.1',
}
OPTIONAL = {'pyarrow': 'TickTockVQA (run_ticktock.py)', 'tensorboardX': 'training scripts only',
            'matplotlib': 'figures and debug plots'}
WEIGHTS = {'../models/full+++.pth': 100250049, '../models/full+++_st.pth': 94414401}
EXPECTED = {'COCO': 1911, 'OpenImages': 1317, 'ClockMovies': 1243}
TICKTOCK = ['test-0000{}-of-00004.parquet'.format(i) for i in range(4)]

status = {'fail': 0, 'warn': 0}


def report(level, msg):
  print('{:8s}{}'.format(level, msg))
  if level == 'MISSING':
    status['fail'] += 1
  elif level == 'WARN':
    status['warn'] += 1


def main():
  print('Python', sys.version.split()[0])
  if sys.version_info < (3, 10):
    report('WARN', 'Python < 3.10: use requirements-legacy.txt (Python 3.9, torch 1.9) or a newer Python')

  for mod, tested in TESTED.items():
    try:
      m = importlib.import_module(mod)
      v = getattr(m, '__version__', '?').split('+')[0]
      report('OK' if v == tested else 'WARN', '{:13s}{:10s}(tested {})'.format(mod, v, tested))
    except ImportError:
      report('WARN' if mod in OPTIONAL else 'MISSING',
             '{:13s}not installed{}'.format(mod, ' - needed for ' + OPTIONAL[mod] if mod in OPTIONAL else ''))

  try:
    import torch
    if torch.cuda.is_available():
      report('OK', 'CUDA available: ' + torch.cuda.get_device_name(0))
    else:
      report('WARN', 'no CUDA GPU: everything runs on CPU, eval_export.py takes ~15x longer')
  except ImportError:
    pass

  for path, size in WEIGHTS.items():
    if not os.path.exists(path):
      report('MISSING', path + '  -> python download_data.py --weights')
    elif os.path.getsize(path) != size:
      report('MISSING', '{} has {} bytes, expected {} (incomplete download, or a Git LFS pointer)'.format(
        path, os.path.getsize(path), size))
    else:
      report('OK', path)

  try:
    from eval_export import load_annotations, find_images, decode_name, lookup_key
    lookup = load_annotations('../data')
    found = {k: 0 for k in EXPECTED}
    for p in find_images('../data', {'demo', 'cropped_images', 'ticktockvqa'}):
      hit = lookup.get(lookup_key(decode_name(os.path.basename(p))))
      if hit:
        found[hit[0]] += 1
    for ds, n in EXPECTED.items():
      k = found[ds]
      if k == 0:
        report('MISSING', '{:12s}0 / {} images found under ../data (see DATASETS.md)'.format(ds, n))
      elif k < n - 1:
        report('WARN', '{:12s}{} / {} images matched to the annotation CSV'.format(ds, k, n))
      else:
        report('OK', '{:12s}{} / {} images matched{}'.format(
          ds, k, n, ' (one Clock Movies name is invalid on Windows)' if k == n - 1 else ''))
  except FileNotFoundError as e:
    report('MISSING', 'annotation CSV: {}'.format(e))

  tt = [f for f in TICKTOCK if os.path.exists(os.path.join('../data/ticktockvqa', f))]
  report('OK' if len(tt) == 4 else 'WARN',
         'TickTockVQA test parquet files: {} / 4{}'.format(
           len(tt), '' if len(tt) == 4 else '  -> python download_data.py --ticktock (optional)'))

  print('\n{} missing, {} warnings.'.format(status['fail'], status['warn']))
  if status['fail'] == 0:
    print('Ready: python eval_export.py --save_outputs')


if __name__ == '__main__':
  main()
