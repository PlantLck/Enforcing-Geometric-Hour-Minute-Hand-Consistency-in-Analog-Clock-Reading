"""Download what can be downloaded automatically.

Run from inside src/:
  python download_data.py --weights        # full+++.pth, full+++_st.pth from the original repository (~190 MB)
  python download_data.py --ticktock       # TickTockVQA test split from Hugging Face (~3 GB, 4 parquet files)
  python download_data.py --all

Files that already exist with the expected size are skipped, so the command can be re-run after an
interrupted download. The COCO / OpenImages / Clock Movies evaluation images are distributed by the
original authors through Google Drive and must be downloaded by hand (see DATASETS.md).
"""
import os
import sys
import urllib.request
from argparse import ArgumentParser

WEIGHTS = [
  # (url, destination, size in bytes)
  ('https://raw.githubusercontent.com/charigyang/itsabouttime/main/models/full%2B%2B%2B.pth',
   '../models/full+++.pth', 100250049),
  ('https://raw.githubusercontent.com/charigyang/itsabouttime/main/models/full%2B%2B%2B_st.pth',
   '../models/full+++_st.pth', 94414401),
]

HF = 'https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA/resolve/main/'
TICKTOCK = [
  (HF + 'test-00000-of-00004.parquet', '../data/ticktockvqa/test-00000-of-00004.parquet', 420478730),
  (HF + 'test-00001-of-00004.parquet', '../data/ticktockvqa/test-00001-of-00004.parquet', 309802094),
  (HF + 'test-00002-of-00004.parquet', '../data/ticktockvqa/test-00002-of-00004.parquet', 1002508069),
  (HF + 'test-00003-of-00004.parquet', '../data/ticktockvqa/test-00003-of-00004.parquet', 1253121322),
  (HF + 'README.md', '../data/ticktockvqa/README.md', None),
]


def fetch(url, dst, size):
  if os.path.exists(dst) and (size is None or os.path.getsize(dst) == size):
    print('ok      ', dst)
    return
  os.makedirs(os.path.dirname(dst), exist_ok=True)
  tmp = dst + '.part'
  print('download', url)
  req = urllib.request.Request(url, headers={'User-Agent': 'clock-reading-download/1.0'})
  with urllib.request.urlopen(req) as r, open(tmp, 'wb') as f:
    total = int(r.headers.get('Content-Length') or 0)
    done = 0
    while True:
      chunk = r.read(1 << 22)
      if not chunk:
        break
      f.write(chunk)
      done += len(chunk)
      if total:
        sys.stdout.write('\r  {:6.1f} / {:6.1f} MB'.format(done / 1e6, total / 1e6))
        sys.stdout.flush()
  print()
  if size is not None and os.path.getsize(tmp) != size:
    raise RuntimeError('{}: got {} bytes, expected {}'.format(dst, os.path.getsize(tmp), size))
  os.replace(tmp, dst)
  print('saved   ', dst)


def main():
  p = ArgumentParser()
  p.add_argument('--weights', action='store_true', help='released checkpoints of It\'s About Time')
  p.add_argument('--ticktock', action='store_true', help='TickTockVQA test split (~3 GB)')
  p.add_argument('--all', action='store_true')
  a = p.parse_args()
  if not (a.weights or a.ticktock or a.all):
    p.print_help()
    return
  if a.weights or a.all:
    for item in WEIGHTS:
      fetch(*item)
  if a.ticktock or a.all:
    for item in TICKTOCK:
      fetch(*item)
  print('done. Next: python check_setup.py')


if __name__ == '__main__':
  main()
