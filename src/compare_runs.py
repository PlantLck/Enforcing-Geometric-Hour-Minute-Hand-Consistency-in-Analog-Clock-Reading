"""Compare two predictions.csv files (e.g. modern vs legacy library versions) image by image.

Run from inside src/:
    python compare_runs.py --a ../results/full+++/predictions.csv --b ../results_legacy/full+++/predictions.csv

Prints agreement and accuracy per dataset and writes <out> (default ../results/compare_runs.csv)
with every image whose predicted_time differs between the two runs.
"""
from argparse import ArgumentParser

import pandas as pd


def to_min(s):
  if not isinstance(s, str) or ':' not in s:
    return None
  h, m = s.split(':')
  return (int(h) % 12) * 60 + int(m)


def main(args):
  a = pd.read_csv(args.a, keep_default_na=False, dtype=str)
  b = pd.read_csv(args.b, keep_default_na=False, dtype=str)
  m = a.merge(b[['image_name', 'image_path', 'predicted_time', 'correct', 'error_minutes']],
              on=['image_name', 'image_path'], how='outer', suffixes=('_a', '_b'), indicator=True)
  only = m[m['_merge'] != 'both']
  if len(only):
    print('{} images appear in only one run'.format(len(only)))
  m = m[m['_merge'] == 'both']

  rows = []
  for ds, d in m.groupby('dataset'):
    lab = d[d['correct_a'] != '']
    same = (d['predicted_time_a'] == d['predicted_time_b'])
    pa, pb = d['predicted_time_a'].map(to_min), d['predicted_time_b'].map(to_min)
    within1 = [min(abs(x - y), 720 - abs(x - y)) <= 1 for x, y in zip(pa, pb)]
    rows.append({'dataset': ds, 'images': len(d), 'identical_prediction': same.mean(),
                 'within_1_min': sum(within1) / len(d),
                 'acc_a': lab['correct_a'].astype(int).mean() if len(lab) else float('nan'),
                 'acc_b': lab['correct_b'].astype(int).mean() if len(lab) else float('nan'),
                 'fixed_in_b': int(((lab['correct_a'] == '0') & (lab['correct_b'] == '1')).sum()),
                 'broken_in_b': int(((lab['correct_a'] == '1') & (lab['correct_b'] == '0')).sum())})
  print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: '{:.4f}'.format(x)))

  diff = m[m['predicted_time_a'] != m['predicted_time_b']]
  cols = ['dataset', 'image_name', 'actual_time', 'predicted_time_a', 'predicted_time_b',
          'error_minutes_a', 'error_minutes_b', 'correct_a', 'correct_b', 'image_path']
  diff[cols].to_csv(args.out, index=False)
  print('{} differing predictions written to {}'.format(len(diff), args.out))


if __name__ == '__main__':
  parser = ArgumentParser()
  parser.add_argument('--a', type=str, default='../results/full+++/predictions.csv')
  parser.add_argument('--b', type=str, default='../results_legacy/full+++/predictions.csv')
  parser.add_argument('--out', type=str, default='../results/compare_runs.csv')
  main(parser.parse_args())
