"""Decode a time from hand candidates (proposal Algorithm 1 plus appearance priors).

For every ordered pair (hour candidate i, minute candidate j), including i == j for overlapping hands:
  m = theta_j / 6,  h = round(theta_i / 30 - m / 60) mod 12,  r = wrap(theta_i - (30 h + m / 2))
The pair cost combines
  * the consistency residual r (the hour hand must sit where the minute hand says it should),
  * a length prior (the minute hand is the longer one),
  * a width prior (the hour hand is at least as thick),
  * candidate strength (prefer strong ridges; penalise likely tails and thin second hands).
The reading is flagged ambiguous when the best swapped assignment of the same two hands costs
almost the same.
"""
import itertools

import numpy as np

from .timeutil import decode_angles


DEFAULTS = dict(sigma_res=2.5, w_len=1.5, len_margin=-0.05, w_width=1.0, w_strength=1.0,
                tail_penalty=4.0, thin_frac=0.45, thin_penalty=2.0, overlap_penalty=5.0,
                ambiguity=1.0, merge_deg=12.0)


def pair_cost(ci, cj, p, max_width):
  _, r = decode_angles(ci['theta'], cj['theta'])
  cost = (float(r) / p['sigma_res']) ** 2
  # Two candidates a few degrees apart are almost always one hand split in two. Such a pair decodes as
  # one of the 11 overlap instants with a near-zero residual, so it must pay the overlap penalty.
  near = ci is not cj and abs(((ci['theta'] - cj['theta'] + 180.) % 360.) - 180.) < p['merge_deg']
  if ci is not cj and not near:
    # minute hand should be longer
    cost += p['w_len'] * max(0., ci['length'] - cj['length'] + p['len_margin']) / 0.1
    # hour hand should not be thinner
    if max_width > 0:
      cost += p['w_width'] * max(0., (cj['width_px'] - ci['width_px']) / max_width)
  else:
    cost += p['overlap_penalty']
  for c in ({ci['_id']: ci, cj['_id']: cj}).values():
    cost += p['w_strength'] * (1. - min(1., c['score'] / max(1e-6, c['_best_score'])))
    if c.get('tail'):
      cost += p['tail_penalty']
    if max_width > 0 and c['width_px'] < p['thin_frac'] * max_width:
      cost += p['thin_penalty']
  return cost, float(r)


def decode(cands, **kw):
  p = dict(DEFAULTS, **kw)
  if not cands:
    return None
  best_score = max(c['score'] for c in cands)
  max_width = max(c['width_px'] for c in cands)
  for k, c in enumerate(cands):
    c['_id'] = k
    c['_best_score'] = best_score
  results = []
  for i, j in itertools.product(range(len(cands)), repeat=2):
    cost, r = pair_cost(cands[i], cands[j], p, max_width)
    t, _ = decode_angles(cands[i]['theta'], cands[j]['theta'])
    results.append((cost, i, j, int(t), r))
  results.sort(key=lambda x: x[0])
  cost, i, j, t, r = results[0]
  swapped = [x for x in results if x[1] == j and x[2] == i]
  margin = (swapped[0][0] - cost) if (swapped and i != j) else np.inf
  return {'t': t, 'hour_idx': i, 'minute_idx': j, 'residual_deg': r, 'cost': cost,
          'swap_margin': margin, 'ambiguous': bool(margin < p['ambiguity']),
          'theta_hour': cands[i]['theta'], 'theta_minute': cands[j]['theta']}
