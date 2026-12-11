"""Algorithmic clock reader on a rectified dial: contrast field -> thick-ray polar image ->
hub-connected hand candidates -> consistency decoding. No learned time classifier is involved."""
import cv2
import numpy as np

from . import polar, hands, decode as dec
from .timeutil import fmt


def read_dial(img_rgb, hub, radius, n_theta=720, n_r=128, ray_width_frac=0.04, decode_kw=None, field='global',
              evidence='run', wedge_deg=6.0, pivot_iters=0, orient=False, **cand_kw):
  """evidence='run': hub-connected high-contrast runs along thick rays (hands.find_candidates);
  evidence='wedge': pie-slice contrast excess in an inner band (hands.wedge_candidates);
  evidence='hybrid': wedge detection + run measurement (hands.hybrid_candidates).
  pivot_iters: re-estimate the hub as the intersection of the two strongest hands (orient.pivot_from_hands).
  orient: correct small in-plane rotation from the 12/60-fold tick and numeral symmetry
  (orient.estimate_rotation); candidate angles are then in the dial frame (12 o'clock = 0)."""
  from . import orient as ori
  field_img, bg = polar.contrast_image(img_rgb, hub, radius, mode=field)
  width = max(2.0, ray_width_frac * radius)
  hub = np.asarray(hub, float)

  def scan(h):
    P = polar.thick_ray_polar(field_img, h, radius, n_theta=n_theta, n_r=n_r, width=width)
    P_det = polar.thick_ray_polar(field_img, h, radius, n_theta=n_theta, n_r=n_r, width=width, reduce='max')
    if evidence == 'wedge':
      c, info = hands.wedge_candidates(P, radius, wedge_deg=wedge_deg, **cand_kw)
    elif evidence == 'hybrid':
      c, info = hands.hybrid_candidates(P, P_det, radius, wedge_deg=wedge_deg, **cand_kw)
    else:
      c, info = hands.find_candidates(P, radius, P_det=P_det, **cand_kw)
    return P, hands.mark_tails(c), info

  P, cands, info = scan(hub)
  hub_moves = 0
  for _ in range(pivot_iters):
    new = ori.pivot_from_hands(field_img, hub, radius, cands)
    if new is None or np.hypot(*(new - hub)) < 0.003 * radius:
      break
    hub = new
    hub_moves += 1
    P, cands, info = scan(hub)
  rot, rot_conf = ori.estimate_rotation(field_img, hub, radius) if orient else (0.0, 0.0)
  for c in cands:
    c['theta'] = (c['theta'] - rot) % 360.
  out = dec.decode(cands, **(decode_kw or {}))
  # reading quality: weaker of the two chosen hands' peak-to-noise ratios, minus a consistency penalty.
  # Used to choose between rectification hypotheses (a bad warp gives weak, inconsistent hands).
  quality = -1e9
  if out is not None:
    ph = cands[out['hour_idx']].get('pnr', cands[out['hour_idx']].get('score', 0.))
    pm = cands[out['minute_idx']].get('pnr', cands[out['minute_idx']].get('score', 0.))
    quality = float(min(ph, pm) - 0.5 * (out['residual_deg'] / 2.5) ** 2)
  return {'result': out, 'quality': quality, 'cands': cands, 'P': P, 'info': info, 'hub': hub, 'radius': float(radius), 'bg': bg,
          'rotation': rot, 'rot_conf': rot_conf, 'hub_moves': hub_moves}


def draw_debug(img_rgb, r, gt=None, size=320):
  """Side-by-side figure: dial with hub, rim and hands | polar image with L(theta).
  Returns a BGR uint8 image."""
  scale = size / float(max(img_rgb.shape[:2]))
  im = cv2.resize(cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale)
  hub = r['hub'] * scale
  R = r['radius'] * scale
  c = tuple(int(round(v)) for v in hub)
  cv2.circle(im, c, int(round(R)), (0, 200, 255), 1)
  cv2.circle(im, c, 3, (0, 200, 255), -1)

  rot = r.get('rotation', 0.0)       # dial-frame angles -> image angles

  def ray(theta, length, colour, th):
    a = np.deg2rad(theta + rot)
    e = (int(round(hub[0] + length * R * np.sin(a))), int(round(hub[1] - length * R * np.cos(a))))
    cv2.line(im, c, e, colour, th, cv2.LINE_AA)

  for cd in r['cands']:
    ray(cd['theta'], 1.0, (160, 160, 160), 1)
  res = r['result']
  if res is not None:
    hc, mc = r['cands'][res['hour_idx']], r['cands'][res['minute_idx']]
    ray(hc['theta'], max(0.35, hc['length']), (0, 0, 255), 3)      # hour = red
    ray(mc['theta'], max(0.6, mc['length']), (255, 80, 0), 2)      # minute = blue
  if gt is not None:                                                # truth = thin green
    ray(gt / 2. % 360, 0.45, (0, 170, 0), 1)
    ray((gt % 60) * 6., 0.8, (0, 170, 0), 1)

  P = r['P']
  pol = cv2.resize((np.clip(P, 0, 1) * 255).astype(np.uint8), (size * 2, size // 2))
  pol = cv2.cvtColor(255 - pol, cv2.COLOR_GRAY2BGR)
  L = r['info']['L']
  xs = np.linspace(0, size * 2 - 1, len(L))
  ys = (size // 2 - 1) - np.clip(L, 0, 1) * (size // 2 - 1)
  cv2.polylines(pol, [np.stack([xs, ys], 1).astype(np.int32)], False, (0, 160, 0), 1)
  for cd in r['cands']:
    x = int(cd['theta'] / 360. * (size * 2 - 1))
    cv2.line(pol, (x, 0), (x, size // 2 - 1), (160, 160, 160), 1)
  canvas = np.full((size + size // 2 + 24, size * 2, 3), 255, np.uint8)
  canvas[:size, :im.shape[1]] = im[:size, :size * 2]
  canvas[size:size + size // 2] = pol
  txt = 'pred {}'.format(fmt(res['t'])) if res else 'no reading'
  if res:
    txt += '  residual {:.1f} deg{}'.format(res['residual_deg'], '  AMBIGUOUS' if res['ambiguous'] else '')
  if gt is not None:
    txt += '   true {}'.format(fmt(gt))
  cv2.putText(canvas, txt, (6, size + size // 2 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
  return canvas
