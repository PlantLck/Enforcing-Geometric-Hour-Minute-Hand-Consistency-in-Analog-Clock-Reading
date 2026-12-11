"""Dial rectification by ellipse fitting (proposal Sec. 4.3 step 2).

A circular dial seen under perspective projects (approximately) to an ellipse. We
  1. detect edges in the detector crop (Canny with median-based thresholds),
  2. fit an ellipse to every sufficiently long edge contour with the direct least-squares method of
     Fitzgibbon et al. (cv2.fitEllipseDirect),
  3. keep plausible ellipses (size, aspect ratio, centre near the crop centre) and score each by its
     edge support: the fraction of points sampled on the ellipse that lie on an edge pixel,
  4. map the best ellipse to a circle with an affine warp that keeps the image's 'up' direction
     (clocks are assumed upright; the 12 stays at the top).
The ellipse centre is not exactly the projected dial centre under perspective (Long et al. 2025 correct
this explicitly); the reader's hub refinement absorbs the residual offset.
"""
import cv2
import numpy as np

WORK = 400   # working resolution (longest side) for edge detection


def _support(edges, center, axes, angle_deg, n=96):
  t = np.linspace(0, 2 * np.pi, n, endpoint=False)
  a, b = axes[0] / 2., axes[1] / 2.
  ca, sa = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))
  x = center[0] + a * np.cos(t) * ca - b * np.sin(t) * sa
  y = center[1] + a * np.cos(t) * sa + b * np.sin(t) * ca
  h, w = edges.shape
  ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
  if ok.mean() < 0.7:          # most of the ellipse must lie inside the crop
    return 0.
  xi, yi = x[ok].astype(int), y[ok].astype(int)
  return float(edges[yi, xi].mean() / 255.) * ok.mean()


def fit_dial_ellipse(img_rgb, min_axis_frac=0.2, max_axis_frac=1.0, min_ratio=0.35, center_frac=0.3,
                     min_points=25, return_pool=False):
  """Returns dict(center (x, y), axes (full major, full minor), angle_deg, support, ratio) in the
  input image's pixel coordinates, or None."""
  H, W = img_rgb.shape[:2]
  s = WORK / float(max(H, W))
  img = cv2.resize(img_rgb, (max(8, int(round(W * s))), max(8, int(round(H * s)))),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
  h, w = img.shape[:2]
  side = float(min(h, w))
  gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (5, 5), 1.2)
  med = float(np.median(gray))
  edges = cv2.Canny(gray, int(max(10, 0.66 * med)), int(min(255, max(30, 1.33 * med))))
  support_map = cv2.dilate(edges, np.ones((3, 3), np.uint8))
  contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
  best = None
  pool = []
  for c in contours:
    if len(c) < min_points:
      continue
    try:
      (cx, cy), (A, B), ang = cv2.fitEllipseDirect(c)
    except cv2.error:
      continue
    if not np.isfinite([cx, cy, A, B]).all() or min(A, B) <= 0:
      continue
    major, minor = max(A, B), min(A, B)
    if major / 2. < min_axis_frac * side / 2. or major / 2. > max_axis_frac * side * 0.75:
      continue
    if minor / major < min_ratio:
      continue
    if np.hypot(cx - w / 2., cy - h / 2.) > center_frac * side:
      continue
    sup = _support(support_map, (cx, cy), (A, B), ang)
    # prefer well-supported, large, round-ish ellipses
    score = sup * np.sqrt(major / side) * (0.5 + 0.5 * minor / major)
    e = {'center': np.array([cx, cy]) / s, 'axes': (A / s, B / s), 'angle_deg': float(ang),
         'support': sup, 'ratio': minor / major, 'score': float(score)}
    pool.append(e)
    if best is None or score > best['score']:
      best = e
  if best is not None and best['support'] < 0.25:
    return (None, []) if return_pool else None
  if return_pool:
    return best, pool
  return best


def fit_dial_ellipses(img_rgb, k=2, min_size_change=0.15, **kw):
  """Up to k well-supported, clearly different dial ellipses (e.g. outer bezel and inner dial face),
  best first. Two ellipses count as different if their major axes differ by more than
  min_size_change (relative) or their centres by more than 10% of the major axis."""
  best, pool = fit_dial_ellipse(img_rgb, return_pool=True, **kw)
  if best is None:
    return []
  out = [best]
  for e in sorted(pool, key=lambda e: -e['score']):
    if len(out) >= k or e['support'] < 0.25:
      break
    if all(abs(max(e['axes']) - max(o['axes'])) / max(o['axes']) > min_size_change or
           np.hypot(*(e['center'] - o['center'])) > 0.1 * max(o['axes']) for o in out):
      out.append(e)
  return out


def ellipse_to_circle_affine(ell, size=448, r_frac=0.85):
  """2x3 affine matrix mapping the ellipse to a circle of radius r_frac * size / 2 centred in a
  size x size image, without rotating the image content."""
  cx, cy = ell['center']
  A, B = ell['axes']
  R = r_frac * size / 2.
  th = np.deg2rad(ell['angle_deg'])
  Rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
  S = np.diag([R / (A / 2.), R / (B / 2.)])
  Lin = Rot @ S @ Rot.T                      # scale along the ellipse axes, then rotate back
  t = np.array([size / 2., size / 2.]) - Lin @ np.array([cx, cy])
  return np.hstack([Lin, t[:, None]]), R


def ellipse_rectify(img_rgb, ell, size=448, r_frac=0.85):
  M, R = ellipse_to_circle_affine(ell, size, r_frac)
  out = cv2.warpAffine(img_rgb, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=0)
  return out, np.array([size / 2., size / 2.]), R, M


def crop_box_in_crop(img_shape, bbox, margin=0.2):
  """Where the detector box lies inside the crop made by data.crop_with_context (same arithmetic).
  Returns (x, y, w, h) in crop pixel coordinates."""
  x1, y1, x2, y2 = bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]
  H, W = img_shape[:2]
  h, w = y2 - y1, x2 - x1
  X1, X2 = int(max(0, x1 - margin * w)), int(min(W, x2 + margin * h))
  Y1, Y2 = int(max(0, y1 - margin * w)), int(min(H, y2 + margin * h))
  hh, ww = Y2 - Y1, X2 - X1
  XX1 = max(0, (X1 + X2) // 2 - max(hh, ww) // 2)
  YY1 = max(0, (Y1 + Y2) // 2 - max(hh, ww) // 2)
  return (x1 - XX1, y1 - YY1, w, h)


def box_ellipse(box):
  """Fallback dial model for non-circular or undetected rims: the ellipse inscribed in the detector box
  (the detector already delimits the clock face). Axis-aligned, so it only removes squash, not rotation."""
  x, y, w, h = box
  return {'center': np.array([x + w / 2., y + h / 2.]), 'axes': (float(w), float(h)), 'angle_deg': 0.0,
          'support': 0.0, 'ratio': min(w, h) / max(w, h), 'score': 0.0, 'source': 'box'}
