"""Rectification of a detected clock crop and hub/rim estimation.

STN rectification reuses the base model's predicted homography (Yang et al.): the STN outputs a
3x3 matrix in normalised [-1, 1] coordinates of the 224x224 crop. The same matrix can be applied to
the crop at any resolution N by conjugating with the pixel<->normalised transform for N (utils.warp
does this for N = 224 with kornia). Warping at native resolution keeps thin hands that the 224 px
model input loses.

Canonical frame: SynClock draws the dial centred in a 448 canvas with radius <= 196 (0.875 of the
half-size), so after STN rectification the hub is near the image centre and the rim near 0.85 of
the half-size. Both are refined from the image.
"""
import cv2
import numpy as np

from . import polar, hands

CANON_RADIUS = 0.85


def norm_to_pixel(Minv, size):
  s = size / 2.
  T = np.array([[s, 0, s], [0, s, s], [0, 0, 1.]])
  return T @ np.asarray(Minv, dtype=np.float64) @ np.linalg.inv(T)


def stn_rectify(crop_rgb, Minv, size=448):
  """Warp a crop with the STN homography at `size` x `size` pixels."""
  x = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_AREA if crop_rgb.shape[0] > size else cv2.INTER_LINEAR)
  M = norm_to_pixel(Minv, size)
  return cv2.warpPerspective(x, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def hub_score(field, hub, radius, n_theta=360, n_r=64):
  """How hub-like a point is: the two strongest hub-connected ridges, ignoring a pair that is collinear
  (a point in the middle of one long hand sees two opposite runs), with a small prior for the centre."""
  P = polar.thick_ray_polar(field, hub, radius, n_theta=n_theta, n_r=n_r, width=max(2., 0.04 * radius),
                            reduce='max')
  c, _ = hands.find_candidates(P, radius, P_det=P, max_candidates=4)
  if not c:
    return 0.
  best = c[0]['length'] * c[0]['contrast']
  second = 0.
  for o in c[1:]:
    if abs(((o['theta'] - c[0]['theta'] + 180) % 360) - 180) < 165:   # not collinear with the best ridge
      second = o['length'] * o['contrast']
      break
  return best + second


def gradient_field(img_rgb):
  gray = cv2.GaussianBlur(cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.float32)
  g = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
  return g / max(1e-6, np.percentile(g, 99))


def concentric_score(grad, hub, radius, n_theta=180, n_r=96, r_lo=0.5, r_hi=1.15):
  """Concentric structure (rim, bezel, tick ring) is circular only about the true centre. In the polar
  image of the gradient magnitude it then forms flat bands, so the angle-averaged radial profile has
  sharp peaks. Score = peak height of that profile over the outer radii."""
  P = polar.thick_ray_polar(grad, hub, r_hi * radius, n_theta=n_theta, n_r=n_r, width=1.0, n_across=1)
  prof = P.mean(axis=1)
  rho = np.linspace(0, r_hi, n_r)
  return float(prof[rho >= r_lo].max())


def refine_hub(img_rgb, hub0, radius, search=0.12, steps=7, n_theta=360, n_r=64, mode='concentric', levels=2):
  """Coarse-to-fine grid search around hub0.
  mode='concentric' (default): maximise concentric_score (dial rim / tick ring sharpness).
  mode='hands' (legacy): maximise hub_score (hub-connected hand ridges). Biased: moving the hub along
  a hand lengthens its run, so it drifts ~0.1 R off-centre and costs accuracy (SynClock clean 92% -> 27%)."""
  center = np.asarray(hub0, float)
  if mode == 'hands':
    field, _ = polar.contrast_image(img_rgb, hub0, radius, mode='global')
    score = lambda h: hub_score(field, h, radius, n_theta, n_r)
  else:
    grad = gradient_field(img_rgb)
    score = lambda h: concentric_score(grad, h, radius)
  half = search * radius
  best = (score(center), center)
  for _ in range(levels):
    offs = np.linspace(-half, half, steps)
    c0 = best[1]
    for dy in offs:
      for dx in offs:
        hub = np.array([c0[0] + dx, c0[1] + dy])
        s = score(hub)
        if s > best[0]:
          best = (s, hub)
    half = 2. * half / (steps - 1)
  return best[1]


def hub_from_lines(img_rgb, center_frac=0.45, min_len_frac=0.04, blur_frac=0.02):
  """Radial line voting: hands and tick marks are radial, so the lines through every straight segment
  cross at the hub. Segments from OpenCV's line segment detector each draw their infinite line into an
  accumulator (weight = segment length); the blurred maximum inside the central region is the hub.
  Returns (hub (x, y), peak strength) or (None, 0)."""
  S = img_rgb.shape[0]
  gray = cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
  lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
  segs = lsd.detect(gray)[0]
  if segs is None:
    return None, 0.
  acc = np.zeros((S, S), np.float32)
  for x1, y1, x2, y2 in segs.reshape(-1, 4):
    L = np.hypot(x2 - x1, y2 - y1)
    if L < min_len_frac * S:
      continue
    dx, dy = (x2 - x1) / L, (y2 - y1) / L
    layer = np.zeros_like(acc)
    p1 = (int(x1 - dx * 2 * S), int(y1 - dy * 2 * S))
    p2 = (int(x2 + dx * 2 * S), int(y2 + dy * 2 * S))
    cv2.line(layer, p1, p2, float(np.sqrt(L)), 1, cv2.LINE_AA)
    acc += layer
  k = max(3, int(blur_frac * S) | 1)
  acc = cv2.GaussianBlur(acc, (k * 3 | 1, k * 3 | 1), k)
  yy, xx = np.mgrid[0:S, 0:S]
  acc[np.hypot(xx - S / 2., yy - S / 2.) > center_frac * S] = 0
  y, x = np.unravel_index(np.argmax(acc), acc.shape)
  return np.array([x, y], dtype=np.float64), float(acc[y, x])


def detect_dial(img_rgb, r_min=0.35, r_max=1.0, center_frac=0.35):
  """Find the dial circle in a rectified image with a Hough circle transform.
  Returns (center (x, y), radius) or None. Only circles whose centre lies within `center_frac` of the
  half-size from the image centre are accepted; the largest-vote circle wins."""
  S = img_rgb.shape[0]
  gray = cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
  gray = cv2.medianBlur(gray, 5)
  circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.5, minDist=S / 8., param1=100, param2=30,
                             minRadius=int(r_min * S / 2), maxRadius=int(r_max * S / 2))
  if circles is None:
    return None
  for x, y, r in circles[0]:
    if np.hypot(x - S / 2., y - S / 2.) <= center_frac * S / 2.:
      return np.array([x, y], dtype=np.float64), float(r)
  return None


def estimate_radius(img_rgb, hub, r_guess, lo=0.6, hi=1.08, n=80):
  """Rim = strongest radial change of the angular-median contrast profile between lo and hi * r_guess."""
  field, _ = polar.contrast_image(img_rgb, hub, r_guess)
  P = polar.thick_ray_polar(field, hub, hi * r_guess, n_theta=360, n_r=n, width=2.)
  prof = np.median(P, axis=1)
  rho = np.linspace(0, hi * r_guess, n)
  grad = np.abs(np.diff(prof))
  ok = rho[1:] >= lo * r_guess
  if not ok.any():
    return r_guess
  k = np.argmax(np.where(ok, grad, -1))
  return float(rho[k + 1]) if grad[k] > 0.05 else r_guess
