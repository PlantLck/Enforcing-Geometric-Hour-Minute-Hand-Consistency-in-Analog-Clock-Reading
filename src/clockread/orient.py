"""Geometry refinements for the algorithmic reader: dial orientation and the hands' pivot.

Orientation from the dial's own symmetry. Hour marks and numerals repeat every 30 deg and minute ticks
every 6 deg. In the angular profile of the outer band, the phase of the 12th Fourier harmonic gives the
dial rotation modulo 30 deg and the 60th harmonic refines it modulo 6 deg. With an upright prior
(|rotation| < 15 deg) this recovers the small in-plane rotations that are fatal for an angle-based
reader (6 deg = 1 minute). Meter-reading pipelines align to reference scale marks in the same spirit.

Pivot from the hands. The visual dial centre is not necessarily the hands' rotation centre (sub-dials,
perspective, a bezel fitted instead of the dial face; Zhuo et al. 2020 make the same point for meters).
Each detected hand is a straight ridge: fit a line to its cross-section centroids and intersect the
lines of the two strongest non-collinear hands; iterate.
"""
import cv2
import numpy as np

from . import polar
from .timeutil import wrap180


def estimate_rotation(field, hub, radius, band=(0.72, 0.97), n_theta=720, max_rot=15.0, min_conf=2.5):
  """Returns (rotation_deg, confidence). rotation = angle of the 12 o'clock mark, clockwise from image up.
  confidence = |c12| relative to the median magnitude of nearby harmonics; rotation is 0 if below min_conf."""
  P = polar.thick_ray_polar(field, hub, band[1] * radius, n_theta=n_theta, n_r=48, width=max(2., 0.02 * radius))
  rows = np.linspace(0, band[1], 48) >= band[0]
  prof = P[rows].mean(0)
  prof = prof - prof.mean()
  F = np.fft.rfft(prof)
  mag = np.abs(F)
  ref = np.median(mag[np.r_[5:12, 13:24, 25:36]]) + 1e-9
  conf = float(mag[12] / ref)
  if conf < min_conf:
    return 0.0, conf
  # profile sample j is at theta_j = 2*pi*j/n; a peak train at delta + 30n has phase -12*delta for k=12
  d12 = -np.angle(F[12]) / 12.            # radians, in (-15, 15] deg
  rot = np.rad2deg(d12)
  if mag[60] / (np.median(mag[np.r_[50:60, 61:70]]) + 1e-9) > min_conf:
    d60 = np.rad2deg(-np.angle(F[60]) / 60.)  # in (-3, 3] deg
    rot = d60 + 6. * np.round((rot - d60) / 6.)
  rot = float(wrap180(rot * 1.0))
  if abs(rot) > max_rot:
    return 0.0, conf
  return rot, conf


def ridge_points(field, hub, radius, theta, length, n=12, half_w=0.06):
  """Cross-section centroids along a hand ridge (image coordinates)."""
  a = np.deg2rad(theta)
  u = np.array([np.sin(a), -np.cos(a)])
  p = np.array([np.cos(a), np.sin(a)])
  offs = np.linspace(-half_w, half_w, 15) * radius
  pts = []
  for r in np.linspace(0.25, 0.9, n) * max(length, 0.3) * radius:
    c = hub + r * u
    xs = (c[0] + offs * p[0]).astype(np.float32)[None, :]
    ys = (c[1] + offs * p[1]).astype(np.float32)[None, :]
    v = cv2.remap(field, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[0]
    v = np.clip(v - np.median(v), 0, None)
    if v.sum() <= 1e-6:
      continue
    pts.append(c + (np.sum(v * offs) / v.sum()) * p)
  return np.array(pts, dtype=np.float32)


def pivot_from_hands(field, hub, radius, cands, max_shift=0.2, min_angle=25.0):
  """Intersection of lines fitted to the two strongest non-collinear hands, or None."""
  cs = sorted([c for c in cands if c.get('length', 0) >= 0.25 and not c.get('tail')], key=lambda c: -c['score'])
  for i in range(len(cs)):
    for j in range(i + 1, len(cs)):
      d = abs(wrap180(cs[i]['theta'] - cs[j]['theta']))
      if d < min_angle or d > 180 - min_angle:
        continue
      lines = []
      for c in (cs[i], cs[j]):
        pts = ridge_points(field, hub, radius, c['theta'], c['length'])
        if len(pts) < 5:
          break
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
      if len(lines) < 2:
        continue
      (p1, d1), (p2, d2) = lines
      A = np.array([d1, -d2]).T
      if abs(np.linalg.det(A)) < 1e-3:
        continue
      t = np.linalg.solve(A, p2 - p1)
      x = p1 + t[0] * d1
      if np.hypot(*(x - hub)) <= max_shift * radius:
        return x
      return None
  return None
