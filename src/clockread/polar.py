"""Thick-ray sampling of a rectified dial.

For every direction theta (degrees clockwise from 12) a "thick line" of physical width `width`
pixels is cast from the hub to the rim. Each sample along the ray averages `n_across` points spread
perpendicular to the ray, so a ray is a narrow strip rather than a 1-pixel line. The result is a polar
image P[r, theta] of hand evidence.

Hand evidence is colour contrast against the dial face: the dial background colour is estimated as
the median colour in an annulus of the face, and every pixel gets its CIE-Lab distance to it. This is
polarity-free (dark hands on light dials, light hands on dark dials, and coloured hands all work).
"""
import cv2
import numpy as np


def dial_background(lab, hub, radius, r_lo=0.25, r_hi=0.85):
  """Median Lab colour of the dial face in an annulus around the hub."""
  h, w = lab.shape[:2]
  yy, xx = np.mgrid[0:h, 0:w]
  rr = np.hypot(xx - hub[0], yy - hub[1])
  mask = (rr >= r_lo * radius) & (rr <= r_hi * radius)
  if mask.sum() < 20:
    mask = rr <= radius
  return np.median(lab[mask].reshape(-1, 3), axis=0)


def contrast_image(img_rgb, hub, radius, mode='tophat', kernel_frac=0.12):
  """Hand-evidence field, scaled so the 99th percentile inside the dial is 1.

  mode='global': Lab distance to the median dial colour (works on clean synthetic dials, but dial
                 shading, bezels and background also become 'contrast').
  mode='tophat': local contrast. Per Lab channel, the larger of the morphological top-hat (thin bright
                 structures) and black-hat (thin dark structures) with an elliptical kernel of
                 kernel_frac * radius; channels combined by Euclidean norm. Keeps structures thinner
                 than the kernel (hands, ticks, numerals) and removes smooth shading and wide regions.
  """
  lab = cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
  bg = dial_background(lab, hub, radius)
  if mode == 'tophat':
    k = max(3, int(round(kernel_frac * radius)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    chans = []
    for c in range(3):
      ch = lab[:, :, c]
      chans.append(np.maximum(cv2.morphologyEx(ch, cv2.MORPH_TOPHAT, se),
                              cv2.morphologyEx(ch, cv2.MORPH_BLACKHAT, se)))
    d = np.sqrt(sum(c * c for c in chans))
  else:
    d = np.linalg.norm(lab - bg[None, None, :], axis=2)
  h, w = d.shape
  yy, xx = np.mgrid[0:h, 0:w]
  inside = np.hypot(xx - hub[0], yy - hub[1]) <= radius
  scale = np.percentile(d[inside], 99) if inside.any() else d.max()
  return np.clip(d / max(scale, 1e-6), 0, 1.5).astype(np.float32), bg


def thick_ray_polar(field, hub, radius, n_theta=720, n_r=128, width=None, n_across=5, r_max=1.0, reduce='mean'):
  """Sample `field` (H x W float) along thick rays.

  Returns P with shape (n_r, n_theta); row i is radius i / (n_r - 1) * r_max * radius, column j is
  theta = j * 360 / n_theta degrees clockwise from 12. `reduce` combines the samples across the strip:
  'mean' (precise angles) or 'max' (detection: a thin hand anywhere in the strip still counts).
  """
  if width is None:
    width = max(2.0, 0.04 * radius)
  theta = np.deg2rad(np.arange(n_theta) * 360. / n_theta)
  rho = np.linspace(0, r_max * radius, n_r)
  offs = np.linspace(-width / 2., width / 2., n_across)
  # direction of the ray (x right, y down; clockwise from 12) and its perpendicular
  ux, uy = np.sin(theta), -np.cos(theta)
  px, py = np.cos(theta), np.sin(theta)
  samples = []
  for d in offs:
    mx = (hub[0] + rho[:, None] * ux[None, :] + d * px[None, :]).astype(np.float32)
    my = (hub[1] + rho[:, None] * uy[None, :] + d * py[None, :]).astype(np.float32)
    samples.append(cv2.remap(field, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
  samples = np.stack(samples)
  return samples.max(0) if reduce == 'max' else samples.mean(0)
