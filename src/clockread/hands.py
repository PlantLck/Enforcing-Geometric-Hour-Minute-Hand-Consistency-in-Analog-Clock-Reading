"""Hand candidates from the thick-ray polar image.

A hand is a high-contrast run that starts at the hub and extends outward. Tick marks and numerals
only live in the outer band and are not connected to the hub, so the hub-connected run length L(theta)
separates hands from dial decoration. Candidates are peaks of L(theta); each gets a refined angle,
a length, a physical width and a contrast.
"""
import numpy as np

from .timeutil import wrap180


def otsu(values):
  v = np.clip(values.ravel(), 0, 1.5)
  hist, edges = np.histogram(v, bins=128, range=(0, 1.5))
  p = hist.astype(np.float64) / max(hist.sum(), 1)
  omega = np.cumsum(p)
  mu = np.cumsum(p * edges[:-1])
  mu_t = mu[-1]
  denom = omega * (1 - omega)
  denom[denom == 0] = np.nan
  sigma_b = (mu_t * omega - mu) ** 2 / denom
  k = np.nanargmax(sigma_b)
  return edges[k + 1]


def hub_connected_length(B, r_start, max_gap):
  """For each column of boolean B (n_r x n_theta), the outermost row reached from r_start
  by a run of True that never has more than `max_gap` consecutive False rows."""
  n_r, n_t = B.shape
  length = np.full(n_t, r_start, dtype=np.int32)
  gap = np.zeros(n_t, dtype=np.int32)
  alive = np.ones(n_t, dtype=bool)
  for i in range(r_start, n_r):
    on = B[i]
    gap = np.where(on, 0, gap + 1)
    alive &= gap <= max_gap
    length = np.where(alive & on, i, length)
  return length


def find_candidates(P, radius, P_det=None, r_start_frac=0.12, max_gap_frac=0.06, thresh=None,
                    thresh_frac=0.5, thresh_floor=0.08, min_len_frac=0.2, nms_deg=8.0, max_candidates=5):
  """Return (candidates, info). P is the strip-mean polar image (angles, contrast); P_det the strip-max
  polar image used for hand detection and length (defaults to P). Each candidate: dict(theta,
  length (0..1 of radius), width_px, contrast, score)."""
  if P_det is None:
    P_det = P
  n_r, n_t = P.shape
  deg_per_col = 360. / n_t
  r_start = int(round(r_start_frac * (n_r - 1)))
  max_gap = max(1, int(round(max_gap_frac * (n_r - 1))))
  if thresh is None:
    thresh = float(np.clip(thresh_frac * otsu(P_det[r_start:]), thresh_floor, 0.4))
  B = P_det > thresh
  L = hub_connected_length(B, r_start, max_gap)
  Lf = (L - r_start) / float(n_r - 1 - r_start)        # 0 at hub, 1 at rim
  # smooth a little along theta (circular) so one hand gives one plateau
  k = np.array([1, 2, 3, 2, 1], np.float32); k /= k.sum()
  Ls = np.convolve(np.concatenate([Lf[-2:], Lf, Lf[:2]]), k, mode='valid')

  cands = []
  used = np.zeros(n_t, dtype=bool)
  order = np.argsort(-Ls)
  win = int(round(nms_deg / deg_per_col))
  for j in order:
    if Ls[j] < min_len_frac or len(cands) >= max_candidates:
      break
    if used[j]:
      continue
    # plateau: columns around j whose length is >= 85% of the peak
    peak = Ls[j]
    lo = j
    while Ls[(lo - 1) % n_t] >= 0.85 * peak and (j - lo) < n_t // 8:
      lo -= 1
    hi = j
    while Ls[(hi + 1) % n_t] >= 0.85 * peak and (hi - j) < n_t // 8:
      hi += 1
    cols = np.arange(lo, hi + 1) % n_t
    for c in range(lo - win, hi + win + 1):
      used[c % n_t] = True
    theta = refine_angle(P, (lo + hi) / 2. * deg_per_col, peak, r_start, n_r, deg_per_col)
    rows = slice(r_start, max(r_start + 1, int(L[j])))
    contrast = float(P[rows, j].mean())
    width_px = angular_width(B, j, peak, r_start, n_r, radius, deg_per_col)
    cands.append({'theta': theta, 'length': float(peak), 'width_px': width_px, 'contrast': contrast,
                  'score': float(peak * contrast), 'plateau_deg': len(cols) * deg_per_col})
  return cands, {'L': Lf, 'thresh': float(thresh), 'r_start': r_start}


def refine_angle(P, theta0, length, r_start, n_r, deg_per_col, half_win_deg=10.0):
  """Contrast-weighted angular centroid around theta0 over the middle of the hand's radial extent."""
  n_t = P.shape[1]
  r_end = r_start + length * (n_r - 1 - r_start)
  r0 = int(r_start + 0.35 * (r_end - r_start))
  r1 = max(r0 + 1, int(r_start + 0.9 * (r_end - r_start)))
  hw = int(round(half_win_deg / deg_per_col))
  c0 = int(round(theta0 / deg_per_col))
  cols = np.arange(c0 - hw, c0 + hw + 1)
  w = P[r0:r1, cols % n_t].astype(np.float64)
  w = np.clip(w - np.median(w), 0, None) ** 2
  if w.sum() <= 0:
    return float(theta0 % 360)
  ang = cols * deg_per_col
  return float((np.sum(w * ang[None, :]) / w.sum()) % 360)


def angular_width(B, j, length, r_start, n_r, radius, deg_per_col):
  """Physical width (pixels) of the hand at 40% of its length."""
  n_t = B.shape[1]
  r_idx = int(r_start + 0.4 * length * (n_r - 1 - r_start))
  row = B[r_idx]
  if not row[j]:
    return 0.0
  lo = j
  while row[(lo - 1) % n_t] and (j - lo) < n_t // 8:
    lo -= 1
  hi = j
  while row[(hi + 1) % n_t] and (hi - j) < n_t // 8:
    hi += 1
  rho = r_idx / float(n_r - 1) * radius
  return float(np.deg2rad((hi - lo + 1) * deg_per_col) * rho)


def mark_tails(cands, max_tail_len=0.4, tol_deg=4.0):
  """A candidate exactly opposite a longer candidate and short enough is likely a counterweight tail."""
  for c in cands:
    c['tail'] = False
    for o in cands:
      if o is c:
        continue
      if abs(wrap180(c['theta'] - o['theta'] - 180.)) < tol_deg and c['length'] < max_tail_len \
         and o['length'] > c['length'] + 0.1 and _similar_width(c, o):
        c['tail'] = True
  return cands


def _similar_width(a, b, lo=0.6, hi=1.6):
  """A tail is part of the same hand, so it has about the same width as the hand opposite it."""
  if b['width_px'] <= 0:
    return False
  return lo <= a['width_px'] / b['width_px'] <= hi


def wedge_candidates(P, radius, wedge_deg=6.0, inner=(0.12, 0.45), mid=(0.5, 0.72), nms_deg=10.0,
                     max_candidates=5, min_excess=0.04, angle_mode='centroid', cluster_level=0.6):
  """'Pie-slice' hand evidence (no hub connectivity required).

  For every direction, average the evidence field over a wedge of angular width `wedge_deg` in an inner
  radial band (only hands live there; numerals and ticks sit further out). Directions whose wedge has
  clearly more contrast than the dial's typical wedge (circular median) are hand candidates. A second,
  middle band separates long hands (minute, second) from short ones (hour): its excess relative to the
  inner band is turned into a length proxy for the decoder's length prior.
  P: (n_r, n_theta) strip-mean polar image, rows spanning 0..radius.
  angle_mode='centroid': contrast-weighted angular centroid around the peak (precise for clean hands);
  angle_mode='cluster': middle of the contiguous cluster of directions whose wedge excess is above
  `cluster_level` x peak. For ornate or flared hands the peak and centroid are pulled toward the
  decoration, but the strongly directional cluster stays centred on the hand's axis.
  Each candidate also carries a peak-to-noise ratio pnr = excess / (1.4826 MAD of the profile).
  """
  n_r, n_t = P.shape
  deg_per_col = 360. / n_t
  rows = lambda a, b: slice(int(a * (n_r - 1)), max(int(a * (n_r - 1)) + 1, int(b * (n_r - 1))))
  c_in = P[rows(*inner)].mean(0)
  c_mid = P[rows(*mid)].mean(0)
  w = max(1, int(round(wedge_deg / deg_per_col)))
  box = np.ones(w) / w
  circ_smooth = lambda x: np.convolve(np.concatenate([x[-w:], x, x[:w]]), box, mode='same')[w:-w]
  s_in = circ_smooth(c_in)
  s_mid = circ_smooth(c_mid)
  ex_in = s_in - np.median(s_in)
  ex_mid = s_mid - np.median(s_mid)
  noise = 1.4826 * np.median(np.abs(ex_in - np.median(ex_in))) + 1e-6
  cands = []
  used = np.zeros(n_t, bool)
  win = int(round(nms_deg / deg_per_col))
  for j in np.argsort(-ex_in):
    if len(cands) >= max_candidates or ex_in[j] < min_excess:
      break
    if used[j]:
      continue
    for c in range(j - win, j + win + 1):
      used[c % n_t] = True
    if angle_mode == 'cluster':
      lev = cluster_level * ex_in[j]
      a = j
      while ex_in[(a - 1) % n_t] > lev and j - a < n_t // 8:
        a -= 1
      b = j
      while ex_in[(b + 1) % n_t] > lev and b - j < n_t // 8:
        b += 1
      theta = ((a + b) / 2. * deg_per_col) % 360.
    else:
      theta = refine_angle(P, j * deg_per_col, 0.6, int(inner[0] * (n_r - 1)), n_r, deg_per_col,
                           half_win_deg=max(4., wedge_deg))
    longness = float(np.clip(ex_mid[j] / max(ex_in[j], 1e-6), 0, 1.2))
    half = ex_in[j] / 2.
    lo = j
    while ex_in[(lo - 1) % n_t] > half and j - lo < n_t // 8:
      lo -= 1
    hi = j
    while ex_in[(hi + 1) % n_t] > half and hi - j < n_t // 8:
      hi += 1
    rho = np.mean(inner) * radius
    cands.append({'theta': theta, 'length': 0.4 + 0.5 * min(1., longness), 'longness': longness,
                  'width_px': float(np.deg2rad((hi - lo + 1) * deg_per_col) * rho),
                  'contrast': float(ex_in[j]), 'score': float(ex_in[j]), 'pnr': float(ex_in[j] / noise),
                  'plateau_deg': (hi - lo + 1) * deg_per_col})
  return cands, {'L': np.clip(ex_in / max(ex_in.max(), 1e-6), 0, 1), 'ex_in': ex_in, 'ex_mid': ex_mid,
                 'r_start': int(inner[0] * (n_r - 1)), 'thresh': min_excess}


def hybrid_candidates(P, P_det, radius, wedge_deg=10.0, max_candidates=5, **wedge_kw):
  """Pie-slice detection + thick-ray measurement.

  Wedges (robust to gaps, ornate hands and small hub errors) decide WHERE the hands are; within each
  detected wedge the hub-connected run profile of the strip-max image measures each hand's LENGTH and
  WIDTH, and the strip-mean image its precise ANGLE. Duplicate detections closer than the wedge width
  are merged.
  """
  n_r, n_t = P.shape
  deg_per_col = 360. / n_t
  wc, winfo = wedge_candidates(P, radius, wedge_deg=wedge_deg, max_candidates=max_candidates + 2, **wedge_kw)
  rc, rinfo = find_candidates(P, radius, P_det=P_det, min_len_frac=0.0, max_candidates=n_t)  # only for L
  L = rinfo['L']
  r_start = rinfo['r_start']
  thresh = rinfo['thresh']
  B = P_det > thresh
  half = int(round(wedge_deg / 2. / deg_per_col))
  out = []
  for c in wc:
    j = int(round(c['theta'] / deg_per_col)) % n_t
    cols = np.arange(j - half, j + half + 1) % n_t
    jj = cols[np.argmax(L[cols])]                     # strongest run inside the wedge
    length = float(L[jj])
    theta = refine_angle(P, jj * deg_per_col, max(length, 0.3), r_start, n_r, deg_per_col,
                         half_win_deg=max(4., wedge_deg / 2.))
    if any(abs(wrap180(theta - o['theta'])) < wedge_deg for o in out):
      continue
    width = angular_width(B, jj, max(length, 0.3), r_start, n_r, radius, deg_per_col)
    # if the run is broken (ornate / low contrast), fall back to the wedge's long/short estimate
    length_used = length if length >= 0.25 else c['length']
    out.append({'theta': theta, 'length': length_used, 'run_length': length, 'longness': c['longness'],
                'width_px': width if width > 0 else c['width_px'], 'contrast': c['contrast'],
                'score': c['score'] * (0.5 + 0.5 * min(1., length / 0.6)), 'plateau_deg': c['plateau_deg']})
    if len(out) >= max_candidates:
      break
  return out, {'L': L, 'ex_in': winfo['ex_in'], 'r_start': r_start, 'thresh': thresh}
