"""Time <-> hand-angle helpers shared by every method.

Conventions
  * time t is minutes on a 12-hour dial, 0..719 (0 = 12:00); may be fractional
  * angles are degrees clockwise from 12 o'clock, 0..360
  * hour hand angle  = 30 h + m / 2 = t / 2
  * minute hand angle = 6 m          = 6 (t mod 60)
"""
import numpy as np


def wrap180(x):
  """Wrap an angle difference to [-180, 180)."""
  return (np.asarray(x) + 180.) % 360. - 180.


def circ(a, period=720):
  """Circular distance of a difference a, for a period (720 minutes by default)."""
  a = np.mod(a, period)
  return np.minimum(a, period - a)


def hour_angle(t):
  return np.mod(np.asarray(t, dtype=float) / 2., 360.)


def minute_angle(t):
  return np.mod(np.asarray(t, dtype=float), 60.) * 6.


def hand_angles(t):
  return hour_angle(t), minute_angle(t)


def to_min(s):
  """'H:MM' (12 shown for hour 0) -> minutes 0..719; anything else -> None."""
  if not isinstance(s, str) or ':' not in s:
    return None
  h, m = s.split(':')[:2]
  return (int(h) % 12) * 60 + int(m)


def fmt(t):
  t = int(round(float(t))) % 720
  h = t // 60
  return '{}:{:02d}'.format(12 if h == 0 else h, t % 60)


# --- transforms of a true time (what the clock would read if the image were transformed) ---

def mirrored(t): return (720 - t) % 720
def upside_down(t): return (t + 390) % 720
def vertical_flip(t): return (390 - t) % 720
def rot_cw(t): return (t + 195) % 720
def rot_ccw(t): return (t - 195) % 720


def swap(t):
  """Time read when the hour and minute hands exchange roles (TickTockVQA, Choi et al. 2026):
  the old minute hand (6m deg) becomes the hour hand, the old hour hand (t/2 deg) the minute hand.
  h_new = floor(theta_m / 30), m_new = theta_h / 6 mod 60."""
  t = np.asarray(t, dtype=float)
  theta_h, theta_m = hand_angles(t)
  return np.mod(np.floor(theta_m / 30.) * 60. + np.mod(theta_h / 6., 60.), 720.)


def swap_err(p, t):
  """Distance of prediction p to the swapped reading of t (also tries the rounded hour,
  because the hour digit is ambiguous near a boundary)."""
  t = np.asarray(t, dtype=float)
  theta_h, theta_m = hand_angles(t)
  alt = np.mod(np.mod(np.round(theta_m / 30.), 12) * 60. + np.mod(theta_h / 6., 60.), 720.)
  return np.minimum(circ(p - swap(t)), circ(p - alt))


def decode_angles(theta_h, theta_m):
  """Proposal Algorithm 1 for one fixed assignment.
  Returns (t, residual_deg): t in minutes (rounded, 0..719), residual = wrap(theta_h - (30h + m/2))."""
  m = np.mod(theta_m, 360.) / 6.
  h = np.mod(np.round(np.mod(theta_h, 360.) / 30. - m / 60.), 12)
  r = wrap180(theta_h - (30. * h + m / 2.))
  t = np.mod(np.round(60. * h + m), 720)
  return t, r
