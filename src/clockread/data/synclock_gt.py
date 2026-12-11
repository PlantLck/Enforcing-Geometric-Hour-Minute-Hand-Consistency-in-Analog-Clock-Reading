"""SynClock with ground truth for the geometric reader.

A copy of SynClock.gen_clock (the original file is left unchanged) that additionally returns
the exact drawn hand angles, the hub position and dial radius, the homography, and that takes a
difficulty level so the algorithmic reader can be evaluated on a controlled ladder.

Differences from the original generator, all deliberate:
  * the label carries minute 60 into the next hour (the original relabels minute 60 as 0 without
    incrementing the hour while drawing the hand at the next hour: ~1.6% of labels are 1 h off);
  * `t_true` is the exact time the hands show (including the second-hand offset on the minute
    hand); `t_label` is that time floored to a whole minute;
  * features are switched on by level instead of always being random.

Levels
  0 clean      upright, fronto-parallel, hour + minute hands only, no artefacts
  1 hands      + second hand and alarm hand with the original probabilities
  2 homography + random perspective warp (as in the original)
  3 artefacts  + hand shadows and random lines (as in the original)
  4 degraded   + blur, noise, colour jitter and down/up-scaling (as ClockSyn augmentation)
"""
import math
import random

import cv2
import numpy as np

from SynClock import truefalse, intminmax, minmax, rand_colour, get_coordinates, draw_line, draw_random_lines

LEVELS = ['clean', 'hands', 'homography', 'artefacts', 'degraded']


def gen_clock_gt(level=0, seed=None, force=None):
  """force: dict overriding individual factors (see FACTORS in run_factors.py)."""
  F = (lambda k, v: force[k] if (force and k in force) else v)
  if seed is not None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
  use_extra_hands = level >= 1
  use_homography = F('homography', level >= 2)
  use_artefacts = F('artefacts', level >= 3)
  degrade = F('degrade', level >= 4)

  H = W = 448
  h = 392
  w = h
  canvas_background_colour = rand_colour(p_gray=0.2)

  use_rectangle_clock = F('rect_clock', truefalse(0.25))
  clock_center_coordinates = (h // 2, w // 2)
  clock_border_thickness = intminmax(0, 60)
  clock_radius = (min(h, w) // 2 - clock_border_thickness // 2 - 1)
  clock_background_colour = F('dial_colour', rand_colour(p_light=0.8) if truefalse(0.7) else rand_colour(p_gray=0.2))
  clock_border_colour = rand_colour(p_gray=0)

  use_rectangle_tick = truefalse(0.6) if use_rectangle_clock else False
  use_minute_tick = F('minute_ticks', truefalse(0.8))
  tick_gap = intminmax(0, 15)
  tick_length = intminmax(1, 10)
  tick_thickness = intminmax(1, 10)
  tick_colour = rand_colour(p_dark=0.5, p_gray=0.2)
  tick_h_gap = tick_gap
  tick_h_length = intminmax(tick_length, 15)
  tick_h_thickness = intminmax(tick_thickness, 15)
  tick_h_colour = tick_colour if truefalse(0.8) else rand_colour(p_dark=0.5, p_gray=0.2)

  use_numerals = F('numerals', truefalse(0.8))
  use_roman = F('roman', truefalse(0.3))
  num_font = intminmax(0, 7)
  num_font_scale = F('numeral_scale', minmax(0.5, 2))
  num_font_thickness = intminmax(1, 4)
  num_colour = tick_colour if truefalse(0.8) else rand_colour(p_dark=0.5, p_gray=0.2)
  num_gap = intminmax(10, 40)

  use_alarm_hand = F('alarm_hand', use_extra_hands and truefalse(0.4))
  time_alarm = minmax(0, 1)
  alarm_scale = minmax(0.2, 0.5)
  alarm_back_scale = minmax(-0.1, 0)
  alarm_colour = rand_colour(p_light=0.25, p_gray=0.25, p_dark=0.25)
  alarm_thickness = intminmax(1, 5)

  use_second_hand = F('second_hand', use_extra_hands and truefalse(0.5))
  time_hour = intminmax(0, 11)
  time_minute = intminmax(0, 59)
  time_second = intminmax(0, 59) if (use_extra_hands or use_second_hand) else 0
  sec_scale = minmax(0.8, 0.95)
  sec_back_scale = 0 if truefalse(0.3) else minmax(-0.3, 0)
  sec_colour = rand_colour(p_red=0.4, p_gray=0.15, p_dark=0.2)
  sec_thickness = intminmax(1, 5)

  min_arrowed = truefalse(0.5)
  min_arrow_scale = minmax(0.3, 1)
  min_tip_length = minmax(0.1, 0.2)
  min_scale = F('minute_len', minmax(0.6, sec_scale))
  min_back_scale = 0 if truefalse(0.3) else minmax(-0.3, 0)
  min_colour = F('hand_colour', rand_colour(p_dark=0.9))
  min_thickness = F('minute_thick', intminmax(5, 12))

  hr_arrowed = min_arrowed
  hr_arrow_scale = min_arrow_scale
  hr_scale = F('hour_len', minmax(0.3, min_scale))
  hr_tip_length = min_tip_length * min_scale / hr_scale
  hr_back_scale = 0 if truefalse(0.3) else minmax(-0.15, 0)
  hr_colour = F('hand_colour', min_colour if truefalse(0.8) else rand_colour(p_dark=0.9))
  hr_thickness = F('hour_thick', intminmax(min_thickness, 18))

  use_circle_border = truefalse(0.5)
  circle_radius = intminmax(8, 12)
  circle_colour = rand_colour(p_dark=0.5)
  circle_border_colour = rand_colour(p_dark=0.1)
  circle_border_thickness = intminmax(1, 3)

  img = np.zeros((h, w, 3), np.uint8)
  img[:] = canvas_background_colour

  hr_shadow = min_shadow = sec_shadow = alarm_shadow = False
  num_random_lines = 0
  if use_artefacts:
    hr_shadow, min_shadow, sec_shadow, alarm_shadow = [F('shadows', truefalse(0.5)) for _ in range(4)]
    num_random_lines = F('random_lines', intminmax(0, 5))

  if not use_rectangle_clock:
    img = cv2.circle(img, clock_center_coordinates, clock_radius, clock_background_colour, cv2.FILLED)
    img = cv2.circle(img, clock_center_coordinates, clock_radius, clock_border_colour, clock_border_thickness)
  else:
    img = cv2.rectangle(img, (0, 0), (h, w), clock_background_colour, cv2.FILLED)
    img = cv2.rectangle(img, (0, 0), (h, w), clock_border_colour, clock_border_thickness)

  cy, cx = clock_center_coordinates
  r = clock_radius
  a = np.arange(60) * 6
  acos = np.cos(a * math.pi / 180)
  asin = np.sin(a * math.pi / 180)
  if use_rectangle_tick:
    atan = np.tan(a * math.pi / 180)
    acos[0:8] = 1; acos[23:38] = -1; acos[53:] = 1
    asin[0:8] = atan[0:8]; asin[23:38] = atan[23:38]; asin[53:] = atan[53:]
    asin[8:23] = -1; asin[38:53] = 1
    acos[8:23] = 1 / atan[8:23]; acos[38:53] = 1 / atan[38:53]
  x1 = np.rint(cx + (r - clock_border_thickness - tick_gap) * acos).astype(int)
  y1 = np.rint(cy + (r - clock_border_thickness - tick_gap) * asin).astype(int)
  x2 = np.rint(cx + (r - clock_border_thickness - tick_gap - tick_length) * acos).astype(int)
  y2 = np.rint(cy + (r - clock_border_thickness - tick_gap - tick_length) * asin).astype(int)
  h_x1 = np.rint(cx + (r - clock_border_thickness - tick_h_gap) * acos).astype(int)
  h_y1 = np.rint(cy + (r - clock_border_thickness - tick_h_gap) * asin).astype(int)
  h_x2 = np.rint(cx + (r - clock_border_thickness - tick_h_gap - tick_h_length) * acos).astype(int)
  h_y2 = np.rint(cy + (r - clock_border_thickness - tick_h_gap - tick_h_length) * asin).astype(int)
  for i in range(len(a)):
    if i % 5 == 0:
      img = cv2.line(img, (h_x1[i], h_y1[i]), (h_x2[i], h_y2[i]), tick_h_colour, tick_h_thickness)
    elif use_minute_tick:
      img = cv2.line(img, (x1[i], y1[i]), (x2[i], y2[i]), tick_colour, tick_thickness)

  if use_numerals:
    num_texts = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3]
    if use_roman:
      num_texts = ['III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII', 'I', 'II', 'III']
    a2 = np.arange(12) * 30
    acos2 = np.cos(a2 * math.pi / 180)
    asin2 = np.sin(a2 * math.pi / 180)
    if use_rectangle_tick:
      atan2 = np.tan(a2 * math.pi / 180)
      acos2[[0, 1, 11]] = 1; acos2[[5, 6, 7]] = -1
      asin2[[0, 1, 11]] = atan2[[0, 1, 11]]; asin2[[5, 6, 7]] = -atan2[[5, 6, 7]]
      asin2[[2, 3, 4]] = 1; asin2[[8, 9, 10]] = -1
      acos2[[2, 3, 4]] = 1 / atan2[[2, 3, 4]]; acos2[[8, 9, 10]] = -1 / atan2[[8, 9, 10]]
    tx = np.rint(cx + (r - clock_border_thickness - tick_h_gap - tick_h_length - num_gap) * acos2).astype(int)
    ty = np.rint(cy + (r - clock_border_thickness - tick_h_gap - tick_h_length - num_gap) * asin2).astype(int)
    for i in range(12):
      textsize = cv2.getTextSize(str(num_texts[i]), num_font, num_font_scale, num_font_thickness)[0]
      cv2.putText(img, str(num_texts[i]), (tx[i] - textsize[0] // 2, ty[i] + textsize[1] // 2),
                  num_font, num_font_scale, num_colour, num_font_thickness)

  if use_alarm_hand:
    source, dest = get_coordinates(cx, cy, r, alarm_scale, alarm_back_scale, time_alarm * 360)
    img = draw_line(img, source, dest, alarm_colour, alarm_thickness, shadow=alarm_shadow)

  if use_second_hand:
    source, dest = get_coordinates(cx, cy, r, sec_scale, sec_back_scale, time_second * 6 - 90)
    img = draw_line(img, source, dest, sec_colour, sec_thickness, shadow=sec_shadow)

  minute = time_minute + time_second / 60.
  theta_m = (minute * 6.) % 360.                    # clockwise from 12
  source, dest = get_coordinates(cx, cy, r, min_scale, min_back_scale, minute * 6 - 90)
  img = draw_line(img, source, dest, min_colour, min_thickness, min_arrowed, min_arrow_scale, min_tip_length,
                  shadow=min_shadow)

  hour = time_hour + minute / 60.
  theta_h = (hour * 30.) % 360.
  source, dest = get_coordinates(cx, cy, r, hr_scale, hr_back_scale, hour * 30 - 90)
  img = draw_line(img, source, dest, hr_colour, hr_thickness, hr_arrowed, hr_arrow_scale, hr_tip_length,
                  shadow=hr_shadow)

  if use_artefacts:
    img = draw_random_lines(img, cx, cy, circle_radius, r, num=num_random_lines)

  img = cv2.circle(img, clock_center_coordinates, circle_radius, circle_colour, cv2.FILLED)
  if use_circle_border:
    img = cv2.circle(img, clock_center_coordinates, circle_radius, circle_border_colour, circle_border_thickness)

  IMG = np.zeros((H, W, 3), np.uint8)
  IMG[:] = canvas_background_colour
  Iy = (H - h) // 2
  Ix = (W - w) // 2
  IMG[Iy:Iy + h, Ix:Ix + w, :] = img
  img = IMG
  hub = np.array([cx + Ix, cy + Iy], dtype=np.float64)

  M = np.eye(3)
  if use_homography:
    points = np.array(((Ix, Iy), (Ix + w, Iy), (Ix, Iy + h), (Ix + w, Iy + h)), dtype=np.float32)
    purturb = np.random.randint(-Ix * 4, Ix * 4 + 1, (4, 2)).astype(np.float32)
    M = cv2.getPerspectiveTransform(points, points + purturb)
    img = cv2.warpPerspective(img, M, (H, W), borderValue=canvas_background_colour)

  # controlled single-factor degradations (only via force)
  tilt = F('tilt_deg', 0.)
  if tilt:
    # foreshortening about the horizontal axis through the hub (no in-plane rotation)
    c = np.cos(np.deg2rad(tilt))
    T = np.array([[1, 0, 0], [0, c, hub[1] * (1 - c)], [0, 0, 1.]])
    img = cv2.warpPerspective(img, T, (W, H), borderValue=canvas_background_colour)
    M = T @ M
  rot = F('rotation_deg', 0.)
  if rot:
    Rm = np.vstack([cv2.getRotationMatrix2D((float(hub[0]), float(hub[1])), -rot, 1.0), [0, 0, 1]])
    img = cv2.warpPerspective(img, Rm, (W, H), borderValue=canvas_background_colour)
    M = Rm @ M
  if F('blur_k', 0):
    k = int(F('blur_k', 0))
    img = cv2.blur(img, (k, k))
  if F('noise', 0):
    img = np.clip(img.astype(np.float64) + F('noise', 0) * np.random.uniform(-1, 1, img.shape), 0, 255).astype(np.uint8)
  if F('resolution_px', 0):
    sz = int(F('resolution_px', 0))
    img = cv2.resize(cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA), (W, H))

  if degrade:
    img = img.astype(np.float64)
    img = np.stack([img[:, :, c] * np.random.uniform(0.9, 1.1) for c in range(3)], 2)
    if random.random() < 0.5:
      k = np.random.randint(1, 10)
      img = cv2.blur(img, (k, k))
    if random.random() < 0.5:
      img = img + 10 * np.random.uniform(-1.0, 1.0, img.shape)
    if random.random() < 0.5:
      sz = np.random.randint(64, 224)
      img = cv2.resize(cv2.resize(np.clip(img, 0, 255), (sz, sz)), (W, H))
    img = np.clip(img, 0, 255).astype(np.uint8)

  t_true = (time_hour * 60 + minute) % 720
  return {
      'img': img,                       # 448x448x3 uint8 (colours are random; treat as RGB)
      't_label': int(math.floor(t_true + 1e-9)) % 720,
      't_true': t_true,
      'theta_h': theta_h, 'theta_m': theta_m,
      'theta_s': (time_second * 6.) % 360. if use_second_hand else None,
      'hub': hub,                       # in the unwarped 448 canvas
      'radius': float(r),
      'M': M,                           # canvas -> image homography (identity below level 2)
      'hour_len': hr_scale, 'minute_len': min_scale,
      'hour_thick': hr_thickness, 'minute_thick': min_thickness,
      'rect_clock': use_rectangle_clock, 'level': level,
  }
