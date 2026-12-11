"""Pitch geometry and physical constants (MCC Laws 6-8, ball Law 4).

World frame (metres):
  x : along the pitch, 0 at the bowler's stump line, 20.12 at the batter's stump line
  y : lateral, positive to the bowler's LEFT (a right-hander's off side)
  z : up, 0 on the pitch surface
"""
import numpy as np

PITCH_LEN = 20.12            # stump line to stump line (22 yards)
POPPING = 1.22               # popping crease in front of stump line
RETURN_Y = 1.32              # return crease each side of the middle stump line
STUMP_H = 0.7112             # top of stumps (bottom of bails) above the pitch
WICKET_HALF_W = 0.2286 / 2   # outside edge to outside edge = 22.86 cm
BALL_R = 0.036               # men's ball, circumference ~22.6 cm
G = np.array([0.0, 0.0, -9.81])
# Quadratic drag factor k = 0.5*rho*Cd*A/m  (rho 1.2, Cd ~0.45, A = pi r^2, m 0.16)
DRAG_K = 0.5 * 1.2 * 0.45 * np.pi * BALL_R ** 2 / 0.16

BAT_X = PITCH_LEN            # batter's stump line
BAT_CREASE_X = PITCH_LEN - POPPING
BOWL_CREASE_X = POPPING

# Points a user taps (or a keypoint model finds) for calibration.
CALIB_POINTS = {
    "bowl_left":  (BOWL_CREASE_X,  RETURN_Y, 0.0),
    "bowl_right": (BOWL_CREASE_X, -RETURN_Y, 0.0),
    "bat_left":   (BAT_CREASE_X,   RETURN_Y, 0.0),
    "bat_right":  (BAT_CREASE_X,  -RETURN_Y, 0.0),
    "bowl_stump_top": (0.0, 0.0, STUMP_H),
    "bat_stump_top":  (PITCH_LEN, 0.0, STUMP_H),
}
CALIB_ORDER = list(CALIB_POINTS)


def off_sign(right_handed: bool) -> float:
    """+1 if the off side is +y (right-hander), -1 for a left-hander."""
    return 1.0 if right_handed else -1.0
