"""LBW decision: MCC Law 36 conditions with ICC DRS zones and umpire's call.

All lateral values are in world y; `right_handed` sets which side is off.
"""
from dataclasses import dataclass, asdict
from . import geometry as geo

HW = geo.WICKET_HALF_W
R = geo.BALL_R


@dataclass
class Inputs:
    right_handed: bool = True
    shot_offered: bool = True     # genuine attempt to play with the bat
    bat_first: bool = False       # ball hit bat before pad
    no_ball: bool = False
    on_field_out: bool = False    # on-field call, used for umpire's call
    drs_distance_rule: bool = True
    band_k: float = 2.0           # how many standard deviations count as "too close"


def _side(y, right_handed):
    return "off" if (y > 0) == right_handed else "leg"


def classify(pitch_y, impact, at_stumps, sd, inp: Inputs, pitch_x=None):
    out = {}
    k = inp.band_k

    # ---- pitching
    if pitch_y is None:
        out["pitching"] = "full toss"
    elif abs(pitch_y) <= HW:
        out["pitching"] = "in line"
    else:
        out["pitching"] = "outside " + _side(pitch_y, inp.right_handed)
    out["pitching_close"] = pitch_y is not None and abs(abs(pitch_y) - HW) < k * sd.get("pitch_y", 0)

    # ---- impact
    iy = impact[1]
    if abs(iy) <= HW:
        imp = "in line"
    elif abs(iy) <= HW + R:
        imp = "umpire's call"
    else:
        imp = "outside " + _side(iy, inp.right_handed)
    if imp == "umpire's call":
        imp_side = _side(iy, inp.right_handed)
    else:
        imp_side = None
    out["impact"] = imp
    out["impact_close"] = (abs(abs(iy) - HW) < k * sd.get("impact_y", 0)
                           or abs(abs(iy) - HW - R) < k * sd.get("impact_y", 0))

    # ---- wickets
    if at_stumps is None:
        wk = "missing"
        out["wickets_close"] = False
    else:
        sy, sz = at_stumps[1], at_stumps[2]
        hitting = abs(sy) <= HW + R and sz <= geo.STUMP_H + R
        centre_in = abs(sy) <= HW and sz <= geo.STUMP_H
        wk = "hitting" if centre_in else ("umpire's call" if hitting else "missing")
        dy = min(abs(abs(sy) - HW), abs(abs(sy) - HW - R))
        dz = min(abs(sz - geo.STUMP_H), abs(sz - geo.STUMP_H - R))
        out["wickets_close"] = (dy < k * sd.get("stumps_y", 0) and sz < geo.STUMP_H + R + k * sd.get("stumps_z", 0)) \
            or (dz < k * sd.get("stumps_z", 0) and abs(sy) < HW + R + k * sd.get("stumps_y", 0))
    out["wickets"] = wk

    # ---- distance rule (impact 3 m+ from stumps etc.)
    dist = geo.PITCH_LEN - impact[0]
    out["impact_distance_m"] = round(float(dist), 2)
    far = False
    if inp.drs_distance_rule:
        if dist >= 3.0:
            far = True
        elif dist > 2.5 and pitch_x is not None and (impact[0] - pitch_x) < 0.40:
            far = True
    out["distance_rule"] = far

    # ---- verdict (Law 36.1 + DRS thresholds)
    reasons = []
    if inp.no_ball:
        reasons.append("no-ball")
    if inp.bat_first:
        reasons.append("bat first")
    if out["pitching"] == "outside leg":
        reasons.append("pitched outside leg")
    if imp.startswith("outside"):
        if imp == "outside leg" or inp.shot_offered:
            reasons.append("impact outside line")
    if wk == "missing":
        reasons.append("missing stumps")

    ucall = []
    if imp == "umpire's call" and not (imp_side == "off" and not inp.shot_offered):
        ucall.append("impact")
    if wk == "umpire's call":
        ucall.append("wickets")

    if reasons:
        verdict = "NOT OUT"
    elif ucall:
        verdict = "UMPIRE'S CALL (" + ("OUT" if inp.on_field_out else "NOT OUT") + ")"
    elif far and not inp.on_field_out:
        verdict = "NOT OUT (distance rule, on-field call stands)"
    else:
        verdict = "OUT"
    out["reasons"] = reasons
    out["umpires_call_on"] = ucall
    out["verdict"] = verdict
    out["out"] = verdict.startswith("OUT") or (verdict.startswith("UMPIRE") and inp.on_field_out)

    # ---- our honesty flag: does the error band cross a line that matters?
    deciding = []
    if out["pitching_close"] and pitch_y is not None and _side(pitch_y, inp.right_handed) == "leg":
        deciding.append("pitching")
    if out["impact_close"]:
        deciding.append("impact")
    if out["wickets_close"]:
        deciding.append("wickets")
    out["too_close_to_call"] = deciding
    out["inputs"] = asdict(inp)
    return out
