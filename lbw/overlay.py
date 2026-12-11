"""Draw the result on the clip: seen path, predicted path, verdict panel, pitch map.

    python -m lbw.overlay clip.mp4 taps.json out.mp4
"""
import os
import subprocess

import cv2
import numpy as np

from . import geometry as geo

YELLOW = (0, 215, 255)
RED = (40, 40, 230)
GREEN = (60, 190, 60)
WHITE = (245, 245, 245)
DARK = (25, 25, 25)


def _poly(img, cam, P, color, thick):
    if P is None or len(P) < 2:
        return
    uv = cam.project(np.asarray(P, float))
    cv2.polylines(img, [np.round(uv * 16).astype(np.int32)], False, color, thick, cv2.LINE_AA, shift=4)


def _wicket(img, cam, color=WHITE):
    x = geo.PITCH_LEN
    for y in (-geo.WICKET_HALF_W, 0.0, geo.WICKET_HALF_W):
        _poly(img, cam, [[x, y, 0], [x, y, geo.STUMP_H]], color, 2)
    _poly(img, cam, [[x, -geo.WICKET_HALF_W, geo.STUMP_H], [x, geo.WICKET_HALF_W, geo.STUMP_H]], color, 2)


def _ball(img, cam, p, color, fill=False):
    uv = cam.project(np.asarray([p], float))[0]
    r = cam.K[0, 0] * geo.BALL_R / cam.depth(np.asarray([p], float))[0]
    cv2.circle(img, (int(uv[0] * 16), int(uv[1] * 16)), max(int(r * 16), 32), color,
               -1 if fill else 2, cv2.LINE_AA, shift=4)


def _tone(label):
    if label in ("in line", "hitting"):
        return GREEN
    if label.startswith("umpire"):
        return YELLOW
    return RED


def _panel(img, dec, scale):
    rows = [("PITCHING", dec["pitching"]), ("IMPACT", dec["impact"]), ("WICKETS", dec["wickets"])]
    x0, y0 = int(30 * scale), int(30 * scale)
    w, h = int(470 * scale), int((70 + 52 * len(rows) + 70) * scale)
    over = img.copy()
    cv2.rectangle(over, (x0, y0), (x0 + w, y0 + h), DARK, -1)
    cv2.addWeighted(over, 0.75, img, 0.25, 0, img)
    f = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(img, "BALL TRACKING", (x0 + int(18 * scale), y0 + int(42 * scale)), f, 0.9 * scale, WHITE, 2, cv2.LINE_AA)
    y = y0 + int(95 * scale)
    for k, v in rows:
        cv2.putText(img, k, (x0 + int(18 * scale), y), f, 0.75 * scale, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(img, v.upper(), (x0 + int(190 * scale), y), f, 0.75 * scale, _tone(v), 2, cv2.LINE_AA)
        y += int(52 * scale)
    verdict = dec["verdict"]
    col = RED if dec["out"] else GREEN
    if dec.get("too_close_to_call"):
        verdict += "  (close)"
    cv2.putText(img, verdict, (x0 + int(18 * scale), y + int(18 * scale)), f, 0.85 * scale, col, 2, cv2.LINE_AA)


def _pitch_map(img, fit, scale):
    """Top-down view: bowler at the top, batter at the bottom."""
    H, W = img.shape[:2]
    mh, mw = int(420 * scale), int(150 * scale)
    x0, y0 = W - mw - int(30 * scale), H - mh - int(30 * scale)
    over = img.copy()
    cv2.rectangle(over, (x0, y0), (x0 + mw, y0 + mh), (60, 120, 160), -1)
    cv2.addWeighted(over, 0.8, img, 0.2, 0, img)
    sx = mh / 21.0
    sy = mw / 3.2

    def P(x, y):
        return int(x0 + mw / 2 - y * sy), int(y0 + (x + 0.4) * sx)
    for x in (geo.POPPING, geo.PITCH_LEN - geo.POPPING):
        cv2.line(img, P(x, -1.32), P(x, 1.32), WHITE, 1, cv2.LINE_AA)
    # wicket-to-wicket corridor
    cv2.rectangle(img, P(0, -geo.WICKET_HALF_W), P(geo.PITCH_LEN, geo.WICKET_HALF_W), (150, 190, 210), 1)
    for x in (0, geo.PITCH_LEN):
        cv2.line(img, P(x, -geo.WICKET_HALF_W), P(x, geo.WICKET_HALF_W), WHITE, 2)
    seen = fit.path_seen
    pts = np.array([P(p[0], p[1]) for p in seen], np.int32)
    cv2.polylines(img, [pts], False, YELLOW, 2, cv2.LINE_AA)
    if fit.path_pred is not None and len(fit.path_pred) > 1:
        pts = np.array([P(p[0], p[1]) for p in fit.path_pred], np.int32)
        cv2.polylines(img, [pts], False, RED, 2, cv2.LINE_AA)
    if fit.pitch is not None:
        cv2.circle(img, P(*fit.pitch), max(3, int(5 * scale)), WHITE, -1, cv2.LINE_AA)
    cv2.circle(img, P(fit.impact[0], fit.impact[1]), max(3, int(5 * scale)), (255, 160, 60), -1, cv2.LINE_AA)


def _zoom_box(cam, size):
    """Image box around the batter's end, a little wider than the action."""
    W, H = size
    pts = np.array([[x, y, z] for x in (15.5, 20.6) for y in (-1.3, 1.3) for z in (0.0, 1.6)])
    uv = cam.project(pts)
    x0, y0 = uv.min(0)
    x1, y1 = uv.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w = max(x1 - x0, (y1 - y0) * 16 / 9) * 1.1
    h = w * 9 / 16
    x0, y0 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
    x1, y1 = int(min(W, cx + w / 2)), int(min(H, cy + h / 2))
    return x0, y0, x1, y1


def _inset(img, box, scale):
    """Paste an enlarged view of `box` in the top-right corner."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return
    iw = int(W * 0.42)
    ih = int(iw * crop.shape[0] / crop.shape[1])
    big = cv2.resize(crop, (iw, ih), interpolation=cv2.INTER_CUBIC)
    m = int(30 * scale)
    X0 = W - iw - m
    img[m:m + ih, X0:X0 + iw] = big
    cv2.rectangle(img, (X0, m), (X0 + iw, m + ih), WHITE, 2)
    cv2.rectangle(img, (x0, y0), (x1, y1), WHITE, 1)


def render(video_path, result, out_path, hold_s=3.0, slow=1):
    """Write an overlay video. `slow` repeats frames to slow the clip down."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    cam, fit, dec, fps = result["camera"], result["fit"], result["decision"], result["fps"]
    H, W = frames[0].shape[:2]
    scale = W / 1920
    tr = fit.track
    used = fit.track[fit.used]
    imp_frame = int(used[-1, 0])
    out_fps = 30
    box = _zoom_box(cam, (W, H))
    tmp = out_path + ".raw.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))
    for k, fr in enumerate(frames[: imp_frame + 1]):
        img = fr.copy()
        pts = used[used[:, 0] <= k]
        for u, v in pts[-60:, 1:3]:
            cv2.circle(img, (int(u * 16), int(v * 16)), int(2 * scale * 16), YELLOW, -1, cv2.LINE_AA, shift=4)
        _inset(img, box, scale)
        for _ in range(slow):
            vw.write(img)
    base = frames[imp_frame].copy()
    pred = fit.path_pred if fit.path_pred is not None else np.zeros((0, 3))
    n_anim = int(1.2 * out_fps)
    for j in range(n_anim + int(hold_s * out_fps)):
        img = base.copy()
        _poly(img, cam, fit.path_seen, YELLOW, 2)
        if len(pred) > 1:
            m = max(2, int(len(pred) * min(1.0, (j + 1) / n_anim)))
            _poly(img, cam, pred[:m], RED, 2)
        _wicket(img, cam)
        if fit.pitch is not None:
            _ball(img, cam, [fit.pitch[0], fit.pitch[1], geo.BALL_R], WHITE)
        _ball(img, cam, fit.impact, (255, 160, 60))
        if j >= n_anim and fit.at_stumps is not None:
            _ball(img, cam, fit.at_stumps, RED, fill=True)
        _inset(img, box, scale)
        if j >= n_anim:
            _panel(img, dec, scale)
            _pitch_map(img, fit, scale)
        vw.write(img)
    vw.release()
    # browsers and phones want H.264
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-vf", "scale=1280:-2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart",
                        out_path], check=True)
        os.remove(tmp)
    except Exception:
        os.replace(tmp, out_path)
    return out_path


if __name__ == "__main__":
    import json
    import sys
    from . import pipeline
    clip, taps_json, out = sys.argv[1:4]
    taps = {k: tuple(v) for k, v in json.load(open(taps_json)).items()}
    render(clip, pipeline.run(clip, taps), out)
