"""Ball detection (background subtraction) and tracking (constant-velocity gating).

Works for a static camera. A learned detector (YOLO / TrackNet) can replace
`candidates_in_frame` later without touching the rest of the pipeline.
"""
import numpy as np
import cv2

from . import geometry as geo


def read_video(path, max_frames=2000):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, float(fps)


def search_mask(cam, size):
    """Image region where the ball can be: a box over the pitch, 0-3.5 m high."""
    w, h = size
    L = geo.PITCH_LEN
    corners = np.array([[x, y, z] for x in (-0.5, L + 1.0) for y in (-1.8, 1.8) for z in (0, 3.5)])
    front = cam.depth(corners) > 0.5
    uv = cam.project(corners[front])
    hull = cv2.convexHull(np.round(uv).astype(np.int32))
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, hull, 255)
    return m


def background(frames, step=2):
    sub = np.stack(frames[::step])
    return np.median(sub, axis=0).astype(np.int16)


def expected_radius(cam, uv):
    """Ball radius in px if it were at pitch height under pixel uv (rough, for gating)."""
    P = cam.backproject_to_height(np.atleast_2d(uv), geo.BALL_R)
    d = np.maximum(cam.depth(P), 1.0)
    return cam.K[0, 0] * geo.BALL_R / d


def candidates_in_frame(frame, bg, mask, cam, thr=18):
    diff = np.abs(frame.astype(np.int16) - bg).max(axis=2).astype(np.uint8)
    diff = cv2.GaussianBlur(diff, (3, 3), 0)
    diff[mask == 0] = 0
    _, bw = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area < 2:
            continue
        uv = cents[i]
        r = float(expected_radius(cam, uv)[0])
        # allow motion-blur streaks: long side up to ~12 ball diameters
        if area > max(60, 40 * np.pi * r * r) or max(ww, hh) > max(14, 24 * r):
            continue
        ys, xs = np.nonzero(lab[y:y + hh, x:x + ww] == i)
        wts = diff[y + ys, x + xs].astype(float)
        cu = (x + xs) @ wts / wts.sum()
        cv = (y + ys) @ wts / wts.sum()
        out.append((float(cu), float(cv), int(area), float(wts.max())))
    return out


def detect(frames, cam, thr=18):
    h, w = frames[0].shape[:2]
    mask = search_mask(cam, (w, h))
    bg = background(frames)
    return [candidates_in_frame(f, bg, mask, cam, thr) for f in frames]


def track(cands, max_miss=3, gate0=60.0):
    """Link candidates into tracks; return the best ball track as list of (frame, u, v)."""
    tracks = []  # each: dict(pts=[(k,u,v)], miss=int)
    for k, cs in enumerate(cands):
        used = set()
        for tr in tracks:
            if tr["miss"] > max_miss:
                continue
            pts = tr["pts"]
            kl, ul, vl = pts[-1]
            if len(pts) >= 2:
                k2, u2, v2 = pts[-2]
                vel = np.array([ul - u2, vl - v2]) / (kl - k2)
                if len(pts) >= 3:  # constant acceleration from last three
                    k3, u3, v3 = pts[-3]
                    vel_prev = np.array([u2 - u3, v2 - v3]) / (k2 - k3)
                    acc = (vel - vel_prev) / ((kl - k3) / 2)
                else:
                    acc = np.zeros(2)
                dk = k - kl
                pred = np.array([ul, vl]) + vel * dk + 0.5 * acc * dk * dk
                gate = 6.0 + 0.25 * np.linalg.norm(vel) * dk + 2.0 * dk
            else:
                pred = np.array([ul, vl])
                gate = gate0 * (k - kl)
            best, bd = None, gate
            for j, c in enumerate(cs):
                if j in used:
                    continue
                d = np.hypot(c[0] - pred[0], c[1] - pred[1])
                if d < bd:
                    best, bd = j, d
            if best is not None:
                used.add(best)
                pts.append((k, cs[best][0], cs[best][1]))
                tr["miss"] = 0
            else:
                tr["miss"] += 1
        for j, c in enumerate(cs):
            if j not in used:
                tracks.append(dict(pts=[(k, c[0], c[1])], miss=0))

    return stitch([t["pts"] for t in tracks])


def _extrap(pts, k, back=False):
    p = np.array(pts[:8] if back else pts[-8:], float)
    deg = 2 if len(p) >= 5 else 1
    cu = np.polyfit(p[:, 0], p[:, 1], deg)
    cv = np.polyfit(p[:, 0], p[:, 2], deg)
    vel = np.hypot(np.polyval(np.polyder(cu), p[-1, 0]), np.polyval(np.polyder(cv), p[-1, 0]))
    return np.array([np.polyval(cu, k), np.polyval(cv, k)]), vel


def stitch(tracklets, min_len=3, max_gap=30):
    """Join tracklets separated by occlusion gaps; return the longest consistent chain."""
    T = [t for t in tracklets if len(t) >= min_len]
    if not T:
        return []
    T.sort(key=lambda t: t[0][0])
    n = len(T)
    best = [len(t) for t in T]
    prev = [-1] * n
    for j in range(n):
        kb, ub, vb = T[j][0]
        for i in range(j):
            ka = T[i][-1][0]
            gap = kb - ka
            if gap < -4 or gap > max_gap or T[j][-1][0] <= ka:
                continue
            gap = max(gap, 1)
            pa, vela = _extrap(T[i], kb)
            pb, velb = _extrap(T[j], ka, back=True)
            da = np.hypot(pa[0] - ub, pa[1] - vb)
            db = np.hypot(pb[0] - T[i][-1][1], pb[1] - T[i][-1][2])
            gate = 6.0 + 0.35 * max(vela, velb) * gap
            if min(da, db) < gate and best[i] + len(T[j]) > best[j]:
                best[j] = best[i] + len(T[j])
                prev[j] = i
    j = int(np.argmax(best))
    parts = []
    while j >= 0:
        parts.append(T[j])
        j = prev[j]
    chain = []
    for p in reversed(parts):
        last = chain[-1][0] if chain else -1
        chain += [q for q in p if q[0] > last]
    return chain
