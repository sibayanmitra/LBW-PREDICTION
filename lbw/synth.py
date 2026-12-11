"""Synthetic deliveries with exact ground truth, for testing the pipeline.

Physics: gravity + quadratic drag + optional swing before bounce, bounce with
restitution / friction / seam-or-spin deviation, pad impact, deflection.
Rendering: phone-like camera behind the bowler, motion blur from exposure time,
sensor noise, a moving bowler and a static batter as distractors.
"""
import json
import numpy as np
import cv2
from scipy.optimize import fsolve

from . import geometry as geo
from .camera import Camera

DT = 1 / 4000


def _accel(v, swing):
    sp = np.linalg.norm(v)
    return geo.G - geo.DRAG_K * sp * v + swing


def _step(p, v, swing, dt=DT):
    # RK4 on (p, v)
    def f(pv):
        p_, v_ = pv[:3], pv[3:]
        return np.r_[v_, _accel(v_, swing)]
    s = np.r_[p, v]
    k1 = f(s); k2 = f(s + dt / 2 * k1); k3 = f(s + dt / 2 * k2); k4 = f(s + dt * k3)
    s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s[:3], s[3:]


def fly_to_ground(p, v, swing, tmax=2.0):
    t = 0.0
    while t < tmax:
        p2, v2 = _step(p, v, swing)
        if p2[2] <= geo.BALL_R:
            # linear interpolate the exact touch
            a = (p[2] - geo.BALL_R) / (p[2] - p2[2])
            return t + a * DT, p + a * (p2 - p), v + a * (v2 - v)
        p, v, t = p2, v2, t + DT
    raise RuntimeError("never landed")


def sample_params(rng, kind=None):
    kind = kind or rng.choice(["pace", "spin"])
    if kind == "pace":
        speed = rng.uniform(115, 148) / 3.6
        rel = [rng.uniform(0.9, 1.4), rng.uniform(-0.6, 0.6), rng.uniform(1.95, 2.3)]
        length = rng.uniform(1.5, 9.0)
        dev = rng.uniform(-0.4, 0.4)
        e, mu = rng.uniform(0.45, 0.6), rng.uniform(0.8, 0.9)
        swing = rng.uniform(-2.0, 2.0)
    else:
        speed = rng.uniform(72, 92) / 3.6
        rel = [rng.uniform(0.9, 1.3), rng.uniform(-0.5, 0.5), rng.uniform(1.7, 2.0)]
        length = rng.uniform(1.0, 6.0)
        dev = rng.choice([-1, 1]) * rng.uniform(0.2, 1.6)
        e, mu = rng.uniform(0.4, 0.55), rng.uniform(0.75, 0.88)
        swing = rng.uniform(-0.8, 0.8)
    return dict(kind=str(kind), speed=float(speed), release=[float(x) for x in rel],
                bounce_x=float(geo.PITCH_LEN - length), bounce_y=float(rng.uniform(-0.45, 0.45)),
                dev=float(dev), e=float(e), mu=float(mu), swing=float(swing),
                pad_back=float(rng.uniform(0.25, 2.3)), pad_y=float(rng.uniform(-0.25, 0.25)))


def simulate(prm, fps=240, t_after=0.25):
    """Return dict with per-frame ball centres and ground truth."""
    p0 = np.array(prm["release"], float)
    swing = np.array([0, prm["swing"], 0.0])

    def miss(ang):
        th, ph = ang
        v = prm["speed"] * np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)])
        _, pb, _ = fly_to_ground(p0.copy(), v, swing)
        return [pb[0] - prm["bounce_x"], pb[1] - prm["bounce_y"]]

    th0 = np.arctan2(geo.BALL_R - p0[2], prm["bounce_x"] - p0[0])
    ph0 = np.arctan2(prm["bounce_y"] - p0[1], prm["bounce_x"] - p0[0])
    th, ph = fsolve(miss, [th0, ph0], xtol=1e-10)
    v0 = prm["speed"] * np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)])

    pad_x = geo.PITCH_LEN - prm["pad_back"]
    # integrate the whole flight on a fine grid
    ts, ps = [0.0], [p0.copy()]
    p, v, t = p0.copy(), v0.copy(), 0.0
    bounced, bounce, impact = False, None, None
    sw = swing.copy()
    while True:
        p2, v2 = _step(p, v, sw)
        t2 = t + DT
        if not bounced and p2[2] <= geo.BALL_R and p2[0] < pad_x:
            bounced = True
            bounce = dict(t=t2, p=p2.copy())
            v2 = np.array([v2[0] * prm["mu"], v2[1] * prm["mu"] + prm["dev"], -v2[2] * prm["e"]])
            p2[2] = geo.BALL_R
            sw = np.zeros(3)
        if p2[0] >= pad_x and impact is None:
            impact = dict(t=t2, p=p2.copy(), v=v2.copy())
            break
        p, v, t = p2, v2, t2
        ts.append(t); ps.append(p.copy())
        if t > 2.0:
            raise RuntimeError("no impact")

    # true continuation (Law 36.2.3: path continues as if not intercepted)
    q, w = impact["p"].copy(), impact["v"].copy()
    cont = [q.copy()]
    while q[0] < geo.PITCH_LEN + 0.3:
        q, w = _step(q, w, np.zeros(3))
        if q[2] < geo.BALL_R:  # would bounce again before the stumps
            q[2] = geo.BALL_R
            w = np.array([w[0] * prm["mu"], w[1], -w[2] * prm["e"]])
        cont.append(q.copy())
    cont = np.array(cont)
    i = np.searchsorted(cont[:, 0], geo.PITCH_LEN)
    a = (geo.PITCH_LEN - cont[i - 1, 0]) / (cont[i, 0] - cont[i - 1, 0])
    at_stumps = cont[i - 1] + a * (cont[i] - cont[i - 1])

    # deflection after the pad
    rng = np.random.default_rng(abs(hash(json.dumps(prm, sort_keys=True))) % 2**32)
    w = np.array([-0.15 * impact["v"][0], impact["v"][1] * 0.3 + rng.uniform(-2, 2), rng.uniform(-1, 2)])
    q, tt = impact["p"].copy(), impact["t"]
    while tt < impact["t"] + t_after:
        q, w = _step(q, w, np.zeros(3))
        if q[2] < geo.BALL_R:
            q[2] = geo.BALL_R; w[2] = -0.3 * w[2]
        tt += DT
        ts.append(tt); ps.append(q.copy())
    ts, ps = np.array(ts), np.array(ps)

    return dict(params=prm, fps=fps, t=ts, p=ps,
                bounce=None if bounce is None else dict(t=bounce["t"], p=bounce["p"].tolist()),
                impact=dict(t=impact["t"], p=impact["p"].tolist()),
                at_stumps=at_stumps.tolist(), pad_x=pad_x, cont=cont)


def ball_at(sim, t):
    i = np.clip(np.searchsorted(sim["t"], t), 1, len(sim["t"]) - 1)
    a = (t - sim["t"][i - 1]) / (sim["t"][i] - sim["t"][i - 1])
    return sim["p"][i - 1] + np.clip(a, 0, 1) * (sim["p"][i] - sim["p"][i - 1])


# ----------------------------------------------------------------- rendering
def default_camera(rng=None, size=(1920, 1080), f=None):
    rng = rng or np.random.default_rng(0)
    eye = [rng.uniform(-12, -7), rng.uniform(-0.4, 0.4), rng.uniform(2.6, 3.6)]
    target = [rng.uniform(9, 12), rng.uniform(-0.2, 0.2), 0.0]
    f = f or rng.uniform(1.1, 1.5) * size[0]  # phone main camera, light zoom
    return Camera.look_at(eye, target, f, size)


def _poly(cam, pts):
    return np.round(cam.project(np.array(pts)) * 16).astype(np.int32)


def _draw_static(cam, prm):
    w, h = cam.size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (70, 140, 60)  # outfield (BGR)
    L = geo.PITCH_LEN
    pitch = [(-2.5, 1.525, 0), (L + 2.5, 1.525, 0), (L + 2.5, -1.525, 0), (-2.5, -1.525, 0)]
    cv2.fillPoly(img, [_poly(cam, pitch)], (150, 190, 205), cv2.LINE_AA, shift=4)
    white = (245, 245, 245)

    def line(a, b, th=2):
        P = _poly(cam, [a, b])
        cv2.line(img, tuple(P[0]), tuple(P[1]), white, th, cv2.LINE_AA, shift=4)
    for xs in (0.0, L):
        sgn = 1 if xs == 0 else -1
        xp = xs + sgn * geo.POPPING
        line((xp, 1.83, 0), (xp, -1.83, 0), 3)                    # popping crease
        line((xs, 1.32, 0), (xs, -1.32, 0), 2)                     # bowling crease
        for yy in (geo.RETURN_Y, -geo.RETURN_Y):                   # return creases
            line((xp, yy, 0), (xs - sgn * 2.44, yy, 0), 2)
    def stumps(xs):
        for yy in (-0.1, 0.0, 0.1):
            base, top = (xs, yy, 0), (xs, yy, geo.STUMP_H)
            d = cam.depth(np.array([base]))[0]
            th = max(1, int(round(cam.K[0, 0] * 0.035 / d)))
            P = _poly(cam, [base, top])
            cv2.line(img, tuple(P[0]), tuple(P[1]), (190, 225, 240), th, cv2.LINE_AA, shift=4)
    stumps(L)
    # batter: a box standing at the pad position
    bx, by = prm and (geo.PITCH_LEN - prm["pad_back"]), (prm["pad_y"] if prm else 0)
    for (x0, x1, y0, y1, z0, z1, col) in [
        (bx + 0.05, bx + 0.35, by - 0.25, by + 0.25, 0.0, 0.55, (235, 235, 235)),   # pads
        (bx + 0.10, bx + 0.40, by - 0.25, by + 0.25, 0.55, 1.45, (120, 60, 30)),    # body
    ]:
        face = [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)]
        cv2.fillPoly(img, [_poly(cam, face)], col, cv2.LINE_AA, shift=4)
    stumps(0.0)
    return img


def render(sim, cam, path, exposure=1 / 1000, noise=3.0, ball_bgr=(240, 240, 240), seed=0):
    rng = np.random.default_rng(seed)
    fps = sim["fps"]
    t_end = sim["t"][-1]
    n = int(t_end * fps) + 1
    static = _draw_static(cam, sim["params"]).astype(np.float32)
    w, h = cam.size
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    sub = 8
    noise_bank = [rng.normal(0, noise, (h, w, 3)).astype(np.float32) for _ in range(6)]
    for k in range(n):
        frame = static.copy()
        tk = k / fps
        # bowler: a dark blob walking through the crease area early on
        if tk < 0.35:
            bxp = (0.3 + 3.0 * tk, 0.5 - 1.5 * tk, 0.9)
            P = cam.project(np.array([bxp]))[0]
            d = cam.depth(np.array([bxp]))[0]
            rad = cam.K[0, 0] * 0.35 / d
            cv2.ellipse(frame, (int(P[0]), int(P[1])), (int(rad * 0.6), int(rad * 2.2)), 0, 0, 360,
                        (40, 40, 60), -1, cv2.LINE_AA)
        tss = [tk + (s / sub - 0.5) * exposure for s in range(sub)]
        tss = [x for x in tss if 0 <= x <= t_end]
        if tss:
            Q = np.array([ball_at(sim, x) for x in tss])
            Ps = cam.project(Q)
            rs = cam.K[0, 0] * geo.BALL_R / cam.depth(Q)
            x0 = int(max(0, np.floor((Ps[:, 0] - rs).min()) - 3)); x1 = int(min(w, np.ceil((Ps[:, 0] + rs).max()) + 3))
            y0 = int(max(0, np.floor((Ps[:, 1] - rs).min()) - 3)); y1 = int(min(h, np.ceil((Ps[:, 1] + rs).max()) + 3))
            if x1 > x0 and y1 > y0:
                mask = np.zeros((y1 - y0, x1 - x0), np.float32)
                for P, r in zip(Ps, rs):
                    m = np.zeros_like(mask, np.uint8)
                    cv2.circle(m, (int(round((P[0] - x0) * 16)), int(round((P[1] - y0) * 16))),
                               int(round(r * 16)), 255, -1, cv2.LINE_AA, shift=4)
                    mask += m.astype(np.float32) / 255 / sub
                roi = frame[y0:y1, x0:x1]
                frame[y0:y1, x0:x1] = roi * (1 - mask[..., None]) + np.array(ball_bgr, np.float32) * mask[..., None]
        frame += noise_bank[k % len(noise_bank)]
        vw.write(np.clip(frame, 0, 255).astype(np.uint8))
    vw.release()
    return n


def calib_taps(cam, rng=None, px_noise=1.5):
    """Where a user would tap the calibration points (with finger error)."""
    rng = rng or np.random.default_rng(1)
    out = {}
    for name, P in geo.CALIB_POINTS.items():
        uv = cam.project(np.array([P]))[0] + rng.normal(0, px_noise, 2)
        out[name] = [float(uv[0]), float(uv[1])]
    return out
