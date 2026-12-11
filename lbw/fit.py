"""Segment a 2D ball track and fit a 3D path from one calibrated camera.

Segments: pre-bounce, post-bounce, post-impact (after the pad). The 3D model is
gravity plus quadratic drag (closed-form along the direction of travel), with
optional lateral swing before the bounce. The bounce point is pinned to the
pitch surface, which is what makes one camera enough.
"""
import itertools
import numpy as np
from scipy.optimize import least_squares

from . import geometry as geo

K_DRAG = geo.DRAG_K
TAU_PX = 3.0
# bounce priors (pitch friction and restitution); deliberately loose
MU0, MU_SD = 0.84, 0.07
E0, E_SD = 0.50, 0.15
PRIOR_W = 2.0
GZ = 9.81


# ----------------------------------------------------------------- 2D segmentation
def _sse_quad(t, uv):
    if len(t) < 4:
        return np.inf
    A = np.c_[np.ones_like(t), t, t * t]
    coef, res, *_ = np.linalg.lstsq(A, uv, rcond=None)
    r = uv - A @ coef
    return float((r ** 2).sum())


def kink_scores(t, uv, w=0.03, min_pts=4):
    """How much better two quadratics fit than one around each point (time window w s)."""
    n = len(t)
    sc = np.zeros(n)
    for i in range(n):
        L = (t >= t[i] - w) & (t <= t[i])
        R = (t >= t[i]) & (t <= t[i] + w)
        B = L | R
        if L.sum() < min_pts or R.sum() < min_pts:
            continue
        sc[i] = _sse_quad(t[B] - t[i], uv[B]) - _sse_quad(t[L] - t[i], uv[L]) - _sse_quad(t[R] - t[i], uv[R])
    return sc


def breakpoints(t, uv, top=10):
    sc = kink_scores(t, uv)
    order = np.argsort(-sc)
    picked = []
    for i in order:
        if sc[i] <= 1.0 or len(picked) >= top:
            break
        if all(abs(t[i] - t[j]) > 0.009 for j in picked):
            picked.append(int(i))
    return sorted(picked)


# ----------------------------------------------------------------- 3D model
def _L(tau, v):
    s = np.linalg.norm(v)
    arg = np.maximum(1 + K_DRAG * s * tau, 1e-3)
    return np.log(arg) / (K_DRAG * s)


def pos_from(p0, v0, tau, swing=0.0):
    """Position tau seconds after (or before, tau<0) being at p0 with velocity v0."""
    tau = np.asarray(tau, float)
    Lt = _L(tau, v0)
    P = p0[None, :] + v0[None, :] * Lt[:, None]
    P[:, 2] -= 0.5 * GZ * tau ** 2
    P[:, 1] += 0.5 * swing * tau ** 2
    return P


def vel_from(v0, tau):
    s = np.linalg.norm(v0)
    f = 1.0 / (1 + K_DRAG * s * tau)
    v = v0 * f
    v = v.copy()
    v[2] -= GZ * tau
    return v


class Fit:
    pass


def integrate(p0, v0, taus, swing=0.0, dt=1 / 1000):
    """Exact-physics positions at times taus (all >=0 or all <=0) from state (p0, v0)."""
    taus = np.asarray(taus, float)
    if len(taus) == 0:
        return np.zeros((0, 3))
    sgn = -1.0 if taus.min() < 0 else 1.0
    T = np.abs(taus).max()
    n = int(np.ceil(T / dt)) + 1
    h = sgn * dt
    sw = np.array([0.0, swing, 0.0])
    g = np.array([0.0, 0.0, -GZ])
    p, v = np.array(p0, float), np.array(v0, float)
    P = np.empty((n + 1, 3))
    P[0] = p

    def acc(v_):
        return g - K_DRAG * np.sqrt(v_ @ v_) * v_ + sw
    for i in range(n):
        a1 = acc(v); v2 = v + 0.5 * h * a1
        a2 = acc(v2); v3 = v + 0.5 * h * a2
        a3 = acc(v3); v4 = v + h * a3
        a4 = acc(v4)
        p = p + h / 6 * (v + 2 * v2 + 2 * v3 + v4)
        v = v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        P[i + 1] = p
    grid = np.arange(n + 1) * dt
    a = np.abs(taus)
    return np.stack([np.interp(a, grid, P[:, j]) for j in range(3)], axis=1)


def _bounce_model(theta, t_pre, t_post):
    tb, xb, yb, v1x, v1y, v1z, v2x, v2y, v2z, sw = theta
    B = np.array([xb, yb, geo.BALL_R])
    P1 = pos_from(B, np.array([v1x, v1y, v1z]), t_pre - tb, sw)
    P2 = pos_from(B, np.array([v2x, v2y, v2z]), t_post - tb)
    return P1, P2


def _bounce_model_exact(theta, t_pre, t_post):
    tb, xb, yb, v1x, v1y, v1z, v2x, v2y, v2z, sw = theta
    B = np.array([xb, yb, geo.BALL_R])
    P1 = integrate(B, np.array([v1x, v1y, v1z]), np.minimum(t_pre - tb, 0), sw)
    P2 = integrate(B, np.array([v2x, v2y, v2z]), np.maximum(t_post - tb, 0))
    return P1, P2


def _fulltoss_model_exact(theta, t):
    t0, x0, y0, z0, vx, vy, vz, sw = theta
    return integrate(np.array([x0, y0, z0]), np.array([vx, vy, vz]), np.maximum(t - t0, 0), sw)


def _fulltoss_model(theta, t):
    t0, x0, y0, z0, vx, vy, vz, sw = theta
    return pos_from(np.array([x0, y0, z0]), np.array([vx, vy, vz]), t - t0, sw)


def fit_bounce(cam, t_pre, uv_pre, t_post, uv_post, theta0=None, exact=False):
    tb0 = 0.5 * (t_pre[-1] + t_post[0])
    B0 = cam.backproject_to_height(0.5 * (uv_pre[-1] + uv_post[0]), geo.BALL_R)[0]
    P0 = cam.backproject_to_height(uv_pre[0], 1.9)[0]
    dt = max(tb0 - t_pre[0], 0.05)
    v1 = (B0 - P0) / dt
    v1[2] = min(v1[2], -1.0)
    v2 = np.array([0.85 * v1[0], v1[1], -0.5 * v1[2]])
    th0 = np.r_[tb0, B0[:2], v1, v2, 0.0] if theta0 is None else np.array(theta0, float)
    model = _bounce_model_exact if exact else _bounce_model

    def res(th):
        P1, P2 = model(th, t_pre, t_post)
        r1 = cam.project(P1) - uv_pre
        r2 = cam.project(P2) - uv_post
        # weak physics priors on the bounce: the camera barely sees speed along
        # its own axis after the bounce, so tie it loosely to the incoming ball
        mu = th[6] / th[3]
        e = th[8] / max(-th[5], 1e-3)
        pr = PRIOR_W * np.array([(mu - MU0) / MU_SD, (e - E0) / E_SD])
        return np.r_[r1.ravel(), r2.ravel(), pr]
    lo = [t_pre[-1] - 0.02, -2, -3, 5, -10, -40, 3, -10, -1, -6]
    hi = [t_post[0] + 0.02, geo.PITCH_LEN + 1, 3, 50, 10, 0, 50, 10, 30, 6]
    th0 = np.clip(th0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    sol = least_squares(res, th0, bounds=(lo, hi), loss="soft_l1", f_scale=1.5, x_scale="jac")
    return sol, res


def fit_fulltoss(cam, t, uv, theta0=None, exact=False):
    P0 = cam.backproject_to_height(uv[0], 1.9)[0]
    P1 = cam.backproject_to_height(uv[-1], 0.6)[0]
    v = (P1 - P0) / max(t[-1] - t[0], 0.05)
    th0 = np.r_[t[0], P0, v, 0.0] if theta0 is None else np.array(theta0, float)
    model = _fulltoss_model_exact if exact else _fulltoss_model

    def res(th):
        return (cam.project(model(th, t)) - uv).ravel()
    lo = [t[0] - 1e-3, -3, -3, 0.0, 5, -10, -20, -6]
    hi = [t[0] + 1e-3, geo.PITCH_LEN, 3, 3.5, 50, 10, 10, 6]
    th0 = np.clip(th0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    sol = least_squares(res, th0, bounds=(lo, hi), loss="soft_l1", f_scale=1.5, x_scale="jac")
    return sol, res


def find_impact_end(cam, t, uv, theta, bi, sig, debug=False, k_sig=2.5, look=3):
    """First post-bounce point after which the next `look` points stop following the path."""
    tb, xb, yb = theta[:3]
    B = np.array([xb, yb, geo.BALL_R])
    thr = max(k_sig * sig, 1.5)
    n = len(t)
    v2 = np.array(theta[6:9], float)
    for e in range(bi + 7, n - look + 1):
        tt, uu = t[bi:e], uv[bi:e]

        def res(v):
            return (cam.project(pos_from(B, v, tt - tb)) - uu).ravel()
        v2 = least_squares(res, v2, loss="soft_l1", f_scale=1.5).x
        nxt = np.linalg.norm(cam.project(pos_from(B, v2, t[e:e + look] - tb)) - uv[e:e + look], axis=1)
        if debug:
            print("impact search", e, np.round(nxt, 1), round(thr, 2))
        if nxt[1] > thr and nxt[-1] > 1.5 * thr and nxt[-1] > nxt[0]:
            return e
    return n


def _score(sol, n):
    f = sol.fun[:-2] if len(sol.x) == 10 else sol.fun
    r2 = (f.reshape(-1, 2) ** 2).sum(1)
    tau2 = TAU_PX ** 2
    return float(np.minimum(r2, tau2).sum() + tau2 * (n - len(r2)) + tau2 * len(sol.x) * 0.5)


def _cov(sol, nres):
    J = sol.jac
    dof = max(nres - J.shape[1], 1)
    r = sol.fun
    s2 = float((r ** 2).sum() / dof)
    try:
        C = np.linalg.pinv(J.T @ J) * s2
    except np.linalg.LinAlgError:
        C = np.eye(J.shape[1]) * 1e3
    return C, np.sqrt(s2)


def _state(p0, v0, tau, swing=0.0):
    h = 1e-4
    P = integrate(p0, v0, [tau - h, tau, tau + h] if tau > h else [tau, tau + h, tau + 2 * h], swing)
    if tau > h:
        return P[1], (P[2] - P[0]) / (2 * h)
    return P[0], (P[1] - P[0]) / h


def _continue_to_stumps(p, v):
    """Carry the path on from impact to the stump plane (Law 36.2.3), bouncing if needed."""
    p, v = p.copy(), v.copy()
    pts = [p.copy()]
    dt = 1 / 2000
    for _ in range(4000):
        if p[0] >= geo.PITCH_LEN:
            break
        sp = np.linalg.norm(v)
        a = np.array([0, 0, -GZ]) - K_DRAG * sp * v
        v = v + a * dt
        p = p + v * dt
        if p[2] < geo.BALL_R:
            p[2] = geo.BALL_R
            v = np.array([v[0] * 0.85, v[1], -v[2] * 0.5])
        pts.append(p.copy())
        if v[0] <= 0:
            break
    pts = np.array(pts)
    if len(pts) < 2:  # impact already at or beyond the stump plane
        return pts, p.copy()
    if pts[-1, 0] < geo.PITCH_LEN:
        return pts, None
    a, b = pts[-2], pts[-1]
    w = (geo.PITCH_LEN - a[0]) / (b[0] - a[0])
    return pts, a + w * (b - a)


def analyse_track(cam, track, fps, debug=False):
    """Full analysis of one track. Returns a Fit with 3D points and uncertainties."""
    tr = np.array(track, float)
    t = tr[:, 0] / fps
    uv = tr[:, 1:3]
    bps = breakpoints(t, uv)
    n = len(t)
    hyps = []
    for bi in bps:
        for ei in [e for e in bps if e > bi + 3] + [n]:
            hyps.append(("bounce", slice(0, bi + 1), slice(bi, ei + (1 if ei < n else 0)), min(ei + 1, n)))
    for ei in bps + [n]:
        hyps.append(("fulltoss", slice(0, min(ei + 1, n)), None, min(ei + 1, n)))

    results = []
    for kind, s1, s2, end in hyps:
        try:
            if kind == "bounce":
                sol, rf = fit_bounce(cam, t[s1], uv[s1], t[s2], uv[s2])
            else:
                sol, rf = fit_fulltoss(cam, t[s1], uv[s1])
        except Exception:
            continue
        rms = np.sqrt(np.mean(sol.fun ** 2))
        # every track point costs tau^2 unless the hypothesis explains it better;
        # post-impact points are unexplained under every hypothesis, so the
        # winner is the one that explains the most of the flight, cleanly.
        score = _score(sol, n)
        if kind == "bounce" and not (0.5 < sol.x[1] < geo.PITCH_LEN):
            score += 50
        results.append((score, kind, sol, rf, s1, s2, end))
        if debug:
            print(kind, s1, s2, end, round(rms, 2), round(score, 2), np.round(sol.x[:3], 2))
    if not results:
        raise RuntimeError("could not fit the track")
    results.sort(key=lambda r: r[0])
    refined = []
    top = [r for r in results if r[1] == "bounce"][:4] + [r for r in results if r[1] == "fulltoss"][:2]
    for score, kind, sol, rf, s1, s2, end in top:
        if kind == "bounce":
            sol, rf = fit_bounce(cam, t[s1], uv[s1], t[s2], uv[s2], theta0=sol.x, exact=True)
        else:
            sol, rf = fit_fulltoss(cam, t[s1], uv[s1], theta0=sol.x, exact=True)
        refined.append((_score(sol, n), kind, sol, rf, s1, s2, end))
        if debug:
            print("refined", kind, s1, s2, end, round(refined[-1][0], 1))
    refined.sort(key=lambda r: r[0])
    score, kind, sol, rf, s1, s2, end = refined[0]
    if kind == "bounce":
        rp = np.linalg.norm(sol.fun[:2 * (s1.stop - s1.start)].reshape(-1, 2), axis=1)
        sig = max(1.4826 * np.median(rp), 0.5)
        e2 = find_impact_end(cam, t, uv, sol.x, s2.start, sig, debug)
        if e2 != end:
            s2 = slice(s2.start, e2)
            end = e2
            sol, rf = fit_bounce(cam, t[s1], uv[s1], t[s2], uv[s2], theta0=sol.x, exact=True)

    out = Fit()
    out.kind = kind
    out.theta = sol.x
    out.rms_px = float(np.sqrt(np.mean((sol.fun[:-2] if kind == "bounce" else sol.fun) ** 2)))
    C, sig = _cov(sol, len(sol.fun))
    out.sigma_px = sig
    t_last = t[end - 1]
    t_imp = t_last + 0.5 / fps
    out.t_impact = t_imp
    out.n_pre = (s1.stop - s1.start)
    out.n_post = 0 if s2 is None else (s2.stop - s2.start)
    out.last_index = end - 1

    def summary(th):
        if kind == "bounce":
            tb, xb, yb = th[:3]
            v2 = th[6:9]
            B = np.array([xb, yb, geo.BALL_R])
            tau = t_imp - tb
            pi, vi = _state(B, v2, tau)
            pitch = np.array([xb, yb])
        else:
            p0, v0, sw = th[1:4], th[4:7], th[7]
            tau = t_imp - th[0]
            pi, vi = _state(p0, v0, tau, sw)
            pitch = None
        _, st = _continue_to_stumps(pi, vi)
        return pi, vi, pitch, st

    pi, vi, pitch, st = summary(sol.x)
    out.impact = pi
    out.v_impact = vi
    out.pitch = pitch
    out.at_stumps = st

    # error propagation (finite differences through the whole summary)
    def vec(th):
        pi_, _, pt_, st_ = summary(th)
        v = [pi_[1], pi_[2]]
        v += [pt_[1] if pt_ is not None else 0.0, pt_[0] if pt_ is not None else 0.0]
        v += [st_[1], st_[2]] if st_ is not None else [0.0, 0.0]
        return np.array(v)
    base = vec(sol.x)
    J = np.zeros((len(base), len(sol.x)))
    for i in range(len(sol.x)):
        h = 1e-5 * max(1.0, abs(sol.x[i]))
        th = sol.x.copy(); th[i] += h
        J[:, i] = (vec(th) - base) / h
    S = J @ C @ J.T
    sd = np.sqrt(np.maximum(np.diag(S), 0))
    out.sd = dict(impact_y=sd[0], impact_z=sd[1], pitch_y=sd[2], pitch_x=sd[3],
                  stumps_y=sd[4], stumps_z=sd[5])

    # paths for drawing
    if kind == "bounce":
        tb = sol.x[0]
        B = np.array([sol.x[1], sol.x[2], geo.BALL_R])
        tt1 = np.linspace(t[0], tb, 40)
        tt2 = np.linspace(tb, t_imp, 30)
        seen = np.r_[integrate(B, sol.x[3:6], tt1 - tb, sol.x[9]), integrate(B, sol.x[6:9], tt2 - tb)]
    else:
        tt = np.linspace(t[0], t_imp, 60)
        seen = _fulltoss_model_exact(sol.x, tt)
    out.path_seen = seen
    out.path_pred, _ = _continue_to_stumps(pi, vi)
    out.track = tr
    out.used = np.arange(end)
    return out
