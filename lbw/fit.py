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
# error bands: the fit's own spread is too narrow (pixel errors are not
# independent, calibration taps are off by a pixel or two). On 80 synthetic
# deliveries (tests/evaluate.py), 2x the fit spread plus 1 cm put ~95% of
# real stump-plane errors inside two bands.
SD_SCALE, SD_FLOOR = 2.0, 0.01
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
    dt = np.median(np.diff(t)) if len(t) > 1 else 1 / 240
    w = max(w, 4.2 * dt)  # at low frame rates keep at least 4 points per side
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
    dt = np.median(np.diff(t)) if len(t) > 1 else 1 / 240
    gap = max(0.009, 1.5 * dt)
    order = np.argsort(-sc)
    picked = []
    for i in order:
        if sc[i] <= 1.0 or len(picked) >= top:
            break
        if all(abs(t[i] - t[j]) > gap for j in picked):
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
    # constant accelerations (gravity, swing) are damped by the same drag:
    # dv/dt = -a v + g with a = k*s/(1+k*s*t) gives this double integral
    a = K_DRAG * np.linalg.norm(v0)
    arg = np.maximum(1 + a * tau, 1e-3)
    G = 0.25 * tau ** 2 + 0.5 * (tau / a - np.log(arg) / a ** 2)
    P[:, 2] -= GZ * G
    P[:, 1] += swing * G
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
    # exact refinement starts near the answer, so use a loss whose pull is
    # bounded: points after the pad then stop bending the path
    loss, fs = ("soft_l1", 1.5)
    sol = least_squares(res, th0, bounds=(lo, hi), loss=loss, f_scale=fs, x_scale="jac")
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
    # exact refinement starts near the answer, so use a loss whose pull is
    # bounded: points after the pad then stop bending the path
    loss, fs = ("soft_l1", 1.5)
    sol = least_squares(res, th0, bounds=(lo, hi), loss=loss, f_scale=fs, x_scale="jac")
    return sol, res


def find_impact_end(cam, t, uv, theta, bi, sig, debug=False, min_post=7):
    """Where the ball stops following its post-bounce path (the pad).

    For every candidate end e, fit the post-bounce velocity to points bi..e
    (tied loosely to the incoming velocity by the bounce priors), then score
    the WHOLE post-bounce track with capped residuals. Too short an end
    extrapolates badly; too long an end is bent by post-impact points. The
    best end explains the most points cleanly.
    """
    tb, xb, yb = theta[:3]
    B = np.array([xb, yb, geo.BALL_R])
    v1 = np.array(theta[3:6], float)
    n = len(t)
    idx = np.arange(bi, n)
    idx = idx[t[idx] >= tb - 1e-6]
    if len(idx) <= min_post:
        return n
    tau2 = max(3.0 * sig, 2.0) ** 2
    v2 = np.array(theta[6:9], float)
    tt_all, uu_all = t[idx], uv[idx]
    best = (np.inf, len(idx), None, None)
    for m in range(min_post, len(idx) + 1):
        tt, uu = tt_all[:m], uu_all[:m]

        def res(v):
            r = (cam.project(pos_from(B, v, tt - tb)) - uu).ravel()
            pr = PRIOR_W * np.array([(v[0] / v1[0] - MU0) / MU_SD, (v[2] / max(-v1[2], 1e-3) - E0) / E_SD])
            return np.r_[r, pr]
        v2 = least_squares(res, np.clip(v2, [3.01, -9.99, 0.01], [49.9, 9.99, 29.9]), loss="soft_l1",
                           f_scale=1.5, bounds=([3, -10, 0], [50, 10, 30])).x
        P = pos_from(B, v2, tt_all - tb)
        if P[m - 1, 0] > geo.PITCH_LEN + 0.05 or P[m - 1, 2] < geo.BALL_R - 0.03:
            continue  # the pad is in front of the stumps and the ball can't be underground
        r2 = ((cam.project(P) - uu_all) ** 2).sum(1)
        cost = float(np.minimum(r2, tau2).sum())
        if debug:
            print("impact search", m, round(cost, 1))
        if cost <= best[0] + 1e-6:  # ties go to the longer stretch
            best = (cost, m, r2, P)
    _, m, r2, P = best if best[2] is not None else (None, None, None, None)
    if r2 is None:
        return n
    # the ball leaves the path where two points in a row stop fitting
    # start from the best end and carry on while the points still fit;
    # the ball has left the path where two points in a row stop fitting
    bad = r2 >= tau2
    end = m
    ok = (P[:, 0] <= geo.PITCH_LEN + 0.05) & (P[:, 2] >= geo.BALL_R - 0.03)
    while end < len(idx) and ok[end] and not (bad[end] and (end + 1 >= len(idx) or bad[end + 1])):
        end += 1
    return int(idx[end - 1]) + 1


def _score(sol, n):
    f = sol.fun[:-2] if len(sol.x) == 10 else sol.fun
    r2 = (f.reshape(-1, 2) ** 2).sum(1)
    tau2 = TAU_PX ** 2
    return float(np.minimum(r2, tau2).sum() + tau2 * (n - len(r2)) + tau2 * len(sol.x) * 0.5)


def _cov(sol, n_prior=0, floor_px=0.5):
    """Parameter covariance. Pixel rows are scaled by the measured pixel noise;
    the prior rows keep their own (stated) spread, not the pixel noise."""
    J = sol.jac.copy()
    r = sol.fun
    npix = len(r) - n_prior
    rp = r[:npix]
    dof = max(npix - J.shape[1], 1)
    s_px = max(float(np.sqrt((rp ** 2).sum() / dof)), floor_px)
    J[:npix] /= s_px
    if n_prior:
        J[npix:] /= PRIOR_W
    try:
        C = np.linalg.pinv(J.T @ J)
    except np.linalg.LinAlgError:
        C = np.eye(J.shape[1]) * 1e3
    return C, s_px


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
        for ei in [e for e in bps if e > bi + 2] + [n]:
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
    min_post = max(2, int(np.ceil(0.008 * fps)))

    def with_impact_end(sol, s1, s2, exact):
        """Find where this hypothesis's ball meets the pad, refit up to there, score it."""
        rp = np.linalg.norm(sol.fun[:2 * (s1.stop - s1.start)].reshape(-1, 2), axis=1)
        sig = max(1.4826 * np.median(rp), 0.5)
        e2 = find_impact_end(cam, t, uv, sol.x, s2.start, sig, debug, min_post=min_post)
        if e2 <= s2.start + 1:
            e2 = s2.stop
        S2 = slice(s2.start, e2)
        so, rr = fit_bounce(cam, t[s1], uv[s1], t[S2], uv[S2], theta0=sol.x, exact=exact)
        sc = _score(so, n) + (50 if not (0.5 < so.x[1] < geo.PITCH_LEN) else 0)
        return sc, so, rr, S2, e2

    # bounce: the best fit for each candidate bounce index (and its neighbours,
    # since the kink detector can be a frame or two off), each with its own
    # impact point found by the path itself rather than by a kink
    by_bi = {}
    for r in results:
        if r[1] == "bounce":
            by_bi.setdefault(r[4].stop - 1, r)
    seeds = list(by_bi.items())[:6]
    for bi, r in list(seeds[:3]):
        for d in (-2, -1, 1, 2):
            b2 = bi + d
            if b2 < 3 or b2 in by_bi or b2 > n - 4:
                continue
            S1, S2 = slice(0, b2 + 1), slice(b2, r[5].stop)
            try:
                so, rr = fit_bounce(cam, t[S1], uv[S1], t[S2], uv[S2])
            except Exception:
                continue
            by_bi[b2] = (0, "bounce", so, rr, S1, S2, r[6])
            seeds.append((b2, by_bi[b2]))
    cands = []
    for bi, (score, kind, sol, rf, s1, s2, end) in seeds:
        try:
            sc, so, rr, S2, e2 = with_impact_end(sol, s1, s2, exact=False)
        except Exception:
            continue
        cands.append((sc, "bounce", so, rr, s1, S2, e2))
        if debug:
            print("bounce cand", bi, S2, round(sc, 1), np.round(so.x[:3], 2))
    cands.sort(key=lambda r: r[0])
    refined = []
    top = cands[:3] + [r for r in results if r[1] == "fulltoss"][:2]
    for score, kind, sol, rf, s1, s2, end in top:
        try:
            if kind == "bounce":
                sol, rf = fit_bounce(cam, t[s1], uv[s1], t[s2], uv[s2], theta0=sol.x, exact=True)
                sc, sol, rf, s2, end = with_impact_end(sol, s1, s2, exact=True)
            else:
                sol, rf = fit_fulltoss(cam, t[s1], uv[s1], theta0=sol.x, exact=True)
                sc = _score(sol, n)
        except Exception:
            continue
        refined.append((sc, kind, sol, rf, s1, s2, end))
        if debug:
            print("refined", kind, s1, s2, end, round(sc, 1))
    if not refined:
        raise RuntimeError("could not fit the track")
    refined.sort(key=lambda r: r[0])
    score, kind, sol, rf, s1, s2, end = refined[0]

    out = Fit()
    out.kind = kind
    out.theta = sol.x
    out.rms_px = float(np.sqrt(np.mean((sol.fun[:-2] if kind == "bounce" else sol.fun) ** 2)))
    C, sig = _cov(sol, 2 if kind == "bounce" else 0)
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
    sd = SD_SCALE * np.sqrt(np.maximum(np.diag(S), 0)) + SD_FLOOR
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
