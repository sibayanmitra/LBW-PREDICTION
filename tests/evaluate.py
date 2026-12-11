"""Evaluate the pipeline on synthetic deliveries with known ground truth.

    python -m tests.evaluate --n 60 --workers 4 --out out/eval

Each delivery: random pace/spin ball, random tripod position behind the bowler,
random frame rate (60/120/240), user taps with finger error, rendered to MP4,
then run through the full pipeline and compared with the truth.
"""
import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lbw import synth, pipeline, decision, geometry as geo  # noqa: E402

EXPOSURE = {60: 1 / 250, 120: 1 / 500, 240: 1 / 1000}
BALLS = {"red": (45, 35, 165), "white": (240, 240, 240)}  # BGR


def one(args):
    i, seed, outdir, fps_choice, keep = args
    rng = np.random.default_rng(seed)
    fps = int(fps_choice or rng.choice([60, 120, 240]))
    prm = synth.sample_params(rng)
    sim = synth.simulate(prm, fps=fps)
    cam = synth.default_camera(rng)
    taps = synth.calib_taps(cam, rng)
    taps.pop("bat_stump_top")  # usually hidden behind the batter
    path = os.path.join(outdir, f"d{i:03d}.mp4")
    ball = "red" if rng.random() < 0.6 else "white"
    synth.render(sim, cam, path, exposure=EXPOSURE[fps], seed=seed, ball_bgr=BALLS[ball])
    inp = decision.Inputs(right_handed=bool(rng.random() < 0.75), shot_offered=bool(rng.random() < 0.7),
                          on_field_out=bool(rng.random() < 0.5))
    truth_sd = {k: 0.0 for k in ["impact_y", "impact_z", "pitch_y", "pitch_x", "stumps_y", "stumps_z"]}
    tb = sim["bounce"]
    truth = decision.classify(None if tb is None else tb["p"][1], sim["impact"]["p"], sim["at_stumps"],
                              truth_sd, inp, pitch_x=None if tb is None else tb["p"][0])
    rec = dict(i=i, seed=seed, fps=fps, ball=ball, kind=prm["kind"], speed_kmh=prm["speed"] * 3.6,
               length_m=geo.PITCH_LEN - prm["bounce_x"], truth=dict(
                   bounced=tb is not None, pitch=None if tb is None else tb["p"][:2],
                   impact=sim["impact"]["p"], stumps=sim["at_stumps"], verdict=truth["verdict"],
                   out=truth["out"], pitching=truth["pitching"], impact_cat=truth["impact"],
                   wickets=truth["wickets"]))
    try:
        r = pipeline.run(path, taps, inputs=inp, fps=fps)
        f = r["fit"]
        d = r["decision"]
        rec["est"] = dict(kind=f.kind, pitch=None if f.pitch is None else f.pitch.tolist(),
                          impact=f.impact.tolist(),
                          stumps=None if f.at_stumps is None else f.at_stumps.tolist(),
                          sd={k: float(v) for k, v in f.sd.items()}, rms_px=f.rms_px,
                          verdict=d["verdict"], out=d["out"], pitching=d["pitching"],
                          impact_cat=d["impact"], wickets=d["wickets"],
                          too_close=d["too_close_to_call"], calib_rms=r["calib_rms"],
                          n_track=len(r["track"]), seconds=r["seconds"])
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["tb"] = traceback.format_exc()[-800:]
    if not keep:
        os.remove(path)
    return rec


def summarise(recs):
    ok = [r for r in recs if "est" in r]
    rep = dict(n=len(recs), failed=len(recs) - len(ok))

    def err(fn):
        v = [fn(r) for r in ok]
        v = np.array([x for x in v if x is not None], float)
        if len(v) == 0:
            return None
        return dict(median_cm=round(float(np.median(np.abs(v))) * 100, 1),
                    p90_cm=round(float(np.percentile(np.abs(v), 90)) * 100, 1), n=int(len(v)))

    def d(a, b, j):
        return None if a is None or b is None else a[j] - b[j]
    bounced = [r for r in ok if r["truth"]["bounced"] and r["est"]["pitch"] is not None]
    rep["bounce_found"] = f'{sum(r["est"]["kind"] == "bounce" for r in ok if r["truth"]["bounced"])}' \
                          f'/{sum(r["truth"]["bounced"] for r in ok)}'
    rep["pitch_y"] = err(lambda r: d(r["est"]["pitch"], r["truth"]["pitch"], 1) if r in bounced else None)
    rep["impact_y"] = err(lambda r: d(r["est"]["impact"], r["truth"]["impact"], 1))
    rep["impact_z"] = err(lambda r: d(r["est"]["impact"], r["truth"]["impact"], 2))
    rep["impact_x"] = err(lambda r: d(r["est"]["impact"], r["truth"]["impact"], 0))
    rep["stumps_y"] = err(lambda r: d(r["est"]["stumps"], r["truth"]["stumps"], 1))
    rep["stumps_z"] = err(lambda r: d(r["est"]["stumps"], r["truth"]["stumps"], 2))
    agree = [r["est"]["out"] == r["truth"]["out"] for r in ok]
    confident = [r for r in ok if not r["est"]["too_close"]]
    rep["out_notout_agreement"] = f"{sum(agree)}/{len(ok)}"
    rep["confident_calls"] = len(confident)
    rep["confident_agreement"] = f'{sum(r["est"]["out"] == r["truth"]["out"] for r in confident)}/{len(confident)}'
    # error-band check: fraction of stump errors inside 2 reported sd
    cov = []
    for r in ok:
        if r["est"]["stumps"] is None:
            continue
        for j, key in ((1, "stumps_y"), (2, "stumps_z")):
            sd = r["est"]["sd"][key]
            cov.append(abs(r["est"]["stumps"][j] - r["truth"]["stumps"][j]) / max(sd, 1e-6))
    cov = np.array(cov)
    rep["stump_error_over_sd"] = dict(median=round(float(np.median(cov)), 2),
                                      p95=round(float(np.percentile(cov, 95)), 2)) if len(cov) else None
    by = {}
    for fps in (60, 120, 240):
        rr = [r for r in ok if r["fps"] == fps and r["est"]["stumps"] is not None]
        if rr:
            ey = np.abs([r["est"]["stumps"][1] - r["truth"]["stumps"][1] for r in rr])
            ez = np.abs([r["est"]["stumps"][2] - r["truth"]["stumps"][2] for r in rr])
            by[fps] = dict(n=len(rr), stumps_y_med_cm=round(float(np.median(ey)) * 100, 1),
                           stumps_z_med_cm=round(float(np.median(ez)) * 100, 1),
                           agree=f'{sum(r["est"]["out"] == r["truth"]["out"] for r in rr)}/{len(rr)}')
    rep["by_fps"] = by
    for ball in ("red", "white"):
        rr = [r for r in ok if r.get("ball") == ball]
        if rr:
            rep[f"{ball}_ball_agreement"] = f'{sum(r["est"]["out"] == r["truth"]["out"] for r in rr)}/{len(rr)}'
            rep[f"{ball}_ball_bounce_found"] = f'{sum(r["est"]["kind"] == "bounce" for r in rr if r["truth"]["bounced"])}/{sum(r["truth"]["bounced"] for r in rr)}'
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--fps", type=int, default=0)
    ap.add_argument("--out", default="out/eval")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    jobs = [(i, a.seed + i, a.out, a.fps, a.keep) for i in range(a.n)]
    with Pool(a.workers) as p:
        recs = p.map(one, jobs, chunksize=1)
    json.dump(recs, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    rep = summarise(recs)
    rep["wall_seconds"] = round(time.time() - t0)
    json.dump(rep, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
