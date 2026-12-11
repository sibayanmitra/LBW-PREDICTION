"""End to end: video + calibration taps + toggles -> analysis dict."""
import time
import numpy as np

from . import camera, detect, fit, decision


def run(video_path, taps, inputs=None, fps=None, frames=None):
    t0 = time.time()
    if frames is None:
        frames, vfps = detect.read_video(video_path)
        fps = fps or vfps
    h, w = frames[0].shape[:2]
    cam, calib_rms = camera.calibrate(taps, (w, h))
    cands = detect.detect(frames, cam)
    track = detect.track(cands)
    if len(track) < 8:
        raise RuntimeError("ball not found in enough frames")
    f = fit.analyse_track(cam, track, fps)
    res = decision.classify(None if f.pitch is None else f.pitch[1], f.impact, f.at_stumps,
                            f.sd, inputs or decision.Inputs(),
                            pitch_x=None if f.pitch is None else f.pitch[0])
    return dict(camera=cam, calib_rms=calib_rms, candidates=cands, track=track, fit=f,
                decision=res, fps=fps, seconds=time.time() - t0)
