# LBW Prediction

Phone-camera LBW calls for cricket. One phone on a tripod behind the bowler's stumps films a delivery; the app tracks the ball, rebuilds its 3D path from the pitch markings, projects it past the pad and applies MCC Law 36 and the ICC DRS zones.

**Status: work in progress (prototype stage).** See `docs/LBW_app_plan.pdf` for the full plan.

## How it works

1. **Calibration** – the 4 crease corners (popping crease meets return crease at both ends) plus a stump top give the camera's pose and focal length (`lbw/camera.py`). Pitch geometry is standard everywhere, so any ground works.
2. **Detection** – background subtraction on the static clip, gated to the pitch corridor (`lbw/detect.py`). A learned detector (YOLO / TrackNet) can drop in later.
3. **Tracking** – constant-acceleration gating plus tracklet stitching across occlusions (bowler, batter).
4. **3D fit** – ballistic path with drag, pinned to the bounce point on the pitch, fitted to the 2D track (`lbw/fit.py`).
5. **Decision** – pitching / impact / wickets per DRS, umpire's call, and an honest "too close to call" when the error band crosses a line (`lbw/decision.py`).

## Results so far (synthetic deliveries)

80 rendered deliveries with exact ground truth: pace and spin, 60/120/240 fps, red and white balls, random tripod spot behind the bowler, finger-tap calibration error. `python -m tests.evaluate --n 80 --seed 3000` reproduces it; raw numbers are in `tests/results/`.

| | |
|---|---|
| Out / not-out matches truth | 75 / 80 |
| Calls the app was confident about | 43 / 43 right |
| Wrong calls | 5, all flagged "too close to call" |
| Ball at the stumps, sideways error | 1.3 cm median, 6.9 cm 90th pct |
| Ball at the stumps, height error | 2.8 cm median, 20.9 cm 90th pct |
| Pitching line error | 0.7 cm median |
| Red ball / white ball | 50/51 vs 25/29 |
| Runtime per clip (laptop CPU) | ~16 s |

Error bands are 2x the fit's own spread plus 1 cm; with that, ~95% of real errors sit inside two bands.

Known weak spots: a white ball against white pads or crease lines (the camera can't separate them), balls that hit the pad within a few frames of bouncing, and depth along the pitch, which a camera straight behind the bowler sees poorly. Real filmed deliveries are the next test.

![demo](docs/demo_frame.png)

`docs/demo_overlay.mp4` shows one delivery in 8x slow motion: tracked path (yellow), predicted path past the pad (red), verdict panel, pitch map.

## Testing

`lbw/synth.py` renders synthetic deliveries with exact ground truth (gravity, drag, swing, seam/spin off the pitch, pad impact, motion blur, sensor noise) so every stage can be measured.

```
pip install -r requirements.txt
python -m tests.evaluate --n 20 --workers 4
python -m lbw.overlay clip.mp4 taps.json out.mp4   # taps.json: pixel spots of the crease corners and stump tops
```

## Layout

```
lbw/        pipeline package (camera, detect, fit, decision, overlay, synth)
tests/      evaluation script and saved results
docs/       plan PDF, demo video
```
