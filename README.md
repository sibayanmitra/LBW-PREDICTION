# LBW Prediction

Phone-camera LBW calls for cricket. One phone on a tripod behind the bowler's stumps films a delivery; the app tracks the ball, rebuilds its 3D path from the pitch markings, projects it past the pad and applies MCC Law 36 and the ICC DRS zones.

**Status: work in progress (prototype stage).** See `docs/LBW_app_plan.pdf` for the full plan.

## How it works

1. **Calibration** – the 4 crease corners (popping crease meets return crease at both ends) plus a stump top give the camera's pose and focal length (`lbw/camera.py`). Pitch geometry is standard everywhere, so any ground works.
2. **Detection** – background subtraction on the static clip, gated to the pitch corridor (`lbw/detect.py`). A learned detector (YOLO / TrackNet) can drop in later.
3. **Tracking** – constant-acceleration gating plus tracklet stitching across occlusions (bowler, batter).
4. **3D fit** – ballistic path with drag, pinned to the bounce point on the pitch, fitted to the 2D track (`lbw/fit.py`).
5. **Decision** – pitching / impact / wickets per DRS, umpire's call, and an honest "too close to call" when the error band crosses a line (`lbw/decision.py`).

## Testing

`lbw/synth.py` renders synthetic deliveries with exact ground truth (gravity, drag, swing, seam/spin off the pitch, pad impact, motion blur, sensor noise) so every stage can be measured.

```
pip install -r requirements.txt
```

## Layout

```
lbw/        pipeline package
tests/      evaluation scripts
docs/       plan
```
