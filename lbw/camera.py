"""Pinhole camera, and calibration from known pitch points."""
import numpy as np
import cv2
from scipy.optimize import minimize_scalar

from . import geometry as geo


class Camera:
    def __init__(self, K, R, t, size):
        self.K = np.asarray(K, float)
        self.R = np.asarray(R, float)
        self.t = np.asarray(t, float).reshape(3)
        self.size = tuple(size)  # (w, h)

    @classmethod
    def look_at(cls, eye, target, f, size):
        eye, target = np.asarray(eye, float), np.asarray(target, float)
        fwd = target - eye
        fwd /= np.linalg.norm(fwd)
        up = np.array([0, 0, 1.0])
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd])          # world -> camera (x right, y down, z fwd)
        t = -R @ eye
        w, h = size
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        return cls(K, R, t, size)

    @property
    def center(self):
        return -self.R.T @ self.t

    def to_cam(self, P):
        return (np.asarray(P, float).reshape(-1, 3) @ self.R.T) + self.t

    def project(self, P):
        Pc = self.to_cam(P)
        uv = Pc @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    def depth(self, P):
        return self.to_cam(P)[:, 2]

    def ray(self, uv):
        """Unit ray directions in world frame for pixels uv (N,2)."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        h = np.c_[uv, np.ones(len(uv))]
        d = (np.linalg.inv(self.K) @ h.T).T @ self.R
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def backproject_to_height(self, uv, z):
        d = self.ray(uv)
        c = self.center
        s = (z - c[2]) / d[:, 2]
        return c + s[:, None] * d


def _pnp(obj, img, f, size):
    w, h = size
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    flag = cv2.SOLVEPNP_IPPE if np.allclose(obj[:, 2], 0) else cv2.SOLVEPNP_ITERATIVE
    if flag == cv2.SOLVEPNP_ITERATIVE:
        # seed with the coplanar ground points so the iterative solver starts sane
        g = np.isclose(obj[:, 2], 0)
        ok, rv, tv = cv2.solvePnP(obj[g], img[g], K, None, flags=cv2.SOLVEPNP_IPPE)
        ok, rv, tv = cv2.solvePnP(obj, img, K, None, rv, tv, useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    else:
        ok, rv, tv = cv2.solvePnP(obj, img, K, None, flags=flag)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, None)
    err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    return K, cv2.Rodrigues(rv)[0], tv.reshape(3), float(np.sqrt((err ** 2).mean()))


def calibrate(image_points: dict, size):
    """Solve camera pose and focal length from tapped pitch points.

    image_points: {name: (u, v)} using names from geometry.CALIB_POINTS.
    Needs the 4 crease corners; the 2 stump tops make it much more stable.
    Returns (Camera, rms_reprojection_px).
    """
    names = [n for n in geo.CALIB_ORDER if n in image_points]
    if len([n for n in names if "stump" not in n]) < 4:
        raise ValueError("need all four crease corners")
    obj = np.array([geo.CALIB_POINTS[n] for n in names], float)
    img = np.array([image_points[n] for n in names], float)
    w, h = size
    res = minimize_scalar(lambda f: _pnp(obj, img, f, size)[3],
                          bounds=(0.4 * w, 6.0 * w), method="bounded",
                          options={"xatol": 0.5})
    K, R, t, rms = _pnp(obj, img, res.x, size)
    return Camera(K, R, t, size), rms
