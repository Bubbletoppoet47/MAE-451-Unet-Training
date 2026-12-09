"""
gimble_lens.py - the camera lens, as one object every program shares.

Why this file exists
--------------------
The camera has a very wide (fisheye-like) lens.  The old model (camera_intrinsics.json: "pinhole + 5 radial/tangential
coefficients", calibrated from a checkerboard held in the middle of the picture) is only right near the middle of the picture:
beyond about 312 pixels from the centre (56 degrees off the axis) its curve turns round and points that really lie in the
corners of the picture land in the wrong place - or, for the LiDAR, nowhere.

This file gives the programs two lens types behind the same few calls:

    FisheyeLens   "Kannala-Brandt": the angle off the axis theta is bent as  theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)
                  and the pixel is  centre + focal * theta_d * (direction in the picture).  This is the model of cv2.fisheye and it
                  keeps working all the way out to the corners of a very wide picture.
    RadtanLens    the old model, kept so that everything recorded before the new calibration still means what it meant.

Both give the same calls:

    lens.project_pixels(points_in_camera_frame, w, h, zmin)  -> u, v, depth   (what the LiDAR overlay and the depth baking use)
    lens.unproject(pixels)                                   -> unit rays, ok  (pixel -> direction; ok=False where the model has no answer)
    lens.scaled_to(w, h)                                     -> the same lens for a picture of another size
    lens.to_json() / lens_from_json(d)

and the file camera_lens.json (written by calibrate_lens.py) holds the new lens.  Programs that find no camera_lens.json carry on with
camera_intrinsics.json exactly as before.

Only numpy and OpenCV are needed (the same as everything else on the drive).  Everything here is plain geometry; no files are touched
except by load_lens / save_lens / write_calibration_file, which are only called when a calibration is saved or a program starts.
"""
import datetime
import hashlib
import json
import math
import os

import numpy as np

try:
    import cv2
except ImportError:                                  # the overlay gives the nice message; this file only needs it for RadtanLens
    cv2 = None

LENS_FILE = "camera_lens.json"                       # in settings/: the lens from calibrate_lens.py
CALIB_FILE = "gimble_calibration.json"               # in settings/: lens + LiDAR alignment together (what OpenPara's Trainer takes)
FORMAT_LENS = "gimble-lens-1"
FORMAT_CALIB = "gimble-calibration-1"
MAX_THETA_DEG = 88.0                                 # nothing at or beyond 88 degrees off the axis is ever used (the depth is the z distance)


# ---------------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------------

def _K(K):
    K = np.asarray(K, float).reshape(3, 3).copy()
    return K


def _empty():
    return np.empty(0, int), np.empty(0, int), np.empty(0)


def fisheye_theta_d(theta, D):
    """theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)."""
    t2 = theta * theta
    return theta * (1.0 + t2 * (D[0] + t2 * (D[1] + t2 * (D[2] + t2 * D[3]))))


def fisheye_dtheta_d(theta, D):
    t2 = theta * theta
    return 1.0 + t2 * (3 * D[0] + t2 * (5 * D[1] + t2 * (7 * D[2] + t2 * 9 * D[3])))


# ---------------------------------------------------------------------------------------------------------------------------
# FisheyeLens
# ---------------------------------------------------------------------------------------------------------------------------

class FisheyeLens:
    """Kannala-Brandt fisheye (OpenCV's cv2.fisheye with no skew).  p_pixel = K . (theta_d / r) . (x, y)  with r = |(x, y)|, theta = atan2(r, z)."""
    model = "fisheye"

    def __init__(self, K, D, size, valid_theta_deg=None):
        self.K = _K(K)
        self.D = np.asarray(D, float).reshape(-1)[:4].copy()
        if len(self.D) < 4:
            self.D = np.concatenate([self.D, np.zeros(4 - len(self.D))])
        self.size = (int(size[0]), int(size[1]))
        self.theta_mono = self._monotonic_limit()
        limit = math.radians(MAX_THETA_DEG)
        if valid_theta_deg:
            limit = min(limit, math.radians(float(valid_theta_deg)))
        self.theta_max = min(limit, self.theta_mono)

    # the curve theta -> theta_d only makes sense while it rises
    def _monotonic_limit(self):
        th = np.linspace(0.0, math.radians(150.0), 3001)
        d = fisheye_dtheta_d(th, self.D)
        bad = np.nonzero(d <= 1e-3)[0]
        return float(th[bad[0]]) if len(bad) else float(th[-1])

    @property
    def valid_theta_deg(self):
        return math.degrees(self.theta_max)

    @property
    def dist(self):                                   # what old code calls "dist": the coefficients
        return self.D

    def tolist(self):
        return self.D.tolist()

    def scaled_to(self, w, h):
        if (int(w), int(h)) == self.size:
            return self
        sx, sy = w / self.size[0], h / self.size[1]
        K = self.K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        return FisheyeLens(K, self.D, (w, h), self.valid_theta_deg)

    # ---- forward ----
    def project(self, pts):
        """(N,3) camera-frame points -> (uv (N,2), ok (N,)).  ok: in front of the camera and inside the lens's usable angle."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        r = np.hypot(x, y)
        theta = np.arctan2(r, z)
        ok = (theta <= self.theta_max) & (z > 0)
        td = fisheye_theta_d(np.minimum(theta, self.theta_mono), self.D)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(r > 1e-12, td / np.where(r > 1e-12, r, 1.0), 1.0 / np.maximum(z, 1e-12))
        K = self.K
        u = K[0, 0] * x * s + K[0, 2]
        v = K[1, 1] * y * s + K[1, 2]
        return np.column_stack([u, v]), ok

    def project_pixels(self, pts_cam, w, h, zmin=0.15):
        """Like the old project(): (u, v, depth) of the points that land inside the w x h picture; depth = z (metres)."""
        pts_cam = np.asarray(pts_cam, float).reshape(-1, 3)
        if not len(pts_cam):
            return np.empty(0), np.empty(0), np.empty(0)
        uv, ok = self.project(pts_cam)
        ok &= pts_cam[:, 2] > zmin
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        return uv[ok, 0], uv[ok, 1], pts_cam[ok, 2]

    # ---- backward ----
    def unproject(self, uv):
        """(N,2) pixels -> (unit rays (N,3), ok (N,)).  ok is False where the pixel is farther out than the lens model reaches."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        K = self.K
        xn = (uv[:, 0] - K[0, 2]) / K[0, 0]
        yn = (uv[:, 1] - K[1, 2]) / K[1, 1]
        rd = np.hypot(xn, yn)
        theta = rd.copy()
        for _ in range(30):                           # Newton on theta_d(theta) = rd, starting at theta = rd
            f = fisheye_theta_d(theta, self.D) - rd
            theta = theta - f / np.maximum(fisheye_dtheta_d(theta, self.D), 1e-3)
            theta = np.clip(theta, 0.0, self.theta_mono)
        ok = (np.abs(fisheye_theta_d(theta, self.D) - rd) < 1e-9) & (theta <= self.theta_max)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.where(rd > 1e-12, np.sin(theta) / np.where(rd > 1e-12, rd, 1.0), 1.0)
        rays = np.column_stack([xn * k, yn * k, np.cos(theta)])
        return rays, ok

    # ---- file ----
    def to_json(self):
        return {"model": "fisheye", "resolution": {"width": self.size[0], "height": self.size[1]},
                "camera_matrix": self.K.tolist(), "distortion_coefficients": self.D.tolist(),
                "valid_theta_deg": round(self.valid_theta_deg, 3)}


# ---------------------------------------------------------------------------------------------------------------------------
# RadtanLens (the old model)
# ---------------------------------------------------------------------------------------------------------------------------

class RadtanLens:
    """The old model: pinhole + OpenCV radial/tangential coefficients, with the old 63-degree cut kept exactly (recordings made
    with it only ever contained points inside that cut)."""
    model = "radtan"

    def __init__(self, K, dist, size, cut=True):
        self.K = _K(K)
        self.D = np.asarray(dist, float).reshape(-1).copy()
        self.size = (int(size[0]), int(size[1]))
        self.cut = bool(cut)

    @property
    def dist(self):
        return self.D

    def tolist(self):
        return self.D.tolist()

    @property
    def valid_theta_deg(self):
        return math.degrees(math.atan(2.0)) if self.cut else 90.0

    def scaled_to(self, w, h):
        if (int(w), int(h)) == self.size:
            return self
        sx, sy = w / self.size[0], h / self.size[1]
        K = self.K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        return RadtanLens(K, self.D, (w, h), self.cut)

    def project(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 3)
        z = pts[:, 2]
        ok = z > 0
        if self.cut:
            ok &= (pts[:, 0] ** 2 + pts[:, 1] ** 2) < 4.0 * z * z
        uv = np.full((len(pts), 2), np.nan)
        if ok.any():
            q, _ = cv2.projectPoints(pts[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.D)
            uv[ok] = q.reshape(-1, 2)
        return uv, ok

    def project_pixels(self, pts_cam, w, h, zmin=0.15):
        pts_cam = np.asarray(pts_cam, float).reshape(-1, 3)
        if not len(pts_cam):
            return np.empty(0), np.empty(0), np.empty(0)
        keep = pts_cam[:, 2] > zmin
        p = pts_cam[keep]
        uv, ok = self.project(p)
        inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        return uv[inside, 0], uv[inside, 1], p[inside, 2]

    def _undistort(self, uv):
        """Pixels -> normalised (x/z, y/z) by the usual fixed-point iteration (k1 k2 p1 p2 [k3]); anything else goes to OpenCV."""
        K, D = self.K, self.D
        x0 = (uv[:, 0] - K[0, 2]) / K[0, 0]
        y0 = (uv[:, 1] - K[1, 2]) / K[1, 1]
        if len(D) > 5:
            return cv2.undistortPoints(uv.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        k1, k2 = D[0], D[1]
        p1, p2 = (D[2], D[3]) if len(D) >= 4 else (0.0, 0.0)
        k3 = D[4] if len(D) >= 5 else 0.0
        x, y = x0.copy(), y0.copy()
        with np.errstate(all="ignore"):
            for _ in range(60):
                r2 = x * x + y * y
                radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
                dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
                dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
                x, y = (x0 - dx) / radial, (y0 - dy) / radial
        return np.column_stack([x, y])

    def unproject(self, uv, tol_px=0.25):
        """Pixels -> rays by undoing the distortion; ok is False where that does not work out: pixels beyond the turning point
        of the old curve (nothing real lands there) and any pixel whose ray does not project back onto it."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        if not len(uv):
            return np.empty((0, 3)), np.empty(0, bool)
        xy = self._undistort(uv)
        rays = np.column_stack([xy, np.ones(len(xy))])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        back, ok = self.project(rays)
        with np.errstate(invalid="ignore"):
            ok &= np.nan_to_num(np.hypot(*(back - uv).T), nan=1e9) < tol_px
        return rays, ok

    def to_json(self):
        return {"model": "radtan", "resolution": {"width": self.size[0], "height": self.size[1]},
                "camera_matrix": self.K.tolist(), "distortion_coefficients": self.D.tolist()}


# ---------------------------------------------------------------------------------------------------------------------------
# Making / reading lenses
# ---------------------------------------------------------------------------------------------------------------------------

def lens_from_json(d):
    """A lens from the dict that to_json() writes (also what camera_lens.json and a recording's calibration block hold)."""
    size = (d["resolution"]["width"], d["resolution"]["height"]) if "resolution" in d else tuple(d["image_size"])
    K = d["camera_matrix"]
    D = d.get("distortion_coefficients", d.get("distortion"))
    model = d.get("model", "radtan")
    if model == "fisheye":
        return FisheyeLens(K, D, size, d.get("valid_theta_deg"))
    return RadtanLens(K, D, size, cut=bool(d.get("cut", True)))


def lens_from_meta(meta):
    """The lens a recording's depth maps were made with: the calibration block if the recorder wrote one (new recordings),
    else the old fields (camera_matrix + distortion, a RadtanLens)."""
    cal = meta.get("calibration") if isinstance(meta, dict) else None
    if isinstance(cal, dict) and isinstance(cal.get("lens"), dict):
        lj = dict(cal["lens"])
        lj.setdefault("image_size", meta.get("image_size"))
        return lens_from_json(lj)
    return RadtanLens(meta["camera_matrix"], meta["distortion"], meta["image_size"])


def sample_rays(lens, n=21):
    """A fixed grid of rays across the lens's usable field (for comparing two lenses)."""
    th = np.linspace(0.0, min(lens.theta_max if hasattr(lens, "theta_max") else math.radians(60), math.radians(75)), n)
    ph = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    T, P = np.meshgrid(th, ph)
    T, P = T.ravel(), P.ravel()
    return np.column_stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)])


def same_lens(a, b, tol_px=0.05):
    """True when a and b put the same rays at the same pixels (to tol_px) - whatever their parameters look like."""
    if a is None or b is None:
        return False
    if a.size != b.size:
        return False
    if a.model != b.model:
        return False
    rays = sample_rays(a)
    ua, oka = a.project(rays)
    ub, okb = b.project(rays)
    both = oka & okb
    if (oka != okb).any():
        return False
    if not both.any():
        return True
    return float(np.nanmax(np.hypot(*(ua[both] - ub[both]).T))) <= tol_px


def lens_id(lens):
    """A short name for a lens (shown in logs): a hash of the model, the picture size and the parameters, rounded."""
    s = json.dumps([lens.model, list(lens.size), np.round(lens.K, 2).tolist(), np.round(lens.D, 6).tolist()])
    return hashlib.sha1(s.encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------------------------------------------------------
# camera_lens.json
# ---------------------------------------------------------------------------------------------------------------------------

def load_lens(path):
    """(lens, info dict) from camera_lens.json, or (None, None) when there is none / it can't be read."""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("format") != FORMAT_LENS:
            return None, None
        lens = lens_from_json(d)
        return lens, d
    except (OSError, ValueError, KeyError, TypeError):
        return None, None


def save_lens(path, lens, camera_index, fit=None):
    """Writes camera_lens.json (the old one is kept as .bak)."""
    d = {"format": FORMAT_LENS, "camera_index": int(camera_index), "saved": datetime.datetime.now().isoformat(timespec="seconds")}
    d.update(lens.to_json())
    if fit:
        d["fit"] = fit
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                old = f.read()
            with open(path + ".bak", "wb") as f:
                f.write(old)
        except OSError:
            pass
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, path)
    return d


# ---------------------------------------------------------------------------------------------------------------------------
# The calibration block (lens + LiDAR alignment): what a recording's meta.json and gimble_calibration.json hold
# ---------------------------------------------------------------------------------------------------------------------------

def calibration_id(lens, R, t):
    s = json.dumps([lens_id(lens), np.round(np.asarray(R, float), 5).tolist(), np.round(np.asarray(t, float), 4).tolist()])
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def calibration_block(lens, R, t, note=""):
    """p_cam = R @ p_lidar + t, depth = z of p_cam, pixel = lens.project(p_cam).  Everything the Trainer needs to redo a depth map."""
    R = np.asarray(R, float).reshape(3, 3)
    t = np.asarray(t, float).reshape(3)
    lj = lens.to_json()
    lj["image_size"] = [lens.size[0], lens.size[1]]
    return {"format": FORMAT_CALIB, "id": calibration_id(lens, R, t), "note": note,
            "lens": lj, "R_camera_from_lidar": R.tolist(), "t_camera_from_lidar_m": t.tolist()}


def parse_calibration(d):
    """(lens, R, t, id) from a calibration block, a gimble_calibration.json, or a meta.json that has a calibration block."""
    if "calibration" in d and isinstance(d["calibration"], dict):
        d = d["calibration"]
    lj = dict(d["lens"])
    lens = lens_from_json(lj)
    return lens, np.array(d["R_camera_from_lidar"], float), np.array(d["t_camera_from_lidar_m"], float), d.get("id")


def write_calibration_file(path, lens, R, t, note=""):
    d = calibration_block(lens, R, t, note)
    d["saved"] = datetime.datetime.now().isoformat(timespec="seconds")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, path)
    return d
