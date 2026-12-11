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
import datetime  # time stamps in the saved files
import hashlib  # short ids made from a lens's numbers
import json  # reads and writes the lens files
import math  # angles
import os  # files

import numpy as np  # numpy: arrays

try:
    import cv2  # OpenCV (only the old lens needs it)
except ImportError:                                  # the overlay gives the nice message; this file only needs it for RadtanLens
    # No OpenCV: the old lens (RadtanLens) will not work.
    cv2 = None

LENS_FILE = "camera_lens.json"                       # in settings/: the lens from calibrate_lens.py
CALIB_FILE = "gimble_calibration.json"               # in settings/: lens + LiDAR alignment together (what OpenPara's Trainer takes)
FORMAT_LENS = "gimble-lens-1"  # the format name written in camera_lens.json
FORMAT_CALIB = "gimble-calibration-1"  # the format name written in gimble_calibration.json
MAX_THETA_DEG = 88.0                                 # nothing at or beyond 88 degrees off the axis is ever used (the depth is the z distance)


# ---------------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------------

def _K(K):
    # A 3 x 3 copy as decimals, so the caller's matrix is never changed.
    K = np.asarray(K, float).reshape(3, 3).copy()
    return K


def _empty():
    # Empty columns, rows and depths.
    return np.empty(0, int), np.empty(0, int), np.empty(0)


def fisheye_theta_d(theta, D):
    """theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)."""
    # Theta squared.
    t2 = theta * theta
    # The polynomial written in nested form, which is cheaper to work out.
    return theta * (1.0 + t2 * (D[0] + t2 * (D[1] + t2 * (D[2] + t2 * D[3]))))


def fisheye_dtheta_d(theta, D):
    # Theta squared.
    t2 = theta * theta
    # The slope of that curve (its derivative): used by Newton's method and to find where the curve stops rising.
    return 1.0 + t2 * (3 * D[0] + t2 * (5 * D[1] + t2 * (7 * D[2] + t2 * 9 * D[3])))


# ---------------------------------------------------------------------------------------------------------------------------
# FisheyeLens
# ---------------------------------------------------------------------------------------------------------------------------

class FisheyeLens:
    """Kannala-Brandt fisheye (OpenCV's cv2.fisheye with no skew).  p_pixel = K . (theta_d / r) . (x, y)  with r = |(x, y)|, theta = atan2(r, z)."""
    # The name written to the file.
    model = "fisheye"

    def __init__(self, K, D, size, valid_theta_deg=None):
        # The camera matrix.
        self.K = _K(K)
        # The four bending coefficients (k1 to k4).
        self.D = np.asarray(D, float).reshape(-1)[:4].copy()
        # Fewer than 4 were given: pad with zeros.
        if len(self.D) < 4:
            self.D = np.concatenate([self.D, np.zeros(4 - len(self.D))])
        # The picture size the lens was calibrated for (width, height).
        self.size = (int(size[0]), int(size[1]))
        # The angle where the bending curve stops rising.
        self.theta_mono = self._monotonic_limit()
        # Never use 88 degrees or more.
        limit = math.radians(MAX_THETA_DEG)
        # The calibration said how far out the lens is valid.
        if valid_theta_deg:
            # Use the smaller of the two limits.
            limit = min(limit, math.radians(float(valid_theta_deg)))
        # The usable angle: it also never goes past the curve's turning point.
        self.theta_max = min(limit, self.theta_mono)

    # the curve theta -> theta_d only makes sense while it rises
    def _monotonic_limit(self):
        # Angles from 0 to 150 degrees in fine steps.
        th = np.linspace(0.0, math.radians(150.0), 3001)
        # The curve's slope at each of them.
        d = fisheye_dtheta_d(th, self.D)
        # Where it has flattened out or turned round.
        bad = np.nonzero(d <= 1e-3)[0]
        # The first such angle, or 150 degrees if there is none.
        return float(th[bad[0]]) if len(bad) else float(th[-1])

    @property
    def valid_theta_deg(self):
        # The usable angle in degrees.
        return math.degrees(self.theta_max)

    @property
    def dist(self):                                   # what old code calls "dist": the coefficients
        return self.D

    def tolist(self):
        # The coefficients as a plain list.
        return self.D.tolist()

    def scaled_to(self, w, h):
        # Already that size: this lens will do.
        if (int(w), int(h)) == self.size:
            return self
        # How much bigger or smaller the new picture is, across and down.
        sx, sy = w / self.size[0], h / self.size[1]
        # A copy of the camera matrix; its first two rows are scaled below.
        K = self.K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        # A new lens for the new size (the bending coefficients do not change).
        return FisheyeLens(K, self.D, (w, h), self.valid_theta_deg)

    # ---- forward ----
    def project(self, pts):
        """(N,3) camera-frame points -> (uv (N,2), ok (N,)).  ok: in front of the camera and inside the lens's usable angle."""
        # N points, each with x, y, z in the camera frame.
        pts = np.asarray(pts, float).reshape(-1, 3)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        # How far each point is from the viewing axis, sideways.
        r = np.hypot(x, y)
        # The angle off the axis.
        theta = np.arctan2(r, z)
        # Usable: in front of the camera and within the lens's angle.
        ok = (theta <= self.theta_max) & (z > 0)
        # The bent angle (the angle is capped where the curve turns round).
        td = fisheye_theta_d(np.minimum(theta, self.theta_mono), self.D)
        # Avoid warnings for a point on the axis (r = 0).
        with np.errstate(divide="ignore", invalid="ignore"):
            # The scale from the point's x, y to the pixel offset: bent angle over r (on the axis: one over z).
            s = np.where(r > 1e-12, td / np.where(r > 1e-12, r, 1.0), 1.0 / np.maximum(z, 1e-12))
        K = self.K
        # The pixel column...
        u = K[0, 0] * x * s + K[0, 2]
        # ...and row.
        v = K[1, 1] * y * s + K[1, 2]
        return np.column_stack([u, v]), ok

    def project_pixels(self, pts_cam, w, h, zmin=0.15):
        """Like the old project(): (u, v, depth) of the points that land inside the w x h picture; depth = z (metres)."""
        pts_cam = np.asarray(pts_cam, float).reshape(-1, 3)
        # No points.
        if not len(pts_cam):
            return np.empty(0), np.empty(0), np.empty(0)
        # The pixels, and which points are usable.
        uv, ok = self.project(pts_cam)
        # Also drop points closer than zmin.
        ok &= pts_cam[:, 2] > zmin
        # And points that land outside the picture.
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        # The column, row and depth of the points that are left.
        return uv[ok, 0], uv[ok, 1], pts_cam[ok, 2]

    # ---- backward ----
    def unproject(self, uv):
        """(N,2) pixels -> (unit rays (N,3), ok (N,)).  ok is False where the pixel is farther out than the lens model reaches."""
        # N pixels, each with a column and a row.
        uv = np.asarray(uv, float).reshape(-1, 2)
        K = self.K
        # The offset from the centre over the focal length: across...
        xn = (uv[:, 0] - K[0, 2]) / K[0, 0]
        # ...and down.
        yn = (uv[:, 1] - K[1, 2]) / K[1, 1]
        # The bent angle (the distance from the centre in those units).
        rd = np.hypot(xn, yn)
        # Start the search at the bent angle itself.
        theta = rd.copy()
        for _ in range(30):                           # Newton on theta_d(theta) = rd, starting at theta = rd
            # How far this guess's bent angle is from the target.
            f = fisheye_theta_d(theta, self.D) - rd
            # A Newton step (the slope is kept above a small number).
            theta = theta - f / np.maximum(fisheye_dtheta_d(theta, self.D), 1e-3)
            # Stay between 0 and the point where the curve turns round.
            theta = np.clip(theta, 0.0, self.theta_mono)
        # A pixel is good when the search reached it and the angle is usable.
        ok = (np.abs(fisheye_theta_d(theta, self.D) - rd) < 1e-9) & (theta <= self.theta_max)
        # Avoid warnings at the centre pixel.
        with np.errstate(divide="ignore", invalid="ignore"):
            # The scale from the offset to the ray's sideways part: sin(theta) over the bent angle (1 at the centre).
            k = np.where(rd > 1e-12, np.sin(theta) / np.where(rd > 1e-12, rd, 1.0), 1.0)
        # Unit rays: the sideways parts and the forward part.
        rays = np.column_stack([xn * k, yn * k, np.cos(theta)])
        return rays, ok

    # ---- file ----
    def to_json(self):
        # Everything needed to rebuild the lens.
        return {"model": "fisheye", "resolution": {"width": self.size[0], "height": self.size[1]},
                "camera_matrix": self.K.tolist(), "distortion_coefficients": self.D.tolist(),
                "valid_theta_deg": round(self.valid_theta_deg, 3)}


# ---------------------------------------------------------------------------------------------------------------------------
# RadtanLens (the old model)
# ---------------------------------------------------------------------------------------------------------------------------

class RadtanLens:
    """The old model: pinhole + OpenCV radial/tangential coefficients, with the old 63-degree cut kept exactly (recordings made
    with it only ever contained points inside that cut)."""
    # The name written to the file.
    model = "radtan"

    def __init__(self, K, dist, size, cut=True):
        # The camera matrix.
        self.K = _K(K)
        # The distortion coefficients.
        self.D = np.asarray(dist, float).reshape(-1).copy()
        # The picture size the lens was calibrated for (width, height).
        self.size = (int(size[0]), int(size[1]))
        # Whether to keep the old 63-degree cut.
        self.cut = bool(cut)

    @property
    def dist(self):
        return self.D

    def tolist(self):
        # The coefficients as a plain list.
        return self.D.tolist()

    @property
    def valid_theta_deg(self):
        # With the cut, points more than 63 degrees off the axis (tan = 2) are not used.
        return math.degrees(math.atan(2.0)) if self.cut else 90.0

    def scaled_to(self, w, h):
        # Already that size: this lens will do.
        if (int(w), int(h)) == self.size:
            return self
        # How much bigger or smaller the new picture is, across and down.
        sx, sy = w / self.size[0], h / self.size[1]
        # A copy of the camera matrix; its first two rows are scaled below.
        K = self.K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        # A new lens for the new size.
        return RadtanLens(K, self.D, (w, h), self.cut)

    def project(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 3)
        # The depths.
        z = pts[:, 2]
        # In front of the camera.
        ok = z > 0
        # With the old cut, only points inside the 63-degree cone count.
        if self.cut:
            # Sideways distance less than twice the depth.
            ok &= (pts[:, 0] ** 2 + pts[:, 1] ** 2) < 4.0 * z * z
        # No pixel (NaN) until one is worked out.
        uv = np.full((len(pts), 2), np.nan)
        if ok.any():
            # OpenCV applies the pinhole and the distortion (no extra turn or shift).
            q, _ = cv2.projectPoints(pts[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.D)
            # Store the pixels.
            uv[ok] = q.reshape(-1, 2)
        return uv, ok

    def project_pixels(self, pts_cam, w, h, zmin=0.15):
        pts_cam = np.asarray(pts_cam, float).reshape(-1, 3)
        # No points.
        if not len(pts_cam):
            return np.empty(0), np.empty(0), np.empty(0)
        # Drop points closer than zmin.
        keep = pts_cam[:, 2] > zmin
        p = pts_cam[keep]
        # The pixels, and which points are usable.
        uv, ok = self.project(p)
        # Usable and inside the picture.
        inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        # The column, row and depth of those.
        return uv[inside, 0], uv[inside, 1], p[inside, 2]

    def _undistort(self, uv):
        """Pixels -> normalised (x/z, y/z) by the usual fixed-point iteration (k1 k2 p1 p2 [k3]); anything else goes to OpenCV."""
        # The camera matrix and the coefficients.
        K, D = self.K, self.D
        # The offset from the centre over the focal length: across...
        x0 = (uv[:, 0] - K[0, 2]) / K[0, 0]
        # ...and down.
        y0 = (uv[:, 1] - K[1, 2]) / K[1, 1]
        # More than 5 coefficients: let OpenCV do it.
        if len(D) > 5:
            return cv2.undistortPoints(uv.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        # The first two radial coefficients...
        k1, k2 = D[0], D[1]
        # ...the tangential ones (0 if missing)...
        p1, p2 = (D[2], D[3]) if len(D) >= 4 else (0.0, 0.0)
        # ...and the third radial one (0 if missing).
        k3 = D[4] if len(D) >= 5 else 0.0
        # Start the search at the distorted point.
        x, y = x0.copy(), y0.copy()
        # Ignore warnings from points far outside the usable area.
        with np.errstate(all="ignore"):
            # Repeat 60 times: each time the guess gets closer.
            for _ in range(60):
                # The squared distance from the centre.
                r2 = x * x + y * y
                # The radial stretch.
                radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
                # The tangential shift across...
                dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
                # ...and down.
                dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
                # Undo both to improve the guess.
                x, y = (x0 - dx) / radial, (y0 - dy) / radial
        return np.column_stack([x, y])

    def unproject(self, uv, tol_px=0.25):
        """Pixels -> rays by undoing the distortion; ok is False where that does not work out: pixels beyond the turning point
        of the old curve (nothing real lands there) and any pixel whose ray does not project back onto it."""
        # N pixels, each with a column and a row.
        uv = np.asarray(uv, float).reshape(-1, 2)
        # No pixels.
        if not len(uv):
            return np.empty((0, 3)), np.empty(0, bool)
        # The undistorted x/z and y/z.
        xy = self._undistort(uv)
        # Add 1 for z...
        rays = np.column_stack([xy, np.ones(len(xy))])
        # ...and make them unit length.
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        # Project the rays back to pixels.
        back, ok = self.project(rays)
        # Allow the NaN pixels of rays that cannot be projected.
        with np.errstate(invalid="ignore"):
            # A ray is only good when it lands back within tol_px of where it started.
            ok &= np.nan_to_num(np.hypot(*(back - uv).T), nan=1e9) < tol_px
        return rays, ok

    def to_json(self):
        # Everything needed to rebuild the lens.
        return {"model": "radtan", "resolution": {"width": self.size[0], "height": self.size[1]},
                "camera_matrix": self.K.tolist(), "distortion_coefficients": self.D.tolist()}


# ---------------------------------------------------------------------------------------------------------------------------
# Making / reading lenses
# ---------------------------------------------------------------------------------------------------------------------------

def lens_from_json(d):
    """A lens from the dict that to_json() writes (also what camera_lens.json and a recording's calibration block hold)."""
    # The picture size: from "resolution" when there is one, else from "image_size".
    size = (d["resolution"]["width"], d["resolution"]["height"]) if "resolution" in d else tuple(d["image_size"])
    # The camera matrix.
    K = d["camera_matrix"]
    # The coefficients (two key names are accepted).
    D = d.get("distortion_coefficients", d.get("distortion"))
    # No model named means the old one.
    model = d.get("model", "radtan")
    # The new kind of lens.
    if model == "fisheye":
        return FisheyeLens(K, D, size, d.get("valid_theta_deg"))
    # Otherwise the old kind (with its cut unless the file says no).
    return RadtanLens(K, D, size, cut=bool(d.get("cut", True)))


def lens_from_meta(meta):
    """The lens a recording's depth maps were made with: the calibration block if the recorder wrote one (new recordings),
    else the old fields (camera_matrix + distortion, a RadtanLens)."""
    # The calibration block, if the recording has one.
    cal = meta.get("calibration") if isinstance(meta, dict) else None
    # A new-style recording: build the lens from the block.
    if isinstance(cal, dict) and isinstance(cal.get("lens"), dict):
        # A copy, so the recording's own data is not changed.
        lj = dict(cal["lens"])
        # Fill in the picture size when the block lacks it.
        lj.setdefault("image_size", meta.get("image_size"))
        return lens_from_json(lj)
    # An old recording: its old fields give the old lens.
    return RadtanLens(meta["camera_matrix"], meta["distortion"], meta["image_size"])


def sample_rays(lens, n=21):
    """A fixed grid of rays across the lens's usable field (for comparing two lenses)."""
    # Angles off the axis from 0 up to the lens's limit (at most 75 degrees; 60 when the lens has no limit).
    th = np.linspace(0.0, min(lens.theta_max if hasattr(lens, "theta_max") else math.radians(60), math.radians(75)), n)
    # 24 directions round the axis.
    ph = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    # Every pair of the two.
    T, P = np.meshgrid(th, ph)
    # As flat lists.
    T, P = T.ravel(), P.ravel()
    # Unit rays: the sideways parts and the forward part.
    return np.column_stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)])


def same_lens(a, b, tol_px=0.05):
    """True when a and b put the same rays at the same pixels (to tol_px) - whatever their parameters look like."""
    # A missing lens is never the same.
    if a is None or b is None:
        return False
    # Different picture sizes.
    if a.size != b.size:
        return False
    # Different kinds of lens.
    if a.model != b.model:
        return False
    # The same set of rays for both.
    rays = sample_rays(a)
    # Where each lens puts them.
    ua, oka = a.project(rays)
    ub, okb = b.project(rays)
    # The rays that both lenses can place.
    both = oka & okb
    # They disagree about which rays are usable.
    if (oka != okb).any():
        return False
    # Nothing to compare: call them the same.
    if not both.any():
        return True
    # The biggest gap in pixels must be within the tolerance.
    return float(np.nanmax(np.hypot(*(ua[both] - ub[both]).T))) <= tol_px


def lens_id(lens):
    """A short name for a lens (shown in logs): a hash of the model, the picture size and the parameters, rounded."""
    # The lens's model, size and rounded numbers as text.
    s = json.dumps([lens.model, list(lens.size), np.round(lens.K, 2).tolist(), np.round(lens.D, 6).tolist()])
    # The first 10 characters of its hash.
    return hashlib.sha1(s.encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------------------------------------------------------
# camera_lens.json
# ---------------------------------------------------------------------------------------------------------------------------

def load_lens(path):
    """(lens, info dict) from camera_lens.json, or (None, None) when there is none / it can't be read."""
    try:
        with open(path, encoding="utf-8") as f:
            # Read the file.
            d = json.load(f)
        # Not a lens file.
        if d.get("format") != FORMAT_LENS:
            return None, None
        # Build the lens.
        lens = lens_from_json(d)
        return lens, d
    except (OSError, ValueError, KeyError, TypeError):
        # Missing, unreadable or malformed: no lens.
        return None, None


def save_lens(path, lens, camera_index, fit=None):
    """Writes camera_lens.json (the old one is kept as .bak)."""
    # The file's content to start with: the format, the camera number and the time.
    d = {"format": FORMAT_LENS, "camera_index": int(camera_index), "saved": datetime.datetime.now().isoformat(timespec="seconds")}
    # Add the lens.
    d.update(lens.to_json())
    if fit:
        # Add how well the fit went, if that was given.
        d["fit"] = fit
    # An older file exists: keep a copy of it as .bak.
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                # Read the old file...
                old = f.read()
            with open(path + ".bak", "wb") as f:
                # ...and write it out as .bak.
                f.write(old)
        except OSError:
            # Could not keep a copy: carry on.
            pass
    # Write to a side file first...
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    # ...then swap it into place, so a half-written file is never left.
    os.replace(tmp, path)
    return d


# ---------------------------------------------------------------------------------------------------------------------------
# The calibration block (lens + LiDAR alignment): what a recording's meta.json and gimble_calibration.json hold
# ---------------------------------------------------------------------------------------------------------------------------

def calibration_id(lens, R, t):
    # The lens id and the rounded rotation and shift, as text.
    s = json.dumps([lens_id(lens), np.round(np.asarray(R, float), 5).tolist(), np.round(np.asarray(t, float), 4).tolist()])
    # The first 12 characters of its hash.
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def calibration_block(lens, R, t, note=""):
    """p_cam = R @ p_lidar + t, depth = z of p_cam, pixel = lens.project(p_cam).  Everything the Trainer needs to redo a depth map."""
    # The rotation as a 3 x 3 array.
    R = np.asarray(R, float).reshape(3, 3)
    # The shift as 3 numbers.
    t = np.asarray(t, float).reshape(3)
    # The lens as a dict...
    lj = lens.to_json()
    # ...with its picture size added.
    lj["image_size"] = [lens.size[0], lens.size[1]]
    # The block: format, id, note, lens, and the rotation and shift from LiDAR to camera.
    return {"format": FORMAT_CALIB, "id": calibration_id(lens, R, t), "note": note,
            "lens": lj, "R_camera_from_lidar": R.tolist(), "t_camera_from_lidar_m": t.tolist()}


def parse_calibration(d):
    """(lens, R, t, id) from a calibration block, a gimble_calibration.json, or a meta.json that has a calibration block."""
    # A meta.json: take its calibration block.
    if "calibration" in d and isinstance(d["calibration"], dict):
        d = d["calibration"]
    # A copy of the lens part.
    lj = dict(d["lens"])
    # Build the lens.
    lens = lens_from_json(lj)
    # The lens, the rotation, the shift and the id.
    return lens, np.array(d["R_camera_from_lidar"], float), np.array(d["t_camera_from_lidar_m"], float), d.get("id")


def write_calibration_file(path, lens, R, t, note=""):
    # The block to save.
    d = calibration_block(lens, R, t, note)
    # Add the time it was saved.
    d["saved"] = datetime.datetime.now().isoformat(timespec="seconds")
    # Write to a side file first...
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    # ...then swap it into place.
    os.replace(tmp, path)
    return d
