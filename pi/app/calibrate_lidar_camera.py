"""
calibrate_lidar_camera.py

Automatic LiDAR-to-camera calibration using the four ArUco squares on your wall
(target_layout.json from measure_targets.py).

The idea
--------
The camera can see the four squares, and because their real positions on the wall
are known, it can compute exactly where the wall is relative to itself (a plane:
normal direction + distance). The LiDAR can't see the squares, but it measures
the wall itself as hundreds of points, from which it fits the same plane in its
own coordinates. Each still capture gives one such pair of planes. Views taken
from different angles give different plane pairs, and the single rigid transform
(rotation + offset) that makes all of them agree IS the LiDAR-to-camera
calibration. The solver reports how uncertain each number is, so you can see when
you've captured enough.

How to use
----------
  1. Run:  python calibrate_lidar_camera.py
     (Use the LiDAR/camera overlay tool first if you can: its saved
      lidar_camera_extrinsics.json is used as a starting guess to pick out the
      wall points. A rough alignment - a few degrees - is enough.)
  2. Face the wall 0.9-1.4 m away so all four squares are in view. The status
     line turns green (READY) when the pose is stable.
  3. Press SPACE (or Capture). Keep the rig as steady as you can for ~2 s (small shake is fine).
     Or tick Auto-capture and just move between poses.
  4. Change the view each time: rotate the rig left/right (yaw) and up/down
     (pitch) by 10-20 degrees, and vary the distance. Keep >= 3 squares visible.
     The panel shows how much angle coverage you have and when it's enough.
  5. From 6 views the solver runs after every capture and shows the result with
     uncertainties. Check "Show LiDAR dots" to see the LiDAR points drawn on the
     camera image using the current result.
  6. Save extrinsics: writes lidar_camera_extrinsics.json (the old one is kept
     as .bak) which lidar_camera_overlay.py loads automatically.

Every capture is stored in calibration_data/<session>/ (camera image + LiDAR
points + measured planes) and calibration_session.json, so a solve can be redone
offline with:   python calibrate_lidar_camera.py --solve-only calibration_data/<session>

Notes
-----
* Depth along the viewing direction can't be told apart from a constant LiDAR
  range offset (they look identical when facing a flat wall). Expect a few mm of
  uncertainty there; it doesn't matter for coloring points.
* Needs: numpy, scipy, opencv-python (aruco included), and the other files in this folder.
"""
import argparse  # command-line options
import json  # reads and writes the settings and session files
import math  # angles and square roots
import os  # file paths
import sys  # exit messages
import time  # clocks
from collections import deque  # a short list that forgets its oldest items

import numpy as np  # numpy: arrays

try:
    import cv2  # OpenCV, including its square detector (ArUco)
except ImportError:
    # Stop with a clear message when OpenCV is missing.
    sys.exit("This script needs opencv-python:  pip install opencv-python")
try:
    from scipy.optimize import least_squares  # the solver that fits the rotation and the shift
except ImportError:
    # Stop with a clear message when scipy is missing.
    sys.exit("scipy is required:  pip install scipy")

# Shared with the overlay program: the window's colours and sizes, the readers of the camera and alignment files, the button panel, and point projection and drawing.
from lidar_camera_overlay import (
    BG, PAD, PANEL_W, ROW_H, TXT, DIM, HERE, IN_TO_M, Extrinsics, Intrinsics, Ui, axis_map,
    draw_dots, open_camera, project, rot_adj, write_combined_calibration,
)
from measure_targets import rigid_fit, square_corners  # the geometry helpers used for measuring the wall squares
import gimble_lens as GL  # the lens models

ARUCO_DICT = cv2.aruco.DICT_4X4_50  # the square patterns used: 4 x 4 bits, 50 different ones
DEG = math.pi / 180.0  # one degree, in radians


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def skew(v):
    # The 3 x 3 matrix that does a cross product with v.
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.0]])


def exp_so3(w):
    # The turn angle: the length of the rotation vector w (its direction is the axis).
    th = np.linalg.norm(w)
    # Almost no turn: the first-order answer is enough.
    if th < 1e-12:
        return np.eye(3) + skew(w)
    # The turn's axis, as a cross-product matrix.
    K = skew(w / th)
    # Rodrigues's formula: the rotation matrix for that turn.
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def angle_between(a, b):
    # The angle between two unit vectors, in radians (clipped so that rounding cannot break acos).
    return math.acos(float(np.clip(a @ b, -1, 1)))


def adj_angles_deg(R_adj):
    """Inverse of lidar_camera_overlay.rot_adj: R = Rz(roll) Rx(pitch) Ry(yaw) -> (yaw, pitch, roll) deg."""
    from scipy.spatial.transform import Rotation
    # Split the rotation into three turns, in degrees.
    roll, pitch, yaw = Rotation.from_matrix(R_adj).as_euler("ZXY", degrees=True)
    return yaw, pitch, roll


# ---------------------------------------------------------------------------
# Target layout + camera-side plane (PnP)
# ---------------------------------------------------------------------------


def load_layout(path):
    """target_layout.json -> {id: (4,3) corner coords in metres, wall frame, z=0}.
    Each square is refit as an ideal square of the reference edge length (rigid fit to the
    four hand-marked corners), which averages out click noise."""
    with open(path) as f:
        d = json.load(f)
    # The squares' edge length, in mm.
    s = float(d["square_edge_mm"])
    # A perfect square of that size.
    ideal = square_corners(s)
    out = {}
    # Each square on the wall.
    for k, t in d["tags"].items():
        # Its four clicked corners.
        meas = np.array(t["corners_mm"], float)
        # The turn and shift that put a perfect square onto them.
        R, tr = rigid_fit(ideal, meas)
        # The perfect square, moved there.
        fitted = ideal @ R.T + tr
        # Keep it in metres, with z = 0 (the wall is flat).
        out[int(k)] = np.column_stack([fitted / 1000.0, np.zeros(4)])
    return out


class _LegacyDetector:
    """OpenCV < 4.7 (e.g. the python3-opencv package on Raspberry Pi OS Bookworm, 4.6)."""

    def __init__(self, dictionary, params):
        self.d, self.p = dictionary, params

    def detectMarkers(self, gray):
        # The older OpenCV call, wrapped so that both versions look the same.
        return cv2.aruco.detectMarkers(gray, self.d, parameters=self.p)


def make_detector():
    # The family of square patterns.
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    # A newer OpenCV (4.7 or later).
    if hasattr(cv2.aruco, "ArucoDetector"):
        # The detector's settings.
        p = cv2.aruco.DetectorParameters()
        # Place the corners to sub-pixel accuracy...
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        # ...searching a small window around each one.
        p.cornerRefinementWinSize = 5
        return cv2.aruco.ArucoDetector(d, p)
    # An older OpenCV: the same settings, set up the old way.
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 5
    return _LegacyDetector(d, p)


def detect_pose(det, frame, K, dist, layout):
    """Find the tags and solve the camera pose against the wall.
    dist is the old coefficient array, or a gimble_lens lens object (fisheye): then the corners are first turned into viewing
    directions by the lens, and the pose is solved on those.
    Returns dict(n_tags, ids, corners (list of (4,2)), and if solved: n, d, rms, rvec, tvec); rms is in picture pixels."""
    # Detection works on a grey picture.
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Find the squares.
    corners, ids, _ = det.detectMarkers(gray)
    # The answer so far: nothing solved.
    res = dict(n_tags=0, ids=[], corners=[], solved=False)
    if ids is None:
        return res
    # Matching lists: each square's real corners, and where they are in the picture.
    obj, img = [], []
    # Each square found.
    for c, i in zip(corners, ids.ravel()):
        # Only those that are on the wall layout.
        if int(i) in layout:
            # Its real corners (metres).
            obj.append(layout[int(i)])
            # Its corners in the picture.
            img.append(c.reshape(4, 2))
            res["ids"].append(int(i))
            res["corners"].append(c.reshape(4, 2))
    res["n_tags"] = len(res["ids"])
    if res["n_tags"] == 0:
        return res
    # Stack them into one list of points each.
    obj = np.vstack(obj).astype(np.float64)
    img = np.vstack(img).astype(np.float64)
    # A lens object (fisheye), or None when the old distortion numbers are given.
    lens = dist if hasattr(dist, "unproject") else None
    try:
        # A lens object: first turn each corner into a viewing direction.
        if lens is not None:
            # The direction each corner looks in.
            rays, ok = lens.unproject(img)
            ok &= rays[:, 2] > 0.17                       # within ~80 degrees of the axis: the pose is solved on x/z, y/z
            # Fewer than 4 usable corners: give up.
            if ok.sum() < 4:
                return res
            # The directions as x/z and y/z: the corners as an ideal pinhole camera would see them.
            nrm = (rays[ok][:, :2] / rays[ok][:, 2:3]).astype(np.float64)
            # The matching real corners.
            o_ok = obj[ok]
            # Solve the camera's pose from the squares (IPPE is a method for flat targets).
            okp, rvec, tvec = cv2.solvePnP(o_ok, nrm, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
            if not okp:
                return res
            # Polish the pose with a least-squares refinement (Levenberg-Marquardt).
            rvec, tvec = cv2.solvePnPRefineLM(o_ok, nrm, np.eye(3), None, rvec, tvec)
        else:
            # All the corners are used.
            ok = np.ones(len(obj), bool)
            # The same, with the old distortion numbers.
            okp, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
            if not okp:
                return res
            rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    # OpenCV could not solve it.
    except cv2.error:
        return res
    # Where the real corners should appear with this pose.
    proj = project_with(obj, rvec, tvec, K, dist)
    # The root-mean-square gap between those and the detected corners, in pixels.
    rms = float(np.sqrt(np.mean(np.sum((proj[ok] - img[ok]) ** 2, axis=1))))
    # The pose's rotation, as a matrix.
    R, _ = cv2.Rodrigues(rvec)
    # The wall's direction (its normal), as the camera sees it.
    n = R[:, 2].copy()
    # The pose's shift.
    t = tvec.ravel()
    # The distance from the camera to the wall plane.
    d = float(n @ t)
    # Make the distance positive by flipping the normal.
    if d < 0:
        n, d = -n, -d
    # Add the answer.
    res.update(solved=True, n=n, d=d, rms=rms, rvec=rvec, tvec=tvec, obj=obj)
    return res


def project_with(obj, rvec, tvec, K, dist):
    """(N,2) picture pixels of wall points obj for the pose rvec, tvec, with the lens object or the old coefficients."""
    # A lens object.
    if hasattr(dist, "project"):
        # The rotation matrix.
        R, _ = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))
        # The points in camera coordinates.
        pc = obj @ R.T + np.asarray(tvec, float).reshape(1, 3)
        # Project them with the lens.
        return dist.project(pc)[0]
    # The old distortion numbers: use OpenCV's own function.
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    return proj.reshape(-1, 2)


# ---------------------------------------------------------------------------
# LiDAR-side plane
# ---------------------------------------------------------------------------


def fit_plane_svd(P):
    # The middle of the points.
    c = P.mean(0)
    # Find the directions the points spread in (SVD).
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    # The direction with the least spread is the plane's normal.
    n = Vt[2]
    # The plane's distance from the origin.
    d = float(n @ c)
    # Make the distance positive.
    if d < 0:
        n, d = -n, -d
    return n, d


def ransac_plane(P, thr, iters=500, seed=0, sub=8000):
    # Random numbers (the same every run).
    rng = np.random.default_rng(seed)
    # Use at most `sub` points, chosen at random, to keep it fast.
    S = P if len(P) <= sub else P[rng.choice(len(P), sub, replace=False)]
    # `iters` sets of 3 random points.
    idx = rng.integers(0, len(S), (iters, 3))
    # The three points of each set.
    a, b, c = S[idx[:, 0]], S[idx[:, 1]], S[idx[:, 2]]
    # Each set's plane direction (a normal).
    nn = np.cross(b - a, c - a)
    nr = np.linalg.norm(nn, axis=1)
    # Drop the sets whose points are in a line.
    good = nr > 1e-9
    # Make the normals length 1.
    nn = nn[good] / nr[good, None]
    # Each plane's distance from the origin.
    dd = np.einsum("ij,ij->i", nn, a[good])
    # The best plane so far, and how many points it has.
    best, best_cnt = None, -1
    # Test the planes 100 at a time.
    for i0 in range(0, len(nn), 100):
        # Every point's distance from each of those planes.
        dist = np.abs(S @ nn[i0:i0 + 100].T - dd[i0:i0 + 100])
        # How many points are within thr of each plane.
        cnt = (dist < thr).sum(0)
        # The best plane of this batch.
        j = int(np.argmax(cnt))
        # Better than any so far: keep it.
        if cnt[j] > best_cnt:
            best_cnt, best = int(cnt[j]), (nn[i0 + j], dd[i0 + j])
    # (normal, distance) of the plane with the most points close to it.
    return best


def extract_wall_plane(pts_xyz, pred, prior_R, prior_t, K, w, h, band=0.25, thr=0.015,
                       min_range=0.25, max_range=6.0, lens=None):
    """
    pts_xyz: (N,3) LiDAR points (lidar frame).
    pred: (n_l, d_l) plane predicted from the camera plane + prior extrinsics (lidar frame).
    Returns dict or (None, reason).
    """
    # Each point's distance from the LiDAR.
    r = np.linalg.norm(pts_xyz, axis=1)
    # Keep the points between min_range and max_range.
    P = pts_xyz[(r > min_range) & (r < max_range)]
    # Too few points to work with.
    if len(P) < 500:
        return None, f"only {len(P)} LiDAR points (is it streaming?)"
    # The points in camera coordinates, using the starting-guess alignment.
    pc = P @ prior_R.T + prior_t
    # Their depth in front of the camera.
    z = pc[:, 2]
    if lens is not None:                              # the real lens (fisheye): where the point really lands in the picture
        uv, lok = lens.project(pc)
        u, v = uv[:, 0], uv[:, 1]
        with np.errstate(invalid="ignore"):
            # In view: in front of the camera and no more than 5 % outside the picture's edges.
            inview = lok & (z > 0.15) & (u > -0.05 * w) & (u < 1.05 * w) & (v > -0.05 * h) & (v < 1.05 * h)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            # Where each point lands in a simple pinhole picture.
            u = K[0, 0] * pc[:, 0] / z + K[0, 2]
            v = K[1, 1] * pc[:, 1] / z + K[1, 2]
        # In view, as above.
        inview = (z > 0.15) & (u > -0.05 * w) & (u < 1.05 * w) & (v > -0.05 * h) & (v < 1.05 * h)
    # The expected wall plane.
    n_p, d_p = pred
    # The points within `band` metres of the expected wall.
    near = np.abs(P @ n_p - d_p) < band
    # The candidate wall points: in view and near the expected wall.
    Q = P[inview & near]
    # Too few: the starting alignment may be wrong.
    if len(Q) < 400:
        return None, (f"only {len(Q)} LiDAR points near the expected wall - is the overlay alignment "
                      f"roughly right? (run lidar_camera_overlay.py first)")
    # Find the plane that most of them lie on.
    res = ransac_plane(Q, thr)
    if res is None:
        return None, "plane search failed"
    # Its normal and distance.
    n, d = res
    # Refine four times: keep the points close to the plane, refit it, and tighten to 10 mm.
    for thr_i in (thr, thr, 0.010, 0.010):
        # The points near the plane.
        inl = np.abs(Q @ n - d) < thr_i
        # Too few left.
        if inl.sum() < 100:
            return None, "no consistent plane found"
        # Refit the plane to them.
        n, d = fit_plane_svd(Q[inl])
    # The final wall points: within 10 mm of the plane.
    inl = np.abs(Q @ n - d) < 0.010
    # Those points.
    I = Q[inl]
    # How far they are from the plane, on average (root-mean-square).
    rms = float(np.sqrt(np.mean((I @ n - d) ** 2)))
    # Their middle.
    c = I.mean(0)
    # How widely they spread along each direction (sv[1] is the spread across the narrower side of the wall patch).
    sv = np.linalg.svd(I - c, compute_uv=False) / math.sqrt(len(I))
    # Too few wall points.
    if len(I) < 600:
        return None, f"too few wall points ({len(I)})"
    # The points cover too small an area.
    if sv[1] < 0.12:
        return None, "wall points cover too small an area"
    # The share of the candidates that are wall points.
    frac = len(I) / len(Q)
    # The plane found faces the wrong way.
    if angle_between(n, n_p) > 30 * DEG:
        return None, "found plane disagrees with expected wall orientation by >30 deg"
    # The plane, how many points it has, how flat they are, and a thinned-out set of them (about 4000) for drawing.
    return dict(n=n, d=d, n_inliers=int(len(I)), rms=rms, frac=float(frac), spread=float(sv[1]),
                inlier_pts=I[:: max(1, len(I) // 4000)]), ""


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


def solve_extrinsics(views, prior_R, prior_t, sig_ang_deg=1.0, sig_d_mm=8.0, sig_prior_t_mm=100.0,
                     robust=True):
    """
    views: list of dicts with n_c, d_c (camera plane) and n_l, d_l (LiDAR plane).
    Finds R, t with  p_cam = R p_lidar + t  so that  n_c = R n_l  and  d_c = d_l + n_c . t.
    """
    # The noise assumed for angles (radians), distances (metres) and the starting-guess shift (metres).
    sa, sd, sp = sig_ang_deg * DEG, sig_d_mm / 1000.0, sig_prior_t_mm / 1000.0
    # Each view's camera plane (normal Nc and distance Dc)...
    Nc = np.array([v["n_c"] for v in views])
    Dc = np.array([v["d_c"] for v in views])
    # ...and LiDAR plane (normal Nl and distance Dl).
    Nl = np.array([v["n_l"] for v in views])
    Dl = np.array([v["d_l"] for v in views])
    # The number of views.
    m = len(views)
    # Init: Kabsch on normals, then linear solve for t
    Hm = Nl.T @ Nc
    U, _, Vt = np.linalg.svd(Hm)
    R0 = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    # All the LiDAR normals are the same, so the rotation cannot be found: keep the starting guess.
    if m >= 2 and np.linalg.matrix_rank(Nl - Nl.mean(0), tol=1e-3) < 1:
        R0 = prior_R
    Nc0 = Nl @ R0.T
    # Solve for the shift: a straight-line fit, with a weak pull toward the starting-guess shift.
    t0, *_ = np.linalg.lstsq(np.vstack([Nc0, np.eye(3) * (sd / sp)]),
                             np.concatenate([Dc - Dl, prior_t * (sd / sp)]), rcond=None)

    # Turn the 6 unknowns into a rotation (a small extra turn on top of R0) and a shift.
    def unpack(x):
        return exp_so3(x[:3]) @ R0, x[3:6]

    # How far the planes are from agreeing for a guess x, each error divided by its assumed noise.
    def resid(x):
        R, t = unpack(x)
        # The LiDAR normals turned into the camera's frame.
        Np = Nl @ R.T
        # How much the normals differ.
        r1 = (Nc - Np) / sa
        # How much the plane distances differ.
        r2 = (Dc - (Dl + np.einsum("ij,j->i", Np, t))) / sd
        # A weak pull toward the starting-guess shift.
        r3 = (t - prior_t) / sp
        return np.concatenate([r1.ravel(), r2, r3])

    # The start: no extra turn, and the shift found above.
    x0 = np.concatenate([np.zeros(3), t0])
    # Adjust the 6 numbers until the errors are as small as possible; a robust "soft L1" loss makes bad views count less.
    sol = least_squares(resid, x0, loss="soft_l1" if robust else "linear", f_scale=2.0, x_scale="jac")
    # The result.
    R, t = unpack(sol.x)
    # How the errors change with each number.
    J = sol.jac
    # Degrees of freedom: 4 equations per view minus the 6 unknowns.
    dof = max(1, 4 * m - 6)
    # The errors at the solution.
    r = resid(sol.x)
    # A reduced chi-squared (the view errors only): about 1 when the errors match the assumed noise.
    chi2 = float(np.sum(r[: 4 * m] ** 2) / dof)
    try:
        # The uncertainty of the 6 numbers (covariance), scaled up when the fit is worse than expected.
        cov = np.linalg.inv(J.T @ J) * max(1.0, chi2)
    # It cannot be worked out: report NaN.
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), np.nan)
    # The uncertainty of each number (standard deviation).
    sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    # The LiDAR normals in the camera's frame, with the final rotation.
    Np = Nl @ R.T
    # For each view: the angle and distance left over, and a score.
    per_view = []
    for i in range(m):
        # The angle between the two planes' normals, in degrees.
        ang = angle_between(Nc[i], Np[i]) / DEG
        # The leftover distance, in mm.
        dres = (Dc[i] - (Dl[i] + Np[i] @ t)) * 1000.0
        # Plus a combined score in units of the assumed noise (large means an outlier).
        per_view.append((ang, dres, math.sqrt((ang * DEG / sa) ** 2 + (dres / 1000 / sd) ** 2)))
    # The rotation, the shift, their uncertainties (angles in degrees, shift in mm), the fit quality and the per-view errors.
    return dict(R=R, t=t, sigma_rot_deg=sig[:3] / DEG, sigma_t_mm=sig[3:] * 1000.0, chi2_red=chi2,
                per_view=per_view, cov=cov)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def write_extrinsics(out, M, est, n_views, lens=None):
    """Write the overlay-compatible extrinsics file (old file is kept as .bak).  lens: the lens this alignment was found with
    (its id is written, so the programs can tell when the lens changed afterwards)."""
    # The solved rotation and shift.
    R, t = est["R"], est["t"]
    # The rotation relative to the axis mapping M.
    Radj = R @ M.T
    # As three angles.
    yaw, pitch, roll = adj_angles_deg(Radj)
    # The camera's position.
    c = -Radj.T @ t
    # What goes in the file: the axis mapping, the camera position, the angles, the rotation and shift, and the uncertainties with the date.
    data = {"axis_map_rows_are_camera_xyz_in_lidar_axes": M.tolist(),
            "camera_position_m": c.tolist(),
            "yaw_pitch_roll_deg": [yaw, pitch, roll],
            "R_camera_from_lidar": R.tolist(), "t_camera_from_lidar_m": t.tolist(),
            "calibration": dict(views=n_views, sigma_rot_deg=est["sigma_rot_deg"].tolist(),
                                sigma_t_mm=est["sigma_t_mm"].tolist(), chi2_reduced=est["chi2_red"],
                                saved=time.strftime("%Y-%m-%d %H:%M:%S"))}
    # Also record which lens it was found with.
    if lens is not None:
        data["calibration"]["lens_id"] = GL.lens_id(lens)
        data["calibration"]["lens_model"] = lens.model
    # Keep the old file as .bak.
    if os.path.exists(out):
        try:
            os.replace(out, out + ".bak")
        except OSError:
            pass
    # Write the new file.
    with open(out, "w") as f:
        json.dump(data, f, indent=2)


COVER_YAW, COVER_PITCH, COVER_DIST = 35.0, 30.0, 0.30  # the spans wanted: 35 degrees of yaw, 30 of pitch and 0.30 m of distance


# The calibration window: reads the camera and the LiDAR, captures views and solves the alignment.
class Calibrator:
    def __init__(self, args, hardware=True):
        self.args = args
        # The camera file: matrix, distortion, picture size and the lens if there is one.
        self.intr = Intrinsics(args.intrinsics)
        # The squares' real positions.
        self.layout = load_layout(args.layout)
        # The square detector.
        self.det = make_detector()
        # The camera matrix, and the lens or distortion numbers.
        self.K, self.dist = self.intr.K, self.intr.dist
        # The picture size.
        self.w, self.h = self.intr.width, self.intr.height
        # The camera number to open.
        self.cam_idx = args.camera if args.camera is not None else self.intr.camera_index
        # The camera number the camera file was made for.
        self.calib_idx = self.intr.camera_index
        # prior extrinsics (camera <- lidar)
        sx = 1.0
        # The default starting guess: an axis mapping and an offset of 3.76 inches.
        ext = Extrinsics(axis_map("+z", "-x"), [sx * 3.76 * IN_TO_M, 0.0, 0.0])
        # Where the starting guess came from (shown in the panel).
        self.prior_source = "default axes + 3.76 in offset"
        # Use the saved alignment instead, when there is one.
        if os.path.exists(args.extrinsics):
            try:
                with open(args.extrinsics) as f:
                    ext = Extrinsics.from_json(json.load(f))
                self.prior_source = os.path.basename(args.extrinsics)
            # Unreadable: keep the default.
            except (OSError, KeyError, ValueError):
                pass
        # The adjusting rotation from the saved angles.
        Radj = rot_adj(*ext.ang)
        # The axis mapping.
        self.M = ext.M.copy()
        # The starting-guess rotation...
        self.prior_R = Radj @ ext.M
        # ...and shift, camera from LiDAR.
        self.prior_t = -Radj @ ext.c
        self.est = None                  # solver result
        # The captured views.
        self.views = []
        # The fewest squares a view needs.
        self.min_tags = args.min_tags
        # How long a capture lasts, in seconds.
        self.capture_s = args.capture_seconds
        # Whether the LiDAR dots are drawn.
        self.show_dots = True
        # Auto-capture starts off.
        self.auto = False
        # The message shown on the picture, and when it goes away.
        self.msg, self.msg_until = "", 0.0
        # Set to False to end the loop.
        self.running = True
        # A request to step to the next or previous camera (+1 or -1)...
        self.pending_cam = 0
        # ...or to a camera number that was typed.
        self.pending_cam_abs = None
        # The camera.
        self.cap = None
        # The LiDAR receiver.
        self.receiver = None
        self.cap_state = None            # active capture
        self.hist = deque(maxlen=60)     # (t, n, d) of recent solved poses
        # When auto-capture last fired.
        self.last_auto = 0.0
        # The latest pose found from the squares.
        self.pose = None
        # Where the mouse is.
        self.mouse = (0, 0)
        # A button being held down, and when it repeats next.
        self.held = None
        # How much bigger than the camera's picture the window is.
        self.scale = args.scale
        # The folder for this session's files.
        self.session_dir = None
        # The wall points of the latest view.
        self.lidar_pts_preview = None
        # The button panel, starting at the right edge of the picture.
        self.ui = Ui(int(self.w * self.scale))
        # Add the buttons.
        self._build_ui()
        # Open the camera and start the LiDAR receiver (not done when hardware is False).
        if hardware:
            self.cap = self._open(self.cam_idx)
            if self.cap is None:
                # Stop with a message when the camera will not open.
                sys.exit(f"Couldn't open camera index {self.cam_idx}. Use --camera N.")
            try:
                # The LiDAR receiver (an older file name is tried if this one is missing).
                from lidar_receiver import LidarReceiver
            except ImportError:
                from lidar_live_viewer import LidarReceiver
            # Listen for the LiDAR's packets, keeping the last second of points.
            self.receiver = LidarReceiver(args.local_ip, args.local_port, 1.0)
            # Start listening.
            self.receiver.start()

    # ---- resources ----
    def _open(self, idx):
        # Open the camera at the camera file's picture size.
        cap = open_camera(idx, self.intr.width, self.intr.height)
        if cap is None:
            return None
        # Read a test frame.
        ok, fr = cap.read()
        if not ok:
            cap.release()
            return None
        # Warn when the camera's picture is not the size the camera file is for.
        if fr.shape[1] != self.intr.width or fr.shape[0] != self.intr.height:
            self.flash(f"Camera is {fr.shape[1]}x{fr.shape[0]}, intrinsics are for "
                       f"{self.intr.width}x{self.intr.height}!", 6)
        return cap

    def flash(self, text, secs=3.0):
        # Show the text on the picture until secs have passed...
        self.msg, self.msg_until = text, time.time() + secs
        # ...and print it as well.
        print(text)

    def current_R_t(self):
        # Use the solved alignment when there is one, otherwise the starting guess.
        if self.est is not None:
            return self.est["R"], self.est["t"]
        return self.prior_R, self.prior_t

    # ---- session storage ----
    def ensure_session(self):
        # Make the session folder the first time, named by the date and time.
        if self.session_dir is None:
            self.session_dir = os.path.join(self.args.data_dir, time.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(self.session_dir, exist_ok=True)
        return self.session_dir

    def save_session(self):
        if not self.views:
            return
        # The session file.
        path = os.path.join(self.ensure_session(), "calibration_session.json")
        # The numbers of each view that are saved (the pictures and points are saved separately).
        keep = ("n_c", "d_c", "n_l", "d_l", "n_tags", "pnp_rms_px", "lidar_inliers", "lidar_rms_m",
                "cam_std_deg", "cam_std_mm", "time")
        with open(path, "w") as f:
            # Write the starting guess, the axis mapping, the lens and every view's numbers (arrays become lists).
            json.dump(dict(prior_R=self.prior_R.tolist(), prior_t=self.prior_t.tolist(),
                           axis_map=self.M.tolist(), lens_id=GL.lens_id(self.intr.lens), lens_model=self.intr.lens.model,
                           views=[{k: (v[k].tolist() if isinstance(v[k], np.ndarray) else v[k])
                                   for k in keep if k in v} for v in self.views]), f, indent=1)

    # ---- capture ----
    def start_capture(self):
        # Already capturing.
        if self.cap_state is not None:
            return
        # It needs a good pose with enough squares.
        if not (self.pose and self.pose["solved"] and self.pose["n_tags"] >= self.min_tags):
            self.flash(f"Need {self.min_tags}+ squares in view with a good pose")
            return
        # Start the capture: collect poses until t_end.
        self.cap_state = dict(t_end=time.time() + self.capture_s, samples=[], t0=time.time(), img=None)
        if self.receiver is not None:
            # Make the LiDAR keep the points from the same time window.
            self.receiver.window_seconds = self.capture_s
        self.flash(f"Capturing {self.capture_s:.1f} s - keep the rig as steady as you can", self.capture_s + 0.5)

    def _add_sample(self, pose):
        # Keep this frame's wall normal, distance, error and square count.
        self.cap_state["samples"].append((pose["n"], pose["d"], pose["rms"], pose["n_tags"]))

    def finish_capture(self, frame, pts):
        # End the capture and take its samples.
        st, self.cap_state = self.cap_state, None
        S = st["samples"]
        if self.receiver is not None:
            # Back to keeping 1 second of points.
            self.receiver.window_seconds = 1.0
        # Too few good frames: the squares were lost.
        if len(S) < 5:
            return self.flash("Capture failed: tags lost during capture")
        # All the wall normals seen.
        Ns = np.array([s[0] for s in S])
        # Their average...
        n_c = Ns.mean(0)
        # ...made length 1.
        n_c /= np.linalg.norm(n_c)
        # The typical distance (the median).
        d_c = float(np.median([s[1] for s in S]))
        # How much the normal wandered, in degrees.
        std_deg = float(np.degrees(np.sqrt(np.mean([angle_between(n, n_c) ** 2 for n in Ns]))))
        # How much the distance wandered, in mm.
        std_mm = float(np.std([s[1] for s in S]) * 1000)
        # Small shake is normal (the LiDAR spins, the legs flex): the capture averages the pose over the
        # whole window and more views average the rest out. Only a clear move/bump is refused.
        if std_deg > self.args.max_motion_deg or std_mm > self.args.max_motion_mm:
            return self.flash(f"Rig was moved during the capture ({std_deg:.1f} deg, {std_mm:.0f} mm) - capture again")
        # predicted wall plane in lidar frame from the current best extrinsics
        # The best alignment so far.
        R, t = self.current_R_t()
        # The wall plane as the LiDAR should see it.
        pred = (R.T @ n_c, d_c - n_c @ t)
        # Find the wall in the LiDAR points (using the lens when there is one).
        wall, why = extract_wall_plane(pts[:, :3], pred, R, t, self.K, self.w, self.h, lens=self.intr.lens if self.intr.lens_info else None)
        if wall is None:
            return self.flash("LiDAR wall not found: " + why, 6)
        # This view: the camera's plane, the LiDAR's plane and some quality numbers.
        view = dict(n_c=n_c, d_c=d_c, n_l=wall["n"], d_l=wall["d"], n_tags=int(min(s[3] for s in S)),
                    pnp_rms_px=float(np.mean([s[2] for s in S])), lidar_inliers=wall["n_inliers"],
                    lidar_rms_m=wall["rms"], cam_std_deg=std_deg, cam_std_mm=std_mm,
                    time=time.time())
        # Keep it.
        self.views.append(view)
        # Its number.
        i = len(self.views)
        # The session folder.
        d = self.ensure_session()
        # Save the picture...
        cv2.imwrite(os.path.join(d, f"view_{i:02d}.jpg"), frame)
        # ...and the LiDAR points and the camera plane.
        np.savez_compressed(os.path.join(d, f"view_{i:02d}.npz"), points=pts.astype(np.float32),
                            n_c=n_c, d_c=d_c)
        # Update the session file.
        self.save_session()
        # Keep the wall points of this view.
        self.lidar_pts_preview = wall["inlier_pts"]
        self.flash(f"View {i} captured: {wall['n_inliers']} wall points, plane rms "
                   f"{wall['rms'] * 1000:.1f} mm, camera {view['pnp_rms_px']:.2f} px")
        # Solve again with the new view.
        self.solve()

    def undo(self):
        if self.views:
            # Remove the last view...
            self.views.pop()
            # ...save the shorter list...
            self.save_session()
            # ...and solve again.
            self.solve()
            self.flash(f"Removed last view ({len(self.views)} left)")

    def clear(self):
        # Forget every view and the result; the next capture starts a new folder.
        self.views, self.est, self.session_dir = [], None, None
        self.flash("Cleared all views")

    # ---- solve / save ----
    def solve(self):
        # Too few views for a result.
        if len(self.views) < self.args.min_views:
            self.est = None
            return
        try:
            # Solve for the rotation and shift.
            self.est = solve_extrinsics(self.views, self.prior_R, self.prior_t,
                                        self.args.sigma_deg, self.args.sigma_mm)
        except Exception as e:  # noqa: BLE001
            self.est = None
            self.flash(f"Solve failed: {e}")

    def coverage(self):
        if not self.views:
            return None
        # For each view, the wall's yaw angle (left-right tilt)...
        ys = [math.degrees(math.atan2(v["n_c"][0], v["n_c"][2])) for v in self.views]
        # ...its pitch angle (up-down tilt)...
        ps = [math.degrees(math.atan2(v["n_c"][1], v["n_c"][2])) for v in self.views]
        # ...and its distance.
        ds = [v["d_c"] for v in self.views]
        # How far each one spans: the largest minus the smallest.
        return (max(ys) - min(ys), max(ps) - min(ps), max(ds) - min(ds))

    def save_extrinsics(self):
        # There is no result yet.
        if self.est is None:
            return self.flash(f"Need at least {self.args.min_views} views first")
        # Write the alignment file (the old one is kept as .bak).
        write_extrinsics(self.args.extrinsics, self.M, self.est, len(self.views), lens=self.intr.lens)
        try:
            import gimble_paths as gpaths
            # Also write the combined lens-and-alignment file beside it.
            write_combined_calibration(self.intr.lens, self.args.extrinsics,
                                       os.path.join(os.path.dirname(os.path.abspath(self.args.extrinsics)), GL.CALIB_FILE))
        except Exception as e:  # noqa: BLE001  (the alignment itself is saved; this file can be made again)
            self.flash(f"Saved the alignment, but {GL.CALIB_FILE} could not be written: {e}", 8)
            return
        self.flash(f"Saved {os.path.basename(self.args.extrinsics)} (old one kept as .bak) and {GL.CALIB_FILE}", 5)

    # ---- UI ----
    def _build_ui(self):
        u = self.ui
        # The buttons and controls of the side panel, from top to bottom.
        u.header("Capture")
        u.buttons([("Capture (SPACE)", self.start_capture, False)])
        u.buttons([("Undo last", self.undo, False), ("Clear all", self.clear, False)])
        # Tick boxes for auto-capture and for drawing the LiDAR dots.
        u.check("Auto-capture", lambda: self.auto, lambda v: setattr(self, "auto", v))
        u.check("Show LiDAR dots", lambda: self.show_dots, lambda v: setattr(self, "show_dots", v))
        # A - / + control for how long a capture lasts (1 to 6 s; a typed number is kept between 1 and 10).
        u.stepper("Hold time", lambda: f"{self.capture_s:.1f} s",
                  lambda: setattr(self, "capture_s", max(1.0, self.capture_s - 0.5)),
                  lambda: setattr(self, "capture_s", min(6.0, self.capture_s + 0.5)),
                  raw=lambda: self.capture_s,
                  setv=lambda v: setattr(self, "capture_s", float(np.clip(v, 1.0, 10.0))))
        # The fewest squares a view needs (1 to 4).
        u.stepper("Min squares", lambda: f"{self.min_tags}",
                  lambda: setattr(self, "min_tags", max(1, self.min_tags - 1)),
                  lambda: setattr(self, "min_tags", min(4, self.min_tags + 1)))
        # Step to another camera number with < and >, or type one.
        u.stepper("Camera", lambda: f"#{self.cam_idx}",
                  lambda: setattr(self, "pending_cam", -1), lambda: setattr(self, "pending_cam", 1),
                  dec_label="<", inc_label=">", raw=lambda: self.cam_idx,
                  setv=lambda v: setattr(self, "pending_cam_abs", max(0, int(round(v)))))
        # Save and Quit.
        u.buttons([("Save extrinsics", self.save_extrinsics, False)])
        u.buttons([("Quit", lambda: setattr(self, "running", False), False)])
        # Where the text under the buttons starts.
        self.text_y = u.y + 6

    def on_mouse(self, event, x, y, flags, _):
        # Remember where the mouse is.
        self.mouse = (x, y)
        # A left click.
        if event == cv2.EVENT_LBUTTONDOWN:
            # Which button or number it landed on.
            hit = self.ui.hit(x, y)
            # A typeable number, if that is what was clicked.
            item = hit[2] if hit else None
            # Clicking somewhere else finishes an edit in progress.
            if self.ui.edit is not None and item is not self.ui.edit:
                self.commit_edit()
            # A number: start typing in it.
            if item is not None:
                self.start_edit(item)
            # A button: run it...
            elif hit:
                hit[0]()
                # ...and if it repeats, keep running it while it is held (after 0.4 s).
                if hit[1]:
                    self.held = (hit[0], time.time() + 0.4)
        # The button was released: stop repeating.
        elif event == cv2.EVENT_LBUTTONUP:
            self.held = None

    def start_edit(self, it):
        # Already editing this one.
        if self.ui.edit is it:
            return
        # Finish the other edit first.
        if self.ui.edit is not None:
            self.commit_edit()
        # The number's current value.
        v = it["raw"]()
        # Start editing: the box shows the value, and the first key typed replaces it.
        self.ui.edit, self.ui.buf, self.ui.fresh = it, (f"{v:.3f}".rstrip("0").rstrip(".") or "0"), True

    def commit_edit(self):
        it, buf = self.ui.edit, self.ui.buf
        # The edit is over.
        self.ui.edit = None
        try:
            # Apply the typed number.
            it["setv"](float(buf))
        except (TypeError, ValueError):
            # It was not a number: say so.
            self.flash(f"Not a number: '{buf}'")

    def edit_key(self, k):
        ui = self.ui
        # Esc: cancel the edit.
        if k == 27:
            ui.edit = None
        # Enter: apply it.
        elif k in (13, 10):
            self.commit_edit()
        # Backspace: delete the last character (or everything if it was the first key).
        elif k == 8:
            ui.buf, ui.fresh = ("" if ui.fresh else ui.buf[:-1]), False
        # A digit, point or sign: add it.
        elif 0 < k < 128 and chr(k) in "0123456789.-+":
            # The first key replaces the old value.
            if ui.fresh:
                ui.buf, ui.fresh = "", False
            ui.buf += chr(k)

    def key(self, k):
        # No key was pressed.
        if k in (255, 0):
            return
        # Typing in a number: send the key there.
        if self.ui.edit is not None:
            return self.edit_key(k)
        # The key as a letter.
        c = chr(k) if 0 < k < 128 else ""
        # Esc or Q: quit.
        if k == 27 or c == "q":
            self.running = False
        # Space: start a capture.
        elif k == 32:
            self.start_capture()
        # U: undo the last view.
        elif c == "u":
            self.undo()
        # A: auto-capture on or off.
        elif c == "a":
            self.auto = not self.auto
        # G: the LiDAR dots on or off.
        elif c == "g":
            self.show_dots = not self.show_dots
        # S: save the alignment.
        elif c == "s":
            self.save_extrinsics()
        # C: the next camera.
        elif c == "c":
            self.pending_cam = 1

    # ---- per-frame ----
    def status(self):
        """(text, colour BGR, ready)"""
        p = self.pose
        # No squares: red.
        if p is None or p["n_tags"] == 0:
            return "no squares detected", (0, 0, 255), False
        # Too few squares: orange.
        if p["n_tags"] < self.min_tags:
            return f"only {p['n_tags']} square(s) - need {self.min_tags}", (0, 165, 255), False
        # The pose is poor: orange.
        if not p["solved"] or p["rms"] > self.args.max_pnp_px:
            return f"pose error high ({p.get('rms', 0):.2f} px)", (0, 165, 255), False
        # Good: green.
        return "READY", (0, 200, 0), True

    def is_steady(self, span=0.8, deg=1.0, mm=12.0):
        """Loose check used only by AUTO so it doesn't fire while you are still moving the rig between poses."""
        now = time.time()
        # The recent poses (from the last `span` seconds).
        H = [h for h in self.hist if now - h[0] < span]
        # Not enough of them.
        if len(H) < 6:
            return False
        # Their average wall normal...
        n0 = np.mean([h[1] for h in H], axis=0)
        # ...made length 1.
        n0 /= np.linalg.norm(n0)
        # The biggest angle away from it, in degrees.
        a = max(angle_between(h[1], n0) for h in H) / DEG
        # How much the distance varied, in mm.
        dz = (max(h[2] for h in H) - min(h[2] for h in H)) * 1000
        # Steady when both are small.
        return a < deg and dz < mm

    def novel(self):
        if not self.pose or not self.pose["solved"]:
            return False
        n, d = self.pose["n"], self.pose["d"]
        # Compare with every view already kept.
        for v in self.views:
            # Too like one already kept: under 6 degrees and 0.15 m apart.
            if angle_between(n, v["n_c"]) < 6 * DEG and abs(d - v["d_c"]) < 0.15:
                return False
        # It is different from all of them.
        return True

    def process_frame(self, frame):
        # Find the squares and solve the pose.
        pose = detect_pose(self.det, frame, self.K, self.dist, self.layout)
        self.pose = pose
        now = time.time()
        # Keep a short history of poses (for the steady check)...
        if pose["solved"] and pose["n_tags"] >= 1:
            self.hist.append((now, pose["n"], pose["d"]))
        else:
            # ...or start it again when the pose is lost.
            self.hist.clear()
        # A capture is running.
        if self.cap_state is not None:
            # Keep this frame's pose when it is good.
            if pose["solved"] and pose["n_tags"] >= self.min_tags:
                self._add_sample(pose)
            # Time is up:
            if now >= self.cap_state["t_end"]:
                # take the LiDAR points from that period...
                pts = self.receiver.snapshot() if self.receiver is not None else np.empty((0, 4))
                # ...and finish the capture.
                self.finish_capture(frame, pts)
        # Auto-capture: at most once every 1.5 s.
        elif self.auto and self.receiver is not None and now - self.last_auto > 1.5:
            # Start when the pose is READY, the rig is steady and the view is new.
            if self.status()[2] and self.is_steady(span=0.8, deg=1.0, mm=12.0) and self.novel():
                self.last_auto = now
                self.start_capture()

    def render(self, frame):
        sc = self.scale
        # Enlarge the camera's picture to the window's size.
        img = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
        p = self.pose
        # Draw the LiDAR dots on the picture, using the current alignment.
        if self.show_dots and self.receiver is not None:
            # The latest LiDAR points.
            pts = self.receiver.snapshot()
            if len(pts):
                R, t = self.current_R_t()
                # Where each point lands in the picture, and its depth.
                u, v, d = project(pts[:, :3] @ R.T + t, self.K, self.dist, self.w, self.h)
                # Draw them (coloured by depth from 0.5 m to 6 m).
                draw_dots(img, u * sc, v * sc, d, 0.5, 6.0, 2)
        # Outline each square that was found, with its number.
        if p and p["n_tags"]:
            for ids, c in zip(p["ids"], p["corners"]):
                # Its corners at the window's scale.
                pts_i = (c * sc).astype(np.int32)
                cv2.polylines(img, [pts_i], True, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(img, str(ids), tuple(pts_i[0] + [4, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2, cv2.LINE_AA)
            if p["solved"]:
                # reprojected wall axes: visual check that the pose fits
                ax = np.float64([[0, 0, 0], [0.25, 0, 0], [0, 0.25, 0], [0, 0, 0.25]])
                q = (project_with(ax, p["rvec"], p["tvec"], self.K, self.dist) * sc).astype(int)
                # Draw the wall's x, y and z axes in red, green and blue.
                for j, col in ((1, (0, 0, 255)), (2, (0, 255, 0)), (3, (255, 0, 0))):
                    cv2.line(img, tuple(q[0]), tuple(q[j]), col, 2, cv2.LINE_AA)
        # The status line's text and colour.
        txt, col, ready = self.status()
        lines = [(txt, col)]
        # Add the number of squares, the distance and the pose error...
        if p and p["solved"]:
            n = p["n"]
            lines.append((f"{p['n_tags']} squares | {p['d']:.2f} m | pose err {p['rms']:.2f} px", (255, 255, 255)))
            # ...and the wall's tilt.
            lines.append((f"wall tilt: yaw {math.degrees(math.atan2(n[0], n[2])):+.1f}  "
                          f"pitch {math.degrees(math.atan2(n[1], n[2])):+.1f} deg", (255, 255, 255)))
        # Show the capture countdown.
        if self.cap_state is not None:
            left = max(0.0, self.cap_state["t_end"] - time.time())
            lines.append((f"CAPTURING {left:.1f}s  ({len(self.cap_state['samples'])} frames)", (0, 220, 255)))
        # Show the message while it lasts.
        if time.time() < self.msg_until:
            lines.append((self.msg, (0, 255, 255)))
        # Draw each line twice, black and thick first and then in colour, so that it reads on any background.
        for i, (t_, c_) in enumerate(lines):
            cv2.putText(img, t_, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t_, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c_, 1, cv2.LINE_AA)
        return img

    def panel_text(self):
        # The lines of the side panel, each with its colour.
        L = []
        # How widely the views span.
        cov = self.coverage()
        n = len(self.views)
        L.append((f"Views: {n}   (need {self.args.min_views}+, 10-15 ideal)", TXT))
        # Show each span against its target, with OK once it is reached.
        if cov:
            # OK when the span has reached its target.
            def bar(v, tgt):
                return "OK " if v >= tgt else "   "
            L.append((f"{bar(cov[0], COVER_YAW)}yaw span   {cov[0]:4.0f} / {COVER_YAW:.0f} deg", TXT))
            L.append((f"{bar(cov[1], COVER_PITCH)}pitch span {cov[1]:4.0f} / {COVER_PITCH:.0f} deg", TXT))
            L.append((f"{bar(cov[2], COVER_DIST)}dist span  {cov[2]:4.2f} / {COVER_DIST:.2f} m", TXT))
        else:
            L.append(("Tilt the rig left/right/up/down 10-20 deg", DIM))
            L.append(("and vary distance between captures.", DIM))
        L.append(("", TXT))
        # There is a result: show it.
        if self.est is not None:
            e = self.est
            Radj = e["R"] @ self.M.T
            # The result as three angles.
            yaw, pitch, roll = adj_angles_deg(Radj)
            # The camera's offset.
            c = -Radj.T @ e["t"]
            L.append(("RESULT  (vs axis mapping)", (120, 220, 120)))
            L.append((f"yaw {yaw:+.2f} pitch {pitch:+.2f} roll {roll:+.2f} deg", TXT))
            L.append((f"  +/- {e['sigma_rot_deg'][0]:.2f} {e['sigma_rot_deg'][1]:.2f} {e['sigma_rot_deg'][2]:.2f}", DIM))
            L.append((f"cam offset mm: x {c[0]*1000:+.0f} y {c[1]*1000:+.0f} z {c[2]*1000:+.0f}", TXT))
            L.append((f"  +/- {e['sigma_t_mm'][0]:.0f} {e['sigma_t_mm'][1]:.0f} {e['sigma_t_mm'][2]:.0f} mm", DIM))
            # Good when the fit matches the noise and the uncertainties are small (under 0.6 degrees and 25 mm).
            good = e["chi2_red"] < 3 and max(e["sigma_rot_deg"]) < 0.6 and max(e["sigma_t_mm"]) < 25
            L.append(("Quality: " + ("GOOD - save it" if good else "keep capturing / check outliers"),
                      (120, 220, 120) if good else (0, 200, 255)))
            # Roll or the up-down offset is still uncertain: advise tilting more.
            if e["sigma_rot_deg"][2] > 0.6 or e["sigma_t_mm"][1] > 25:
                L.append(("Roll / up-down offset still loose:", (0, 200, 255)))
                L.append(("tilt the rig UP and DOWN 15-25 deg too.", (0, 200, 255)))
            L.append(("", TXT))
            # A table of the leftover error of each view (the last 10).
            L.append(("view  rot(deg)  dist(mm)  sigma", DIM))
            for i, (a, dm, s) in enumerate(e["per_view"][-10:], start=max(1, n - 9)):
                # One row for each view, flagged when its score is over 4.
                L.append((f"{i:3d}   {a:6.2f}   {dm:+7.1f}   {s:5.1f}" + ("  <-- outlier?" if s > 4 else ""),
                          (0, 140, 255) if s > 4 else TXT))
        else:
            L.append((f"Result appears after {self.args.min_views} views.", DIM))
            L.append((f"Start guess: {self.prior_source}", DIM))
        return L

    def compose(self, img):
        # The height: enough for the picture and the panel's text.
        H = max(img.shape[0], self.text_y + 22 * 24)
        # A blank canvas: the picture plus the side panel.
        canvas = np.full((H, img.shape[1] + PANEL_W, 3), BG, np.uint8)
        # Put the picture on the left.
        canvas[:img.shape[0], :img.shape[1]] = img
        # The panel starts where the picture ends.
        self.ui.x0 = img.shape[1]
        # Draw the buttons.
        self.ui.draw(canvas, self.mouse)
        # The text goes under the buttons, 17 pixels a line.
        y = self.text_y + 14
        x = img.shape[1] + PAD
        for t_, col in self.panel_text():
            cv2.putText(canvas, t_, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            y += 17
        return canvas

    def run(self):
        win = "LiDAR-camera calibration"
        # Open the window.
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        # Send mouse clicks to on_mouse.
        cv2.setMouseCallback(win, self.on_mouse)
        # A black frame to show until the camera gives one.
        frame = np.zeros((self.h, self.w, 3), np.uint8)
        try:
            # The main loop: read a frame, process it, draw it and check the keys.
            while self.running:
                # The next frame from the camera.
                ok, fr = self.cap.read()
                if ok:
                    frame = fr
                    # Look for squares and update the pose.
                    self.process_frame(frame)
                # Draw the picture and the panel.
                cv2.imshow(win, self.compose(self.render(frame)))
                # Check for a key (waits 1 ms).
                k = cv2.waitKey(1) & 0xFF
                # A held button repeats every 0.07 s.
                if self.held and time.time() >= self.held[1]:
                    self.held[0]()
                    self.held = (self.held[0], time.time() + 0.07)
                # Handle the key.
                self.key(k)
                # The window was closed: stop.
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                # A request to step to another camera.
                if self.pending_cam:
                    # Take the request (+1 or -1).
                    d, self.pending_cam = self.pending_cam, 0
                    # Try the cameras in that direction, wrapping round from 9 to 0...
                    for kk in range(1, 10):
                        idx = (self.cam_idx + d * kk) % 10
                        cap = self._open(idx)
                        # ...and use the first one that opens...
                        if cap is not None:
                            # ...after letting go of the old one.
                            self.cap.release()
                            self.cap, self.cam_idx = cap, idx
                            # Say which one, and warn when it is not the camera the camera file is for.
                            self.flash(f"Camera {idx}" + ("" if idx == self.calib_idx else
                                       f" (intrinsics are for camera {self.calib_idx}!)"))
                            break
                # A camera number was typed.
                if self.pending_cam_abs is not None:
                    i, self.pending_cam_abs = self.pending_cam_abs, None
                    # Open it, unless it is the one already in use.
                    cap = self._open(i) if i != self.cam_idx else None
                    if cap is not None:
                        self.cap.release()
                        self.cap, self.cam_idx = cap, i
                        self.flash(f"Camera {i}")
        finally:
            # Stop the LiDAR receiver...
            if self.receiver is not None:
                self.receiver.stop()
            # ...let go of the camera...
            if self.cap is not None:
                self.cap.release()
            # ...and close the window.
            cv2.destroyAllWindows()


def build_parser():
    # The command-line options; the help text is the description at the top of this file.
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # Where the settings and calibration folders are.
    import gimble_paths as gpaths
    # Files: the wall layout, the camera file, the saved alignment, and where the session folders go.
    ap.add_argument("--layout", default=gpaths.setting("target_layout.json"))
    ap.add_argument("--intrinsics", default=gpaths.setting("camera_intrinsics.json"))
    ap.add_argument("--extrinsics", default=gpaths.setting("lidar_camera_extrinsics.json"))
    ap.add_argument("--data-dir", default=gpaths.CALIBRATION)
    # The camera number, and where the LiDAR sends its packets.
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--local-ip", default="0.0.0.0")
    ap.add_argument("--local-port", type=int, default=6201)
    # The window's size, the capture time, and the fewest squares and views.
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--capture-seconds", type=float, default=2.0)
    ap.add_argument("--min-tags", type=int, default=3)
    ap.add_argument("--min-views", type=int, default=6)
    # The limits for accepting a pose or a capture, and the noise assumed.
    ap.add_argument("--max-pnp-px", type=float, default=1.2, help="Reject poses with larger reprojection error")
    ap.add_argument("--max-motion-deg", type=float, default=2.0, help="Refuse a capture if the pose wandered more than this (a real bump)")
    ap.add_argument("--max-motion-mm", type=float, default=30.0)
    ap.add_argument("--sigma-deg", type=float, default=1.0, help="Assumed plane-normal noise")
    ap.add_argument("--sigma-mm", type=float, default=8.0, help="Assumed plane-distance noise")
    # Options to solve from a saved session, with no camera or LiDAR.
    ap.add_argument("--save", action="store_true", help="With --solve-only: also write the extrinsics file")
    ap.add_argument("--solve-only", metavar="SESSION_DIR",
                    help="Re-solve a saved session folder (no camera / LiDAR needed)")
    return ap


def solve_only(args):
    d = args.solve_only
    # The session file: the folder's, or the json file itself.
    p = d if d.endswith(".json") else os.path.join(d, "calibration_session.json")
    with open(p) as f:
        s = json.load(f)
    # Turn the saved lists back into arrays.
    views = [{k: (np.array(v) if isinstance(v, list) else v) for k, v in vw.items()} for vw in s["views"]]
    # The starting guess saved with the session.
    prior_R, prior_t = np.array(s["prior_R"]), np.array(s["prior_t"])
    # Solve again.
    est = solve_extrinsics(views, prior_R, prior_t, args.sigma_deg, args.sigma_mm)
    # The saved axis mapping.
    M = np.array(s["axis_map"])
    Radj = est["R"] @ M.T
    # Print the result.
    print(f"{len(views)} views")
    print("R_camera_from_lidar =\n", np.round(est["R"], 5))
    print("t_camera_from_lidar (mm) =", np.round(est["t"] * 1000, 1))
    print("yaw/pitch/roll vs axis map (deg) =", np.round(adj_angles_deg(Radj), 3))
    print("sigma rot (deg) =", np.round(est["sigma_rot_deg"], 3), " sigma t (mm) =", np.round(est["sigma_t_mm"], 1))
    print("chi2_reduced =", round(est["chi2_red"], 2))
    for i, (a, dm, sg) in enumerate(est["per_view"], 1):
        print(f"  view {i:2d}: rot {a:5.2f} deg  dist {dm:+6.1f} mm  sigma {sg:4.1f}")
    # Write the alignment file only when --save was given.
    if args.save:
        # Write the alignment file.
        write_extrinsics(args.extrinsics, M, est, len(views))
        if s.get("lens_id"):                                 # the lens the views were measured with (kept in the session file)
            with open(args.extrinsics) as f:
                d = json.load(f)
            d["calibration"]["lens_id"], d["calibration"]["lens_model"] = s["lens_id"], s.get("lens_model")
            with open(args.extrinsics, "w") as f:
                json.dump(d, f, indent=2)
        print("Saved", args.extrinsics)


def main():
    # Read the options.
    args = build_parser().parse_args()
    # Solve from a saved session (no camera needed).
    if args.solve_only:
        return solve_only(args)
    # Otherwise open the live window.
    Calibrator(args).run()


if __name__ == "__main__":
    import gimble_paths
    # Refuse to start unless Calibrate Camera launched it.
    gimble_paths.require_calibration_launcher("calibrate_lidar_camera.py")
    # Run it.
    main()
