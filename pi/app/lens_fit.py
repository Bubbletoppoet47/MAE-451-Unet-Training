"""
lens_fit.py - works out the camera lens from pictures of the four wall squares.

One picture gives the picture position of every corner of every square it sees; the real positions of those corners on the wall
are known (target_layout.json).  The lens (focal lengths, centre, and the bend of the curve) and, for each picture, where the camera
stood, are then found together so that the real corners, seen through the lens from where the camera stood, land on the corners
that were found in the picture (a "bundle adjustment", solved with scipy's robust least squares).

Two lens types are fitted and compared, because which one suits this camera is a matter of measuring, not of guessing:

    fisheye  (k1..k4)   the fisheye curve   -> keeps working to the corners of a very wide picture
    radtan   (k1 k2 p1 p2 k3)  the old curve -> good in the middle, turns round further out

Each is tested on pictures it was NOT fitted with (every fifth picture is held back, then the camera position of the held-back
picture is found from its own corners - nothing else is allowed to adapt).  The error of those held-back pictures, split into
three rings from the middle to the corners, is what decides - the middle ring alone flatters every model.

The corners that the detector reports are, on a printed square, usually a fraction of a pixel inside the true corner (blur and
the corner search pull them in).  That is not noise - it is the same for every corner - and left alone it bends the lens, so the
fit also estimates it (one number, "corner pull", in pixels along the diagonal of each square; a weak prior keeps it small).

Everything here is plain numpy/scipy; nothing needs a camera.  calibrate_lens.py is the program that takes the pictures.
"""
import math  # angles and square roots

import numpy as np  # numpy: arrays
from scipy.optimize import least_squares  # the robust least-squares solver

from gimble_lens import FisheyeLens, RadtanLens, MAX_THETA_DEG  # the two lens types and the largest angle allowed

MODELS = ("fisheye", "radtan")  # the two lens types that are tried
N_LENS = {"fisheye": 8, "radtan": 9}                  # fx fy cx cy + (k1..k4) or (k1 k2 p1 p2 k3)
RINGS = (0.0, 1 / 3, 2 / 3, 1.0)                      # ring edges as a fraction of the distance centre -> corner
NAMES = {"fisheye": "fisheye (k1-k4)", "radtan": "old model (k1 k2 p1 p2 k3)"}


# ---------------------------------------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------------------------------------

def rodrigues_batch(rv):
    """(V,3) rotation vectors -> (V,3,3) rotation matrices."""
    # Make sure it is a list of vectors, even when there is only one.
    rv = np.atleast_2d(rv)
    # Each vector's length is its turn angle.
    th = np.linalg.norm(rv, axis=1)
    # Turns too small to have a direction.
    small = th < 1e-9
    # The turn axis of each one (unit length), without dividing by zero.
    k = rv / np.where(small, 1.0, th)[:, None]
    # The cross-product matrix of each axis, filled in below.
    K = np.zeros((len(rv), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -k[:, 2], k[:, 1]
    K[:, 1, 0], K[:, 1, 2] = k[:, 2], -k[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -k[:, 1], k[:, 0]
    # The sine and cosine of each turn angle.
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    # Rodrigues' formula for the rotation matrices.
    R = np.eye(3)[None] + s * K + (1 - c) * (K @ K)
    # For turns that are almost zero, use the first-order form instead.
    if small.any():
        R[small] = np.eye(3)[None] + _skew_batch(rv[small])
    return R


def _skew_batch(v):
    # The cross-product matrix of each vector, filled in below.
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -v[:, 2], v[:, 1]
    K[:, 1, 0], K[:, 1, 2] = v[:, 2], -v[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -v[:, 1], v[:, 0]
    return K


def project_params(model, p, pc):
    """pc (N,3) camera-frame points, p lens parameter vector -> (N,2) pixels (no validity checks: the fit only has points in view)."""
    # The focal lengths and the centre of the lens.
    fx, fy, cx, cy = p[:4]
    # The points' coordinates (the depth is kept above a tiny value).
    x, y, z = pc[:, 0], pc[:, 1], np.maximum(pc[:, 2], 1e-9)
    # The fisheye lens.
    if model == "fisheye":
        # Its four bending coefficients.
        k1, k2, k3, k4 = p[4:8]
        # The sideways distance from the axis.
        r = np.hypot(x, y)
        # The angle off the axis.
        th = np.arctan2(r, z)
        t2 = th * th
        # The bent angle.
        td = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        # The scale from x, y to the pixel offset (one over z on the axis).
        s = np.where(r > 1e-12, td / np.maximum(r, 1e-12), 1.0 / z)
        # The pixel column and row.
        return np.column_stack([fx * x * s + cx, fy * y * s + cy])
    # The old lens: each point's x/z and y/z.
    a, b = x / z, y / z
    # Its five coefficients.
    k1, k2, p1, p2, k3 = p[4:9]
    # The squared distance from the centre.
    r2 = a * a + b * b
    # The radial stretch.
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    # The distorted x: stretched, plus the tangential shift.
    xd = a * rad + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)
    # The distorted y.
    yd = b * rad + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b
    # The pixel column and row.
    return np.column_stack([fx * xd + cx, fy * yd + cy])


BIAS_SIGMA_PX = 0.5          # prior on the corner pull: it is expected to be a fraction of a pixel


def apply_bias(P, b):
    """P (N,2) projected corners (4 consecutive points = one square): where a detector with corner pull b (px, negative = inward) reports them."""
    # No pull, or the points do not come in squares: nothing to change.
    if b == 0.0 or len(P) % 4:
        return P
    # One row of four corners for each square.
    M = P.reshape(-1, 4, 2)
    # Each corner's offset from its square's centre.
    U = M - M.mean(axis=1, keepdims=True)
    # That offset's length.
    nrm = np.linalg.norm(U, axis=2, keepdims=True)
    # The direction out from the centre (unit length).
    U = U / np.maximum(nrm, 1e-9)
    # Move each corner b pixels along that direction (inward when b is negative).
    return (M + b * U).reshape(-1, 2)


def lens_from_params(model, p, size, valid_theta_deg=None):
    # The camera matrix from the four numbers (no skew).
    K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
    # Build the matching kind of lens.
    if model == "fisheye":
        return FisheyeLens(K, p[4:8], size, valid_theta_deg)
    return RadtanLens(K, p[4:9], size)


def params_from_lens(lens):
    K = lens.K
    # fx, fy, cx, cy, then the lens's coefficients: the layout the fit uses.
    return np.concatenate([[K[0, 0], K[1, 1], K[0, 2], K[1, 2]], lens.D])


# ---------------------------------------------------------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------------------------------------------------------

class View:
    """One picture: the wall corners that were found (obj, metres on the wall, z=0) and where they are in the picture (img, pixels)."""
    def __init__(self, obj, img, ids=None, name=""):
        # The corners on the wall, in metres (x, y, z with z = 0).
        self.obj = np.asarray(obj, float).reshape(-1, 3)
        # Where they were found in the picture, in pixels.
        self.img = np.asarray(img, float).reshape(-1, 2)
        # The number of the square each set of four corners belongs to.
        self.ids = list(ids) if ids is not None else []
        # A name to show in messages.
        self.name = name


def views_from_detections(dets, layout):
    """dets: list of {"ids": [...], "corners": [(4,2), ...]} -> list of View (markers not in the layout are skipped)."""
    out = []
    # Each picture's detections.
    for i, d in enumerate(dets):
        # The corners on the wall, the corners in the picture, and the square numbers.
        obj, img, ids = [], [], []
        # Each square that was found.
        for k, c in zip(d["ids"], d["corners"]):
            # Only squares that the layout knows.
            if int(k) in layout:
                # Its true corners on the wall...
                obj.append(np.asarray(layout[int(k)], float))
                # ...and the corners found in the picture.
                img.append(np.asarray(c, float).reshape(4, 2))
                ids.append(int(k))
        # At least one known square: make a view.
        if obj:
            # All the corners stacked up in one view.
            out.append(View(np.vstack(obj), np.vstack(img), ids, d.get("name", f"view {i + 1}")))
    return out


def _pack(views):
    # The wall corners of all the views in one list...
    obj = np.vstack([v.obj for v in views])
    # ...and their picture corners.
    img = np.vstack([v.img for v in views])
    # The view number of each corner.
    vi = np.concatenate([np.full(len(v.obj), i) for i, v in enumerate(views)])
    return obj, img, vi


# ---------------------------------------------------------------------------------------------------------------------------
# Start values
# ---------------------------------------------------------------------------------------------------------------------------

def initial_params(model, size):
    """A rough lens to start from: centre in the middle, equidistant (theta_d = theta) with the picture's width spanning ~140 degrees."""
    w, h = size
    # A focal length that makes the picture's half-width span 70 degrees.
    f = (w / 2.0) / math.radians(70.0)
    # All the bending coefficients start at 0.
    p = np.zeros(N_LENS[model])
    # The focal lengths and the picture's centre.
    p[:4] = [f, f, (w - 1) / 2.0, (h - 1) / 2.0]
    return p


def initial_pose(model, p, view, size=(640, 480)):
    """rvec, tvec of the wall in the camera frame from one view and the current lens (None if it can't be told)."""
    # OpenCV solves for the camera position.
    import cv2
    # The direction of each found corner under the current lens.
    rays, ok = _rays(model, p, view.img, size)
    # Keep only rays that point forward.
    ok = ok & (rays[:, 2] > 0.05)
    # Fewer than 4 corners: it cannot be told.
    if ok.sum() < 4:
        return None
    # The rays as points on a flat picture one unit away (x/z, y/z).
    nrm = rays[ok][:, :2] / rays[ok][:, 2:3]
    # The best answer so far: its error, rotation and shift.
    best = None
    # Try two OpenCV methods and keep the better answer.
    for flag in (cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_ITERATIVE):
        try:
            # Find the wall's rotation and shift that fit those points.
            okk, rv, tv = cv2.solvePnP(view.obj[ok], nrm, np.eye(3), None, flags=flag)
        except cv2.error:
            # This method failed: try the other.
            continue
        # No answer, or the wall would be behind the camera.
        if not okk or tv[2, 0] <= 0:
            continue
        # Put the wall corners back through that answer...
        proj, _ = cv2.projectPoints(view.obj[ok], rv, tv, np.eye(3), None)
        # ...and measure the error.
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - nrm) ** 2, axis=1))))
        # Keep the better of the two.
        if best is None or err < best[0]:
            best = (err, rv.ravel(), tv.ravel())
    # Neither method worked.
    if best is None:
        return None
    # The rotation vector and the shift.
    return best[1], best[2]


def _rays(model, p, img, size=(640, 480)):
    """Pixel -> unit ray under the lens p; the usable angle is not limited here (the fit only has points that were seen)."""
    # The lens with these numbers.
    lens = lens_from_params(model, p, size)
    if model == "fisheye":
        # Allow any angle up to the curve's turning point.
        lens.theta_max = lens.theta_mono
        return lens.unproject(img)
    # The old lens: no 63-degree cut.
    lens.cut = False
    # The rays, with a looser check that they project back.
    return lens.unproject(img, tol_px=0.5)


# ---------------------------------------------------------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------------------------------------------------------

def _sparsity(nv, n_lens, vi):
    # A sparse matrix: it says which unknowns each error depends on.
    from scipy.sparse import lil_matrix
    # The number of corners.
    n = len(vi)
    # Two errors per corner (column and row) and one column per unknown.
    A = lil_matrix((2 * n, n_lens + 6 * nv), dtype=int)
    # Every error depends on the lens numbers (and the corner pull).
    A[:, :n_lens] = 1
    # Each corner also depends on its own view's six pose numbers.
    for i, v in enumerate(vi):
        A[2 * i:2 * i + 2, n_lens + 6 * v:n_lens + 6 * v + 6] = 1
    return A


def _bundle(views, size, model, p0, loss_scale, max_nfev, bias0=0.0, fit_bias=True):
    """One bundle adjustment from p0.  Views whose camera position can't be started from the lens p0 are left out (and returned)."""
    # How many lens numbers there are.
    nL = N_LENS[model]
    # How many shared numbers: the lens, plus the corner pull when it is fitted.
    nG = nL + (1 if fit_bias else 0)
    # A start pose for each usable view, which views they are, and which were left out.
    poses, keep, skipped = [], [], []
    # Each view.
    for i, v in enumerate(views):
        # Where the camera was, from the start lens.
        pose = initial_pose(model, p0, v, size)
        # It cannot be told: leave this view out.
        if pose is None:
            skipped.append(i)
            continue
        # Keep the pose (3 rotation numbers, 3 shift numbers).
        poses.append(np.concatenate(pose))
        keep.append(i)
    # Too few views to fit anything.
    if len(keep) < 3:
        raise ValueError(f"only {len(keep)} usable views")
    # The views that are used.
    used = [views[i] for i in keep]
    # All their corners in one list, with the view number of each.
    obj, img, vi = _pack(used)
    poses = np.array(poses)

    # The error of every corner for a guess x: the lens numbers, the corner pull and all the poses.
    def resid(x):
        # The lens numbers.
        pl = x[:nL]
        # The corner pull.
        b = x[nL] if fit_bias else bias0
        # Each view's pose.
        pose = x[nG:].reshape(-1, 6)
        # Each view's rotation matrix.
        R = rodrigues_batch(pose[:, :3])
        # Every wall corner in its own camera's frame.
        pc = np.einsum("nij,nj->ni", R[vi], obj) + pose[vi, 3:]
        # Where the guess puts each corner, minus where it was found: the error in pixels.
        r = (apply_bias(project_params(model, pl, pc), b) - img).ravel()
        # With the corner pull fitted, add a weak pull towards 0 as one more error.
        return np.append(r, b / BIAS_SIGMA_PX) if fit_bias else r

    # Which unknowns each error depends on.
    A = _sparsity(len(used), nG, vi).tolil()
    # The extra error row depends on the corner pull only.
    if fit_bias:
        A = _with_prior_row(A, nG)
    # The form the solver wants.
    sp = A.tocsc()
    # All the unknowns in one list: lens, corner pull, poses.
    xs = np.concatenate([p0, [bias0] if fit_bias else [], poses.ravel()])
    for stage in (0, 1):                              # the poses first (lens fixed), so the lens does not start by chasing wrong poses
        # Which unknowns to adjust: only the poses in stage 0, everything in stage 1.
        idx = np.arange(nG if stage == 0 else 0, len(xs))

        # The error as a function of just the adjusted unknowns.
        def f(z, idx=idx):
            # Start from all the unknowns...
            xx = xs.copy()
            # ...with the adjusted ones replaced.
            xx[idx] = z
            return resid(xx)

        # The robust solver (a soft L1 loss, so a few bad corners do not dominate); the first stage is short.
        r = least_squares(f, xs[idx], jac_sparsity=sp[:, idx], loss="soft_l1", f_scale=loss_scale, x_scale="jac",
                          max_nfev=60 if stage == 0 else max_nfev, method="trf")
        # Keep what it found.
        xs[idx] = r.x
    # All the unknowns, the views used, each corner's view number, the views skipped and the corner pull.
    return xs, used, vi, skipped, (xs[nL] if fit_bias else bias0)


def _with_prior_row(A, nG):
    """The sparsity pattern with one more row (the prior on the corner pull) that depends on column nG-1 only."""
    from scipy.sparse import lil_matrix
    # A copy with one more row...
    B = lil_matrix((A.shape[0] + 1, A.shape[1]), dtype=int)
    # ...the old rows kept...
    B[:A.shape[0], :] = A
    # ...and the new row depending on the corner pull's column.
    B[A.shape[0], nG - 1] = 1
    return B


def fit(views, size, model="fisheye", start=None, loss_scale=1.0, max_nfev=200, fit_bias=True, bias=0.0):
    """Bundle adjustment.  Returns dict(model, p, bias, poses (V,6), residuals (N,2), views, vi, lens, skipped)."""
    # How many lens numbers there are.
    nL = N_LENS[model]
    # How many shared numbers: the lens, plus the corner pull when it is fitted.
    nG = nL + (1 if fit_bias else 0)
    # The start lens: the one given, else a rough one.
    p0 = np.array(start if start is not None else initial_params(model, size), float)
    # The first fit.
    xs, used, vi, skipped, b = _bundle(views, size, model, p0, loss_scale, max_nfev, bias, fit_bias)
    if skipped:                                       # pictures that the rough start lens could not place: try again with the fitted lens
        # Fit again, starting from the fitted lens.
        xs2, used2, vi2, skipped2, b2 = _bundle(views, size, model, xs[:nL].copy(), loss_scale, max_nfev, b, fit_bias)
        # Use the second fit only if it placed more pictures.
        if len(used2) > len(used):
            xs, used, vi, skipped, b = xs2, used2, vi2, skipped2, b2
    # The corners of the views that were used.
    obj, img, _ = _pack(used)
    # The fitted poses.
    pose = xs[nG:].reshape(-1, 6)
    R = rodrigues_batch(pose[:, :3])
    # The wall corners in each camera's frame.
    pc = np.einsum("nij,nj->ni", R[vi], obj) + pose[vi, 3:]
    # The error that is left at every corner, in pixels.
    res = apply_bias(project_params(model, xs[:nL], pc), b) - img
    # The result: lens numbers, corner pull, poses, errors, views, and a ready-made lens object.
    return dict(model=model, p=xs[:nL].copy(), bias=float(b), poses=pose, residuals=res, views=used, vi=vi,
                lens=lens_from_params(model, xs[:nL], size), skipped=len(skipped))


def pose_only(model, p, view, pose0=None, size=(640, 480), bias=0.0):
    """Residuals of one view under a fixed lens, the camera position of that view found from its own corners."""
    # No start pose was given: work one out.
    if pose0 is None:
        pose0 = initial_pose(model, p, view, size)
        if pose0 is None:
            return None
        # The rotation and shift as one list.
        pose0 = np.concatenate(pose0)

    # The error of the view's corners for a guess x, which is a pose.
    def f(x):
        # The rotation matrix.
        R = rodrigues_batch(x[:3])[0]
        # The wall corners in the camera frame.
        pc = view.obj @ R.T + x[3:]
        # Where the fixed lens puts them, minus where they were found.
        return (apply_bias(project_params(model, p, pc), bias) - view.img).ravel()

    # Adjust the pose only, with the same robust loss.
    r = least_squares(f, pose0, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=100)
    # The errors and the pose.
    return r.fun.reshape(-1, 2), r.x


def ring_of(img, p, size):
    """0, 1, 2: which third (from the middle to the corners) of the way to the corner each point lies in."""
    w, h = size
    # The lens centre.
    cx, cy = p[2], p[3]
    # The distance from the centre to the farthest picture corner.
    rmax = max(math.hypot(cx, cy), math.hypot(w - cx, cy), math.hypot(cx, h - cy), math.hypot(w - cx, h - cy))
    # Each point's distance from the centre, as a share of that.
    r = np.hypot(img[:, 0] - cx, img[:, 1] - cy) / rmax
    # Which ring (0, 1 or 2) each point is in, and its distance in pixels.
    return np.clip(np.digitize(r, RINGS[1:-1]), 0, 2), r * rmax


def ring_report(res, img, p, size):
    # Which ring each point is in.
    ring, r_px = ring_of(img, p, size)
    # Each point's error in pixels.
    e = np.hypot(res[:, 0], res[:, 1])
    rows = []
    # Each ring, from the middle out.
    for k in range(3):
        # The points in this ring.
        m = ring == k
        # Its number, its point count, and the root-mean-square and largest error (None when it is empty).
        rows.append({"ring": k + 1, "points": int(m.sum()), "rms_px": float(np.sqrt(np.mean(e[m] ** 2))) if m.any() else None,
                     "max_px": float(e[m].max()) if m.any() else None})
    return rows


def rms(res):
    # The root-mean-square length of the errors (NaN when there are none).
    return float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))) if len(res) else float("nan")


def drop_bad_views(fr, size, factor=3.0, floor=1.2):
    """Views whose own error is far above the typical one (a blurred picture, a wrongly read corner) are removed."""
    # The fit's errors, each corner's view number, and the views.
    res, vi, views = fr["residuals"], fr["vi"], fr["views"]
    # Each view's own error.
    per = np.array([rms(res[vi == i]) for i in range(len(views))])
    # The most that is allowed: `factor` times the typical (median) error, but never less than `floor`.
    lim = max(floor, factor * float(np.median(per)))
    # The views within that limit.
    good = [i for i in range(len(views)) if per[i] <= lim]
    # The good views, the names of those removed, and every view's error.
    return [views[i] for i in good], [views[i].name for i in range(len(views)) if per[i] > lim], per


def holdout(model, views, size, k=5, start=None, bias=0.0, fit_bias=True):
    """Fit on k-1 parts, test on the part held back; returns (residuals (N,2), img (N,2), p_of_each_point) over all held-back views."""
    # The errors, corner positions and lens numbers of the held-back views.
    res_all, img_all, p_all = [], [], []
    # The view numbers.
    idx = np.arange(len(views))
    # Each of the k parts takes a turn at being held back.
    for fold in range(k):
        # The held-back views: every k-th one.
        test = [views[i] for i in idx if i % k == fold]
        # All the others.
        train = [views[i] for i in idx if i % k != fold]
        # Nothing to test, or too little to fit on: skip this part.
        if len(test) == 0 or len(train) < 4:
            continue
        try:
            # Fit on the others.
            fr = fit(train, size, model, start=start, bias=bias, fit_bias=fit_bias)
        except (ValueError, np.linalg.LinAlgError):
            # The fit failed: skip this part.
            continue
        # Test each held-back view...
        for v in test:
            # ...with the fitted lens, finding only its own camera position.
            out = pose_only(model, fr["p"], v, size=size, bias=fr["bias"])
            if out is None:
                continue
            # Keep its errors...
            res_all.append(out[0])
            # ...its corner positions...
            img_all.append(v.img)
            # ...and the lens's focal lengths and centre, once for each corner.
            p_all.append(np.tile(fr["p"][:4], (len(v.img), 1)))
    # Nothing could be tested.
    if not res_all:
        return None
    # Everything together.
    return np.vstack(res_all), np.vstack(img_all), np.vstack(p_all)


def calibrate(views, size, models=MODELS, folds=5, log=lambda s: None):
    """The whole job: fit every model on every view, test each on held-back views, pick the better one.

    Returns dict(best=<model>, lens=<lens>, models={model: {...}}, text=[lines to show]).
    """
    # The result for each lens type.
    out = {}
    # Each lens type in turn.
    for m in models:
        log(f"Fitting {NAMES[m]} ...")
        try:
            # Fit it to all the views.
            fr = fit(views, size, m)
            # Find the views whose own error is far too high.
            kept, dropped, per = drop_bad_views(fr, size)
            # Some are bad and enough are left: fit again without them.
            if dropped and len(kept) >= 4:
                # Start from the first fit.
                fr = fit(kept, size, m, start=fr["p"], bias=fr["bias"])
            else:
                # Nothing was removed.
                dropped = []
        except (ValueError, np.linalg.LinAlgError) as e:
            # This lens type could not be fitted: keep the reason.
            out[m] = dict(error=str(e))
            continue
        # All the corner positions of the views that were used.
        img = np.vstack([v.img for v in fr["views"]])
        # What to report for this lens: its numbers, the corner pull, the lens, the views used and dropped, and the errors.
        info = dict(p=fr["p"], bias_px=fr["bias"], lens=fr["lens"], views_used=len(fr["views"]), dropped=dropped, rms_px=rms(fr["residuals"]),
                    rings=ring_report(fr["residuals"], img, fr["p"], size))
        # Test on held-back views (only when there are enough views).
        ho = holdout(m, fr["views"], size, folds, start=fr["p"], bias=fr["bias"]) if len(fr["views"]) >= 2 * folds else None
        if ho is not None:
            r, im, pp = ho
            # The held-back error...
            info["holdout_rms_px"] = rms(r)
            # ...and the same by ring.
            info["holdout_rings"] = ring_report(r, im, fr["p"], size)
        out[m] = info
    # The lens types that could be fitted.
    ok = [m for m in models if "p" in out[m]]
    # None could be: say why.
    if not ok:
        raise ValueError("no lens could be fitted: " + "; ".join(f"{m}: {out[m].get('error')}" for m in models))

    # How bad a lens type is: the error of its worst ring.
    def score(m):
        i = out[m]
        # The ring errors from the held-back views when there are some, else from the fit.
        rings = i.get("holdout_rings") or i["rings"]
        # The largest ring error (a huge number when there is none).
        worst = max((r["rms_px"] for r in rings if r["rms_px"] is not None), default=1e9)
        return worst

    # The lens type with the lowest score.
    best = min(ok, key=score) if len(ok) > 1 else ok[0]
    # A near tie (within 5 %) goes to the fisheye.
    if "fisheye" in ok and best != "fisheye" and score("fisheye") <= 1.05 * score(best):
        best = "fisheye"                                         # a tie goes to the fisheye curve: it stays sane outside the pictures
    # The chosen lens...
    lens = out[best]["lens"]
    # ...and its numbers.
    p = out[best]["p"]
    # where the lens may be used: as far as the corners that were seen, plus a little, and never past where the curve turns
    allv = [v for v in views]
    # The largest angle off the axis that any corner was seen at.
    th_seen = _max_theta_seen(best, p, allv, size)
    if best == "fisheye":
        # A fisheye lens limited to that angle plus 3 degrees.
        lens = lens_from_params("fisheye", p, size, min(MAX_THETA_DEG, math.degrees(th_seen) + 3.0))
    # Add the choice...
    out["best"] = best
    # ...the lens...
    out["lens"] = lens
    # ...the largest angle seen...
    out["max_theta_seen_deg"] = math.degrees(th_seen)
    # ...and the lines of the report.
    out["text"] = report_text(out, models)
    return out


def _max_theta_seen(model, p, views, size=(640, 480)):
    # The largest angle so far.
    th = 0.0
    # Each view.
    for v in views:
        # The direction of each of its corners.
        rays, ok = _rays(model, p, v.img, size)
        if ok.any():
            # A ray's angle off the axis is the arccos of its forward part.
            th = max(th, float(np.arccos(np.clip(rays[ok, 2], -1, 1)).max()))
    return th


def report_text(res, models=MODELS):
    # The lines of the report.
    L = []
    # Each lens type.
    for m in models:
        # Its result, if there is one.
        i = res.get(m)
        # It was not tried: skip it.
        if not i:
            continue
        # It could not be fitted: say why.
        if "p" not in i:
            L.append(f"{NAMES[m]}: could not be fitted ({i.get('error')})")
            continue
        # A line with the views used, the error, the corner pull and, when there is one, the held-back error.
        L.append(f"{NAMES[m]}: {i['views_used']} pictures, error {i['rms_px']:.2f} px, corner pull {i.get('bias_px', 0.0):+.2f} px"
                 + (f", on held-back pictures {i['holdout_rms_px']:.2f} px" if "holdout_rms_px" in i else ""))
        # The ring errors: from the held-back views when there are some, else from the fit.
        rows = i.get("holdout_rings") or i["rings"]
        # Say which kind they are.
        tag = "held-back" if "holdout_rings" in i else "fitted"
        # A line with each ring's error and point count.
        L.append("   error by ring (middle -> corners, " + tag + "): " +
                 "  ".join(f"{r['rms_px']:.2f}px ({r['points']} pts)" if r["rms_px"] is not None else "-" for r in rows))
    # Say which lens is used.
    if "best" in res:
        L.append(f"-> using: {NAMES[res['best']]}")
    return L
