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
import math

import numpy as np
from scipy.optimize import least_squares

from gimble_lens import FisheyeLens, RadtanLens, MAX_THETA_DEG

MODELS = ("fisheye", "radtan")
N_LENS = {"fisheye": 8, "radtan": 9}                  # fx fy cx cy + (k1..k4) or (k1 k2 p1 p2 k3)
RINGS = (0.0, 1 / 3, 2 / 3, 1.0)                      # ring edges as a fraction of the distance centre -> corner
NAMES = {"fisheye": "fisheye (k1-k4)", "radtan": "old model (k1 k2 p1 p2 k3)"}


# ---------------------------------------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------------------------------------

def rodrigues_batch(rv):
    """(V,3) rotation vectors -> (V,3,3) rotation matrices."""
    rv = np.atleast_2d(rv)
    th = np.linalg.norm(rv, axis=1)
    small = th < 1e-9
    k = rv / np.where(small, 1.0, th)[:, None]
    K = np.zeros((len(rv), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -k[:, 2], k[:, 1]
    K[:, 1, 0], K[:, 1, 2] = k[:, 2], -k[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    R = np.eye(3)[None] + s * K + (1 - c) * (K @ K)
    if small.any():
        R[small] = np.eye(3)[None] + _skew_batch(rv[small])
    return R


def _skew_batch(v):
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -v[:, 2], v[:, 1]
    K[:, 1, 0], K[:, 1, 2] = v[:, 2], -v[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -v[:, 1], v[:, 0]
    return K


def project_params(model, p, pc):
    """pc (N,3) camera-frame points, p lens parameter vector -> (N,2) pixels (no validity checks: the fit only has points in view)."""
    fx, fy, cx, cy = p[:4]
    x, y, z = pc[:, 0], pc[:, 1], np.maximum(pc[:, 2], 1e-9)
    if model == "fisheye":
        k1, k2, k3, k4 = p[4:8]
        r = np.hypot(x, y)
        th = np.arctan2(r, z)
        t2 = th * th
        td = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        s = np.where(r > 1e-12, td / np.maximum(r, 1e-12), 1.0 / z)
        return np.column_stack([fx * x * s + cx, fy * y * s + cy])
    a, b = x / z, y / z
    k1, k2, p1, p2, k3 = p[4:9]
    r2 = a * a + b * b
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = a * rad + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)
    yd = b * rad + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b
    return np.column_stack([fx * xd + cx, fy * yd + cy])


BIAS_SIGMA_PX = 0.5          # prior on the corner pull: it is expected to be a fraction of a pixel


def apply_bias(P, b):
    """P (N,2) projected corners (4 consecutive points = one square): where a detector with corner pull b (px, negative = inward) reports them."""
    if b == 0.0 or len(P) % 4:
        return P
    M = P.reshape(-1, 4, 2)
    U = M - M.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(U, axis=2, keepdims=True)
    U = U / np.maximum(nrm, 1e-9)
    return (M + b * U).reshape(-1, 2)


def lens_from_params(model, p, size, valid_theta_deg=None):
    K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
    if model == "fisheye":
        return FisheyeLens(K, p[4:8], size, valid_theta_deg)
    return RadtanLens(K, p[4:9], size)


def params_from_lens(lens):
    K = lens.K
    return np.concatenate([[K[0, 0], K[1, 1], K[0, 2], K[1, 2]], lens.D])


# ---------------------------------------------------------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------------------------------------------------------

class View:
    """One picture: the wall corners that were found (obj, metres on the wall, z=0) and where they are in the picture (img, pixels)."""
    def __init__(self, obj, img, ids=None, name=""):
        self.obj = np.asarray(obj, float).reshape(-1, 3)
        self.img = np.asarray(img, float).reshape(-1, 2)
        self.ids = list(ids) if ids is not None else []
        self.name = name


def views_from_detections(dets, layout):
    """dets: list of {"ids": [...], "corners": [(4,2), ...]} -> list of View (markers not in the layout are skipped)."""
    out = []
    for i, d in enumerate(dets):
        obj, img, ids = [], [], []
        for k, c in zip(d["ids"], d["corners"]):
            if int(k) in layout:
                obj.append(np.asarray(layout[int(k)], float))
                img.append(np.asarray(c, float).reshape(4, 2))
                ids.append(int(k))
        if obj:
            out.append(View(np.vstack(obj), np.vstack(img), ids, d.get("name", f"view {i + 1}")))
    return out


def _pack(views):
    obj = np.vstack([v.obj for v in views])
    img = np.vstack([v.img for v in views])
    vi = np.concatenate([np.full(len(v.obj), i) for i, v in enumerate(views)])
    return obj, img, vi


# ---------------------------------------------------------------------------------------------------------------------------
# Start values
# ---------------------------------------------------------------------------------------------------------------------------

def initial_params(model, size):
    """A rough lens to start from: centre in the middle, equidistant (theta_d = theta) with the picture's width spanning ~140 degrees."""
    w, h = size
    f = (w / 2.0) / math.radians(70.0)
    p = np.zeros(N_LENS[model])
    p[:4] = [f, f, (w - 1) / 2.0, (h - 1) / 2.0]
    return p


def initial_pose(model, p, view, size=(640, 480)):
    """rvec, tvec of the wall in the camera frame from one view and the current lens (None if it can't be told)."""
    import cv2
    rays, ok = _rays(model, p, view.img, size)
    ok = ok & (rays[:, 2] > 0.05)
    if ok.sum() < 4:
        return None
    nrm = rays[ok][:, :2] / rays[ok][:, 2:3]
    best = None
    for flag in (cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_ITERATIVE):
        try:
            okk, rv, tv = cv2.solvePnP(view.obj[ok], nrm, np.eye(3), None, flags=flag)
        except cv2.error:
            continue
        if not okk or tv[2, 0] <= 0:
            continue
        proj, _ = cv2.projectPoints(view.obj[ok], rv, tv, np.eye(3), None)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - nrm) ** 2, axis=1))))
        if best is None or err < best[0]:
            best = (err, rv.ravel(), tv.ravel())
    if best is None:
        return None
    return best[1], best[2]


def _rays(model, p, img, size=(640, 480)):
    """Pixel -> unit ray under the lens p; the usable angle is not limited here (the fit only has points that were seen)."""
    lens = lens_from_params(model, p, size)
    if model == "fisheye":
        lens.theta_max = lens.theta_mono
        return lens.unproject(img)
    lens.cut = False
    return lens.unproject(img, tol_px=0.5)


# ---------------------------------------------------------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------------------------------------------------------

def _sparsity(nv, n_lens, vi):
    from scipy.sparse import lil_matrix
    n = len(vi)
    A = lil_matrix((2 * n, n_lens + 6 * nv), dtype=int)
    A[:, :n_lens] = 1
    for i, v in enumerate(vi):
        A[2 * i:2 * i + 2, n_lens + 6 * v:n_lens + 6 * v + 6] = 1
    return A


def _bundle(views, size, model, p0, loss_scale, max_nfev, bias0=0.0, fit_bias=True):
    """One bundle adjustment from p0.  Views whose camera position can't be started from the lens p0 are left out (and returned)."""
    nL = N_LENS[model]
    nG = nL + (1 if fit_bias else 0)
    poses, keep, skipped = [], [], []
    for i, v in enumerate(views):
        pose = initial_pose(model, p0, v, size)
        if pose is None:
            skipped.append(i)
            continue
        poses.append(np.concatenate(pose))
        keep.append(i)
    if len(keep) < 3:
        raise ValueError(f"only {len(keep)} usable views")
    used = [views[i] for i in keep]
    obj, img, vi = _pack(used)
    poses = np.array(poses)

    def resid(x):
        pl = x[:nL]
        b = x[nL] if fit_bias else bias0
        pose = x[nG:].reshape(-1, 6)
        R = rodrigues_batch(pose[:, :3])
        pc = np.einsum("nij,nj->ni", R[vi], obj) + pose[vi, 3:]
        r = (apply_bias(project_params(model, pl, pc), b) - img).ravel()
        return np.append(r, b / BIAS_SIGMA_PX) if fit_bias else r

    A = _sparsity(len(used), nG, vi).tolil()
    if fit_bias:
        A = _with_prior_row(A, nG)
    sp = A.tocsc()
    xs = np.concatenate([p0, [bias0] if fit_bias else [], poses.ravel()])
    for stage in (0, 1):                              # the poses first (lens fixed), so the lens does not start by chasing wrong poses
        idx = np.arange(nG if stage == 0 else 0, len(xs))

        def f(z, idx=idx):
            xx = xs.copy()
            xx[idx] = z
            return resid(xx)

        r = least_squares(f, xs[idx], jac_sparsity=sp[:, idx], loss="soft_l1", f_scale=loss_scale, x_scale="jac",
                          max_nfev=60 if stage == 0 else max_nfev, method="trf")
        xs[idx] = r.x
    return xs, used, vi, skipped, (xs[nL] if fit_bias else bias0)


def _with_prior_row(A, nG):
    """The sparsity pattern with one more row (the prior on the corner pull) that depends on column nG-1 only."""
    from scipy.sparse import lil_matrix
    B = lil_matrix((A.shape[0] + 1, A.shape[1]), dtype=int)
    B[:A.shape[0], :] = A
    B[A.shape[0], nG - 1] = 1
    return B


def fit(views, size, model="fisheye", start=None, loss_scale=1.0, max_nfev=200, fit_bias=True, bias=0.0):
    """Bundle adjustment.  Returns dict(model, p, bias, poses (V,6), residuals (N,2), views, vi, lens, skipped)."""
    nL = N_LENS[model]
    nG = nL + (1 if fit_bias else 0)
    p0 = np.array(start if start is not None else initial_params(model, size), float)
    xs, used, vi, skipped, b = _bundle(views, size, model, p0, loss_scale, max_nfev, bias, fit_bias)
    if skipped:                                       # pictures that the rough start lens could not place: try again with the fitted lens
        xs2, used2, vi2, skipped2, b2 = _bundle(views, size, model, xs[:nL].copy(), loss_scale, max_nfev, b, fit_bias)
        if len(used2) > len(used):
            xs, used, vi, skipped, b = xs2, used2, vi2, skipped2, b2
    obj, img, _ = _pack(used)
    pose = xs[nG:].reshape(-1, 6)
    R = rodrigues_batch(pose[:, :3])
    pc = np.einsum("nij,nj->ni", R[vi], obj) + pose[vi, 3:]
    res = apply_bias(project_params(model, xs[:nL], pc), b) - img
    return dict(model=model, p=xs[:nL].copy(), bias=float(b), poses=pose, residuals=res, views=used, vi=vi,
                lens=lens_from_params(model, xs[:nL], size), skipped=len(skipped))


def pose_only(model, p, view, pose0=None, size=(640, 480), bias=0.0):
    """Residuals of one view under a fixed lens, the camera position of that view found from its own corners."""
    if pose0 is None:
        pose0 = initial_pose(model, p, view, size)
        if pose0 is None:
            return None
        pose0 = np.concatenate(pose0)

    def f(x):
        R = rodrigues_batch(x[:3])[0]
        pc = view.obj @ R.T + x[3:]
        return (apply_bias(project_params(model, p, pc), bias) - view.img).ravel()

    r = least_squares(f, pose0, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=100)
    return r.fun.reshape(-1, 2), r.x


def ring_of(img, p, size):
    """0, 1, 2: which third (from the middle to the corners) of the way to the corner each point lies in."""
    w, h = size
    cx, cy = p[2], p[3]
    rmax = max(math.hypot(cx, cy), math.hypot(w - cx, cy), math.hypot(cx, h - cy), math.hypot(w - cx, h - cy))
    r = np.hypot(img[:, 0] - cx, img[:, 1] - cy) / rmax
    return np.clip(np.digitize(r, RINGS[1:-1]), 0, 2), r * rmax


def ring_report(res, img, p, size):
    ring, r_px = ring_of(img, p, size)
    e = np.hypot(res[:, 0], res[:, 1])
    rows = []
    for k in range(3):
        m = ring == k
        rows.append({"ring": k + 1, "points": int(m.sum()), "rms_px": float(np.sqrt(np.mean(e[m] ** 2))) if m.any() else None,
                     "max_px": float(e[m].max()) if m.any() else None})
    return rows


def rms(res):
    return float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))) if len(res) else float("nan")


def drop_bad_views(fr, size, factor=3.0, floor=1.2):
    """Views whose own error is far above the typical one (a blurred picture, a wrongly read corner) are removed."""
    res, vi, views = fr["residuals"], fr["vi"], fr["views"]
    per = np.array([rms(res[vi == i]) for i in range(len(views))])
    lim = max(floor, factor * float(np.median(per)))
    good = [i for i in range(len(views)) if per[i] <= lim]
    return [views[i] for i in good], [views[i].name for i in range(len(views)) if per[i] > lim], per


def holdout(model, views, size, k=5, start=None, bias=0.0, fit_bias=True):
    """Fit on k-1 parts, test on the part held back; returns (residuals (N,2), img (N,2), p_of_each_point) over all held-back views."""
    res_all, img_all, p_all = [], [], []
    idx = np.arange(len(views))
    for fold in range(k):
        test = [views[i] for i in idx if i % k == fold]
        train = [views[i] for i in idx if i % k != fold]
        if len(test) == 0 or len(train) < 4:
            continue
        try:
            fr = fit(train, size, model, start=start, bias=bias, fit_bias=fit_bias)
        except (ValueError, np.linalg.LinAlgError):
            continue
        for v in test:
            out = pose_only(model, fr["p"], v, size=size, bias=fr["bias"])
            if out is None:
                continue
            res_all.append(out[0])
            img_all.append(v.img)
            p_all.append(np.tile(fr["p"][:4], (len(v.img), 1)))
    if not res_all:
        return None
    return np.vstack(res_all), np.vstack(img_all), np.vstack(p_all)


def calibrate(views, size, models=MODELS, folds=5, log=lambda s: None):
    """The whole job: fit every model on every view, test each on held-back views, pick the better one.

    Returns dict(best=<model>, lens=<lens>, models={model: {...}}, text=[lines to show]).
    """
    out = {}
    for m in models:
        log(f"Fitting {NAMES[m]} ...")
        try:
            fr = fit(views, size, m)
            kept, dropped, per = drop_bad_views(fr, size)
            if dropped and len(kept) >= 4:
                fr = fit(kept, size, m, start=fr["p"], bias=fr["bias"])
            else:
                dropped = []
        except (ValueError, np.linalg.LinAlgError) as e:
            out[m] = dict(error=str(e))
            continue
        img = np.vstack([v.img for v in fr["views"]])
        info = dict(p=fr["p"], bias_px=fr["bias"], lens=fr["lens"], views_used=len(fr["views"]), dropped=dropped, rms_px=rms(fr["residuals"]),
                    rings=ring_report(fr["residuals"], img, fr["p"], size))
        ho = holdout(m, fr["views"], size, folds, start=fr["p"], bias=fr["bias"]) if len(fr["views"]) >= 2 * folds else None
        if ho is not None:
            r, im, pp = ho
            info["holdout_rms_px"] = rms(r)
            info["holdout_rings"] = ring_report(r, im, fr["p"], size)
        out[m] = info
    ok = [m for m in models if "p" in out[m]]
    if not ok:
        raise ValueError("no lens could be fitted: " + "; ".join(f"{m}: {out[m].get('error')}" for m in models))

    def score(m):
        i = out[m]
        rings = i.get("holdout_rings") or i["rings"]
        worst = max((r["rms_px"] for r in rings if r["rms_px"] is not None), default=1e9)
        return worst

    best = min(ok, key=score) if len(ok) > 1 else ok[0]
    if "fisheye" in ok and best != "fisheye" and score("fisheye") <= 1.05 * score(best):
        best = "fisheye"                                         # a tie goes to the fisheye curve: it stays sane outside the pictures
    lens = out[best]["lens"]
    p = out[best]["p"]
    # where the lens may be used: as far as the corners that were seen, plus a little, and never past where the curve turns
    allv = [v for v in views]
    th_seen = _max_theta_seen(best, p, allv, size)
    if best == "fisheye":
        lens = lens_from_params("fisheye", p, size, min(MAX_THETA_DEG, math.degrees(th_seen) + 3.0))
    out["best"] = best
    out["lens"] = lens
    out["max_theta_seen_deg"] = math.degrees(th_seen)
    out["text"] = report_text(out, models)
    return out


def _max_theta_seen(model, p, views, size=(640, 480)):
    th = 0.0
    for v in views:
        rays, ok = _rays(model, p, v.img, size)
        if ok.any():
            th = max(th, float(np.arccos(np.clip(rays[ok, 2], -1, 1)).max()))
    return th


def report_text(res, models=MODELS):
    L = []
    for m in models:
        i = res.get(m)
        if not i:
            continue
        if "p" not in i:
            L.append(f"{NAMES[m]}: could not be fitted ({i.get('error')})")
            continue
        L.append(f"{NAMES[m]}: {i['views_used']} pictures, error {i['rms_px']:.2f} px, corner pull {i.get('bias_px', 0.0):+.2f} px"
                 + (f", on held-back pictures {i['holdout_rms_px']:.2f} px" if "holdout_rms_px" in i else ""))
        rows = i.get("holdout_rings") or i["rings"]
        tag = "held-back" if "holdout_rings" in i else "fitted"
        L.append("   error by ring (middle -> corners, " + tag + "): " +
                 "  ".join(f"{r['rms_px']:.2f}px ({r['points']} pts)" if r["rms_px"] is not None else "-" for r in rows))
    if "best" in res:
        L.append(f"-> using: {NAMES[res['best']]}")
    return L
