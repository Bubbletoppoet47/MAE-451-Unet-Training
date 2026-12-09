"""
rd_backfill.py - the post-processing: for one picture, take the LiDAR points from a window of time around it and move every one of
them to where it would have been measured if the rig had stood where it stood at the moment of the picture.

A point p measured at time t_i, when the rig had orientation R_i, is brought into the rig's frame at the picture's time t_p by

        p' = A  R_p^T R_i  A^T (p - c)  +  c  -  v (t_p - t_i)

  R_i, R_p   the IMU's orientation at t_i and t_p (the L2's own quaternion, or the integrated gyro)
  A          how the IMU's axes sit in the LiDAR's axes (p_lidar = A p_imu); the 24 mounting choices are tried by auto_axes
  c          the point the rig turns about, in LiDAR axes (0 = it turns about itself; an arm swing turns about the shoulder)
  v          how fast the rig is moving, LiDAR axes (0 = standing; walking, a bike: set by hand until the wall check sharpens)

With c = 0 and v = 0 it is a pure turn, and that part needs nothing but the rotations.  The other two are what is left over when
the rig also moves: a rig swung on an arm moves about 0.5 m while it turns a radian, which a pure turn cannot take out.
"""
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

import rd_rot as rot
from rd_session import estimate_gyro_bias, make_track


@dataclass
class Params:
    back: float = 1.0                 # seconds of LiDAR before the picture
    fwd: float = 0.0                  # seconds after it
    delay: float = 0.0                # camera delay: the picture was taken this long before it was stamped
    source: str = "quat"              # quat | gyro
    axes: np.ndarray = field(default_factory=lambda: np.eye(3))
    invert: bool = False              # the quaternion turns the room into the sensor instead of the sensor into the room
    pivot_back: float = 0.0           # metres behind the camera that the rig turns about
    velocity: tuple = (0.0, 0.0, 0.0)  # m/s in camera axes (x right, y down, z forward)
    rmin: float = 0.15
    rmax: float = 10.0
    occlusion: bool = True
    debias: bool = False              # remove the gyro's average rate (gyro source only)
    today_hang: float = 0.2           # what Record data does today: the last 0.2 s, no correction
    today_lag: float = 0.0

    def with_(self, **kw):
        return replace(self, **kw)


@dataclass
class Comp:
    pts: np.ndarray                   # (N,3) float32, LiDAR axes, as seen from where the rig was at the picture's time
    inten: np.ndarray
    age: np.ndarray                   # (N,) float32, seconds before the picture (negative: after)
    t_photo: float                    # internal time of the picture
    packets: int
    corrected: bool                   # False: there was no IMU, nothing could be corrected


@dataclass
class Dots:
    u: np.ndarray
    v: np.ndarray
    z: np.ndarray                     # depth along the camera's axis, m
    age: np.ndarray
    idx: np.ndarray                   # which of Comp.pts each dot is
    pc: np.ndarray                    # (n,3) camera-frame position of each dot


def project_idx(rec, pts_L, zmin=0.02):
    """LiDAR points -> pixel columns/rows, depth, and which input each one is (only points that land in the picture)."""
    if len(pts_L) == 0:
        e = np.empty(0)
        return e, e, e, np.empty(0, int), np.empty((0, 3))
    pc = pts_L.astype(np.float64) @ rec.R_cl.T + rec.t_cl
    z, x, y = pc[:, 2], pc[:, 0], pc[:, 1]
    ok = np.nonzero((z > zmin) & ((x * x + y * y) < 4.0 * z * z))[0]
    if len(ok) == 0:
        e = np.empty(0)
        return e, e, e, np.empty(0, int), np.empty((0, 3))
    uv, _ = cv2.projectPoints(pc[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), rec.K, rec.dist)
    uv = uv.reshape(-1, 2)
    w, h = rec.size
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    sel = ok[inside]
    return uv[inside, 0], uv[inside, 1], pc[sel, 2], sel, pc[sel]


def occlusion_filter(u, v, z, size, rad=2, rel=0.06, floor=0.12):
    """Keeps a dot unless something clearly nearer lies within `rad` pixels of it: an old measurement of the wall behind an object
    must not shine through that object.  Returns a boolean mask."""
    if len(u) == 0:
        return np.zeros(0, bool)
    w, h = size
    ui = np.clip(np.round(u).astype(int), 0, w - 1)
    vi = np.clip(np.round(v).astype(int), 0, h - 1)
    buf = np.full((h, w), 1e6, np.float32)
    order = np.argsort(-z)                                  # far first, near overwrites
    buf[vi[order], ui[order]] = z[order]
    k = 2 * rad + 1
    near = cv2.erode(buf, np.ones((k, k), np.uint8))
    return z <= near[vi, ui] + np.maximum(floor, rel * z)


def depth_map(u, v, z, size, rmin=0.0, rmax=1e9):
    """uint16 millimetres, nearest return per pixel, 0 = nothing: the same as the depth/*.png Record data writes."""
    w, h = size
    d = np.zeros((h, w), np.uint16)
    keep = (z >= rmin) & (z <= rmax)
    u, v, z = u[keep], v[keep], z[keep]
    if len(u):
        ui = np.clip(np.round(u).astype(int), 0, w - 1)
        vi = np.clip(np.round(v).astype(int), 0, h - 1)
        o = np.argsort(-z)
        d[vi[o], ui[o]] = np.clip(z[o] * 1000, 1, 65535).astype(np.uint16)
    return d


class Backfiller:
    def __init__(self, rec):
        self.rec = rec
        self._tracks = {}

    def track(self, p):
        key = (p.source, bool(p.debias) if p.source == "gyro" else False)
        if key not in self._tracks:
            bias = estimate_gyro_bias(self.rec) if key[1] else None
            self._tracks[key] = make_track(self.rec, p.source, bias)
        return self._tracks[key]

    # ---- the correction
    def _lever(self, p):
        """c and v in LiDAR axes from the settings in camera axes."""
        rec = self.rec
        c_cam = np.array([0.0, 0.0, -p.pivot_back])
        c_L = rec.R_cl.T @ (c_cam - rec.t_cl)
        v_L = rec.R_cl.T @ np.asarray(p.velocity, float)
        return c_L, v_L

    def compensate(self, k, p, correct=True):
        """Points of the window around picture k, moved to the picture's moment.  correct=False moves nothing (the same points,
        stacked as they are: what the window would give today)."""
        rec = self.rec
        s_p = rec.photo_sensor_time(k, p.delay)
        i0, i1 = rec.packet_range(s_p - p.back, s_p + p.fwd)
        a, b = rec.pk_off[i0], rec.pk_off[i1]
        pts = rec.pts[a:b]
        n_pkt = np.diff(rec.pk_off[i0:i1 + 1])
        pkt = np.repeat(np.arange(i0, i1), n_pkt)
        t_pt = rec.pk_t[pkt] + rec.pt_dt[a:b]
        age = (s_p - t_pt).astype(np.float32)
        inten = rec.pts_i[a:b]
        tr = self.track(p) if correct else None
        if tr is None or len(pts) == 0:
            return Comp(pts.copy(), inten, age, s_p, i1 - i0, False)
        c_L, v_L = self._lever(p)
        A = np.asarray(p.axes, float)
        R_i = tr.R_at(t_pt)                                   # (N,3,3)
        R_p = tr.R_at(np.array([s_p]))[0]
        if p.invert:
            R_i = np.swapaxes(R_i, 1, 2)
            R_p = R_p.T
        x = (pts.astype(np.float64) - c_L) @ A                # A^T (p - c), as rows
        x = np.einsum("nij,nj->ni", R_i, x)                   # R_i ...
        x = x @ R_p                                           # R_p^T ...
        x = x @ A.T                                           # A ...
        x = x + c_L - np.outer(s_p - t_pt, v_L)
        return Comp(x.astype(np.float32), inten, age, s_p, i1 - i0, True)

    # ---- dots on the picture
    def dots(self, comp, p):
        rec = self.rec
        u, v, z, sel, pc = project_idx(rec, comp.pts)
        keep = (z >= p.rmin) & (z <= p.rmax)
        u, v, z, sel, pc = u[keep], v[keep], z[keep], sel[keep], pc[keep]
        if p.occlusion and len(u):
            m = occlusion_filter(u, v, z, rec.size)
            u, v, z, sel, pc = u[m], v[m], z[m], sel[m], pc[m]
        return Dots(u, v, z, comp.age[sel], sel, pc)

    def backfilled(self, k, p):
        comp = self.compensate(k, p, True)
        return comp, self.dots(comp, p)

    def today(self, k, p):
        """What Record data does today: the points that arrived in the last `today_hang` seconds before the picture was stamped,
        stacked as they are."""
        rec = self.rec
        t_end = rec.f_t[k] - p.today_lag
        i0 = int(np.searchsorted(rec.pk_recv, t_end - p.today_hang, "left"))
        i1 = int(np.searchsorted(rec.pk_recv, t_end, "right"))
        a, b = rec.pk_off[i0], rec.pk_off[i1]
        pts = rec.pts[a:b]
        comp = Comp(pts.copy(), rec.pts_i[a:b], np.zeros(len(pts), np.float32), 0.0, i1 - i0, False)
        # the real recorder keeps the nearest return per pixel but no occlusion test
        u, v, z, sel, pc = project_idx(rec, pts)
        keep = (z >= p.rmin) & (z <= p.rmax)
        return comp, Dots(u[keep], v[keep], z[keep], comp.age[sel[keep]], sel[keep], pc[keep])


# ---------------------------------------------------------------------------------------------------------------------------
# The wall check
# ---------------------------------------------------------------------------------------------------------------------------

def topdown(rec, pts_L, band=0.5, xr=(-4.0, 4.0), zr=(0.0, 8.0), cell=0.05):
    """Counts of points seen from above (camera frame: x across, z ahead), keeping only the points within `band` metres of the camera's
    height.  Rows run along z, columns along x."""
    pc = pts_L.astype(np.float64) @ rec.R_cl.T + rec.t_cl
    m = np.abs(pc[:, 1]) <= band
    pc = pc[m]
    nx = int(round((xr[1] - xr[0]) / cell))
    nz = int(round((zr[1] - zr[0]) / cell))
    H, _, _ = np.histogram2d(pc[:, 2], pc[:, 0], bins=[nz, nx], range=[zr, xr])
    return H


CRISP_RMIN = 1.0       # m.  Points nearer than this are left out of the crispness score: on a hand-held rig they are mostly the person and the
                       # rig itself, which move WITH the sensor, so they are crisp when stacked as they are and blur when "corrected".  They
                       # are only 6-15 % of the dots on the real recordings but dense enough to decide the score (on one real recording they
                       # made the best correction look worse than none); beyond 1 m all three real recordings agree.


def crispness(rec, pts_L, cell=0.05, rmax=8.0, rmin=CRISP_RMIN):
    """How tightly the points sit on thin sheets, in 3D: the average number of points in the 5 cm cell a point falls in, for the points
    between rmin and rmax from the camera.  Surfaces that line up give a high number, surfaces smeared by motion a low one.  Compare the
    SAME points with different settings (or with and without the correction); the number means nothing between different pictures."""
    if len(pts_L) == 0:
        return 0.0
    pc = pts_L.astype(np.float64) @ rec.R_cl.T + rec.t_cl
    r2 = np.einsum("ij,ij->i", pc, pc)
    pc = pc[(r2 <= rmax * rmax) & (r2 >= rmin * rmin)]
    if len(pc) == 0:
        return 0.0
    idx = np.floor(pc / cell).astype(np.int64)
    key = (idx[:, 0] * 1000003 + idx[:, 1]) * 1000003 + idx[:, 2]
    _, cnt = np.unique(key, return_counts=True)
    cnt = cnt.astype(np.float64)
    return float((cnt * cnt).sum() / cnt.sum())


def wall_check(bf, k, p, band=0.5):
    """(top-down counts uncorrected, top-down counts corrected, crispness uncorrected, crispness corrected) for the window of picture k."""
    comp_c = bf.compensate(k, p, True)
    comp_r = bf.compensate(k, p, False)
    Hc = topdown(bf.rec, comp_c.pts, band)
    Hr = topdown(bf.rec, comp_r.pts, band)
    return Hr, Hc, crispness(bf.rec, comp_r.pts), crispness(bf.rec, comp_c.pts)


def score(bf, ks, p):
    """Mean crispness of the corrected stack over several pictures: what auto_axes and the tuners maximise."""
    return float(np.mean([crispness(bf.rec, bf.compensate(k, p, True).pts) for k in ks]))


def pick_moving_photos(rec, n=4):
    """Pictures taken while the rig turns fastest: the ones where a wrong setting shows most."""
    if len(rec.imu_w) < 2 or rec.n_photos() == 0:
        return list(range(min(n, rec.n_photos())))
    speed = np.linalg.norm(rec.imu_w, axis=1)
    t = rec.imu_t
    ts = np.array([rec.photo_sensor_time(k) for k in range(rec.n_photos())])
    sp = np.interp(ts, t, speed)
    margin = np.where((ts > rec.pk_t[0] + 1.0) & (ts < rec.pk_t[-1] - 0.2), 1.0, 0.0)
    order = np.argsort(-(sp * margin))
    out = []
    for k in order:
        if all(abs(int(k) - o) > 3 for o in out):
            out.append(int(k))
        if len(out) >= n:
            break
    return sorted(out)


def auto_axes(bf, p, photos=None, progress=None):
    """Tries the 24 ways the IMU can be mounted (and both quaternion senses) and returns (best_params, table) where table lists
    (score, axes, invert) best first.  The score is the crispness of the stacked points over a few pictures where the rig turns fast."""
    photos = photos or pick_moving_photos(bf.rec)
    rows = []
    mats = rot.axes_24()
    for n, M in enumerate(mats):
        for inv in ((False, True) if p.source == "quat" else (False,)):
            q = p.with_(axes=M, invert=inv)
            rows.append((score(bf, photos, q), M, inv))
        if progress:
            progress(n + 1, len(mats))
    rows.sort(key=lambda r: -r[0])
    return p.with_(axes=rows[0][1], invert=rows[0][2]), rows


# ---------------------------------------------------------------------------------------------------------------------------
# Tuning one setting at a time
# ---------------------------------------------------------------------------------------------------------------------------

def set_field(p, field, value):
    """A copy of p with one setting changed.  field: delay | pivot_back | vx | vy | vz (velocity in camera axes) | back | fwd."""
    if field in ("vx", "vy", "vz"):
        vel = list(p.velocity)
        vel["xyz".index(field[1])] = float(value)
        return p.with_(velocity=tuple(vel))
    return p.with_(**{field: float(value)})


def scan(bf, ks, p, field, values, progress=None):
    """[(score, value), ...]: the crispness of the corrected stack for each candidate of one setting."""
    rows = []
    for n, v in enumerate(values):
        rows.append((score(bf, ks, set_field(p, field, v)), float(v)))
        if progress:
            progress(n + 1, len(values))
    return rows


def tune(bf, ks, p, field, lo, hi, coarse, fine, progress=None):
    """Looks for the value of one setting that makes the stack crispest: a coarse scan of [lo, hi], then a fine one around the best.
    Returns (best_value, all_rows, gain) where gain is best score / score at the starting value."""
    start = score(bf, ks, p)
    rows = scan(bf, ks, p, field, np.arange(lo, hi + 1e-9, coarse), progress)
    v0 = max(rows)[1]
    rows += scan(bf, ks, p, field, np.arange(v0 - coarse, v0 + coarse + 1e-9, fine))
    best = max(rows)
    return best[1], rows, best[0] / max(start, 1e-9)
