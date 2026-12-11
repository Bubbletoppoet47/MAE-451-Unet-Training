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
from dataclasses import dataclass, field, replace  # small record classes (Params, Comp, Dots)

# OpenCV: projects LiDAR points into the picture, erodes a depth buffer
import cv2
# numpy: arrays and matrices
import numpy as np

# Rotation helpers.
import rd_rot as rot
# Estimate the gyro's resting offset and build an orientation track from the IMU.
from rd_session import estimate_gyro_bias, make_track


# The next class is a plain record.
@dataclass
# All the settings that decide how LiDAR points are moved to a picture's moment.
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

    # A copy of the settings with some values changed.
    def with_(self, **kw):
        # The changed copy.
        return replace(self, **kw)


# The next class is a plain record.
@dataclass
# The LiDAR points gathered for one picture, after they were moved.
class Comp:
    pts: np.ndarray                   # (N,3) float32, LiDAR axes, as seen from where the rig was at the picture's time
    inten: np.ndarray
    age: np.ndarray                   # (N,) float32, seconds before the picture (negative: after)
    t_photo: float                    # internal time of the picture
    packets: int
    corrected: bool                   # False: there was no IMU, nothing could be corrected


# The next class is a plain record.
@dataclass
# The points that land in the picture, as pixel positions with their depth.
class Dots:
    u: np.ndarray
    v: np.ndarray
    z: np.ndarray                     # depth along the camera's axis, m
    age: np.ndarray
    idx: np.ndarray                   # which of Comp.pts each dot is
    pc: np.ndarray                    # (n,3) camera-frame position of each dot


# Project LiDAR points into the camera picture.
def project_idx(rec, pts_L, zmin=0.02):
    """LiDAR points -> pixel columns/rows, depth, and which input each one is (only points that land in the picture)."""
    # No points.
    if len(pts_L) == 0:
        # An empty answer...
        e = np.empty(0)
        # ...in the shape the caller expects.
        return e, e, e, np.empty(0, int), np.empty((0, 3))
    # Move the points from the LiDAR's axes into the camera's (rotate, then shift).
    pc = pts_L.astype(np.float64) @ rec.R_cl.T + rec.t_cl
    # Depth (z), and sideways and down offsets (x, y).
    z, x, y = pc[:, 2], pc[:, 0], pc[:, 1]
    # Keep points in front of the camera and inside a wide cone around its axis (up to about 63 degrees off it).
    ok = np.nonzero((z > zmin) & ((x * x + y * y) < 4.0 * z * z))[0]
    # None left.
    if len(ok) == 0:
        # An empty answer...
        e = np.empty(0)
        # ...in the shape the caller expects.
        return e, e, e, np.empty(0, int), np.empty((0, 3))
    # Project them into the picture using the camera matrix and the lens distortion.
    uv, _ = cv2.projectPoints(pc[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), rec.K, rec.dist)
    # One row (column, row) per point.
    uv = uv.reshape(-1, 2)
    # Picture width and height.
    w, h = rec.size
    # Keep only the points that land inside the picture.
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    # Their numbers in the original list.
    sel = ok[inside]
    # Pixel column, pixel row, depth, which point it was, and its position in camera axes.
    return uv[inside, 0], uv[inside, 1], pc[sel, 2], sel, pc[sel]


# Drop a dot if something clearly nearer is right next to it in the picture (an old wall measurement must not shine through an object).
def occlusion_filter(u, v, z, size, rad=2, rel=0.06, floor=0.12):
    """Keeps a dot unless something clearly nearer lies within `rad` pixels of it: an old measurement of the wall behind an object
    must not shine through that object.  Returns a boolean mask."""
    # No dots.
    if len(u) == 0:
        # Nothing to keep.
        return np.zeros(0, bool)
    # Picture width and height.
    w, h = size
    # Pixel column of each dot, kept inside the picture.
    ui = np.clip(np.round(u).astype(int), 0, w - 1)
    # Pixel row of each dot, kept inside the picture.
    vi = np.clip(np.round(v).astype(int), 0, h - 1)
    # A depth buffer, filled with "very far".
    buf = np.full((h, w), 1e6, np.float32)
    # Far to near, so near dots overwrite far ones in the buffer.
    order = np.argsort(-z)                                  # far first, near overwrites
    # Put each dot's depth into the buffer.
    buf[vi[order], ui[order]] = z[order]
    # The size of the neighbourhood to look at.
    k = 2 * rad + 1
    # The nearest depth within that neighbourhood of every pixel.
    near = cv2.erode(buf, np.ones((k, k), np.uint8))
    # Keep a dot if nothing much nearer (more than a small margin) lies next to it.
    return z <= near[vi, ui] + np.maximum(floor, rel * z)


# Make a depth picture from the dots: millimetres, nearest dot per pixel, 0 where there is none.
def depth_map(u, v, z, size, rmin=0.0, rmax=1e9):
    """uint16 millimetres, nearest return per pixel, 0 = nothing: the same as the depth/*.png Record data writes."""
    # Picture width and height.
    w, h = size
    # The empty depth picture.
    d = np.zeros((h, w), np.uint16)
    # Keep the dots between the minimum and maximum distance.
    keep = (z >= rmin) & (z <= rmax)
    # Drop the others.
    u, v, z = u[keep], v[keep], z[keep]
    # If any dots remain...
    if len(u):
        # ...their pixel columns...
        ui = np.clip(np.round(u).astype(int), 0, w - 1)
        # ...and rows, kept inside the picture...
        vi = np.clip(np.round(v).astype(int), 0, h - 1)
        # ...far to near, so the nearest dot wins at each pixel...
        o = np.argsort(-z)
        # ...and write each distance in millimetres (at least 1, so 0 can mean "no dot").
        d[vi[o], ui[o]] = np.clip(z[o] * 1000, 1, 65535).astype(np.uint16)
    # The depth picture.
    return d


# Moves the LiDAR points around each picture to the picture's moment.
class Backfiller:
    # Remember the recording.
    def __init__(self, rec):
        # The recording.
        self.rec = rec
        # Orientation tracks already built, so each is built once.
        self._tracks = {}

    # The IMU orientation track for these settings (built once, then reused).
    def track(self, p):
        # What the track depends on: quaternion or gyro, and whether the gyro's offset is removed.
        key = (p.source, bool(p.debias) if p.source == "gyro" else False)
        # Not built yet.
        if key not in self._tracks:
            # The gyro's resting offset, if it is to be removed.
            bias = estimate_gyro_bias(self.rec) if key[1] else None
            # Build and keep it.
            self._tracks[key] = make_track(self.rec, p.source, bias)
        # The track.
        return self._tracks[key]

    # ---- the correction
    # The turning point and the speed, converted from camera axes to LiDAR axes.
    def _lever(self, p):
        """c and v in LiDAR axes from the settings in camera axes."""
        # The recording.
        rec = self.rec
        # The turning point in camera axes: behind the camera.
        c_cam = np.array([0.0, 0.0, -p.pivot_back])
        # The same point in LiDAR axes.
        c_L = rec.R_cl.T @ (c_cam - rec.t_cl)
        # The velocity in LiDAR axes.
        v_L = rec.R_cl.T @ np.asarray(p.velocity, float)
        # Both.
        return c_L, v_L

    # Gather the points around picture k and move them to the picture's moment.
    def compensate(self, k, p, correct=True):
        """Points of the window around picture k, moved to the picture's moment.  correct=False moves nothing (the same points,
        stacked as they are: what the window would give today)."""
        # The recording.
        rec = self.rec
        # The picture's time on the LiDAR's clock, allowing for the camera delay.
        s_p = rec.photo_sensor_time(k, p.delay)
        # The packets in the time window around the picture.
        i0, i1 = rec.packet_range(s_p - p.back, s_p + p.fwd)
        # Where their points start and end in the big list of points.
        a, b = rec.pk_off[i0], rec.pk_off[i1]
        # Those points.
        pts = rec.pts[a:b]
        # How many points each packet has.
        n_pkt = np.diff(rec.pk_off[i0:i1 + 1])
        # Which packet each point came from.
        pkt = np.repeat(np.arange(i0, i1), n_pkt)
        # The time each point was measured: its packet's time plus its place in the packet.
        t_pt = rec.pk_t[pkt] + rec.pt_dt[a:b]
        # How long before the picture each point was measured.
        age = (s_p - t_pt).astype(np.float32)
        # Their brightness.
        inten = rec.pts_i[a:b]
        # The orientation track (none when no correction is wanted).
        tr = self.track(p) if correct else None
        # No IMU, no correction wanted, or no points...
        if tr is None or len(pts) == 0:
            # ...give the points as they are.
            return Comp(pts.copy(), inten, age, s_p, i1 - i0, False)
        # The turning point and speed in LiDAR axes.
        c_L, v_L = self._lever(p)
        # How the IMU's axes sit in the LiDAR's axes.
        A = np.asarray(p.axes, float)
        # The rig's orientation when each point was measured.
        R_i = tr.R_at(t_pt)                                   # (N,3,3)
        # The rig's orientation at the picture's moment.
        R_p = tr.R_at(np.array([s_p]))[0]
        # If the quaternion turns the room into the sensor instead...
        if p.invert:
            # ...use the opposite turns.
            R_i = np.swapaxes(R_i, 1, 2)
            # The same for the picture's orientation.
            R_p = R_p.T
        # Step 1 of the formula at the top: A^T (p - c), the point relative to the turning point, in IMU axes.
        x = (pts.astype(np.float64) - c_L) @ A                # A^T (p - c), as rows
        # Step 2: turn it by the orientation at the time it was measured.
        x = np.einsum("nij,nj->ni", R_i, x)                   # R_i ...
        # Step 3: turn it back by the picture's orientation.
        x = x @ R_p                                           # R_p^T ...
        # Step 4: back into LiDAR axes.
        x = x @ A.T                                           # A ...
        # Step 5: add the turning point back, and subtract how far the rig moved since the point was measured.
        x = x + c_L - np.outer(s_p - t_pt, v_L)
        # The moved points, with their brightness, age and the picture's time.
        return Comp(x.astype(np.float32), inten, age, s_p, i1 - i0, True)

    # ---- dots on the picture
    # Turn the moved points into dots on the picture.
    def dots(self, comp, p):
        # The recording.
        rec = self.rec
        # Project the points into the picture.
        u, v, z, sel, pc = project_idx(rec, comp.pts)
        # Keep dots between the minimum and maximum distance.
        keep = (z >= p.rmin) & (z <= p.rmax)
        # Drop the others.
        u, v, z, sel, pc = u[keep], v[keep], z[keep], sel[keep], pc[keep]
        # If the occlusion filter is on...
        if p.occlusion and len(u):
            # ...find the dots that are hidden behind something nearer...
            m = occlusion_filter(u, v, z, rec.size)
            # ...and drop them.
            u, v, z, sel, pc = u[m], v[m], z[m], sel[m], pc[m]
        # The dots, each with its age.
        return Dots(u, v, z, comp.age[sel], sel, pc)

    # Move the points for picture k and make the dots, in one step.
    def backfilled(self, k, p):
        # The moved points.
        comp = self.compensate(k, p, True)
        # The points and the dots.
        return comp, self.dots(comp, p)

    # What the Pi's normal recorder does: the points that arrived just before the picture, stacked without correction.
    def today(self, k, p):
        """What Record data does today: the points that arrived in the last `today_hang` seconds before the picture was stamped,
        stacked as they are."""
        # The recording.
        rec = self.rec
        # The end of the window: the picture's arrival time.
        t_end = rec.f_t[k] - p.today_lag
        # The first packet in the window.
        i0 = int(np.searchsorted(rec.pk_recv, t_end - p.today_hang, "left"))
        # The last packet in the window, plus one.
        i1 = int(np.searchsorted(rec.pk_recv, t_end, "right"))
        # Where their points start and end.
        a, b = rec.pk_off[i0], rec.pk_off[i1]
        # Those points.
        pts = rec.pts[a:b]
        # The points as they are, with zero age.
        comp = Comp(pts.copy(), rec.pts_i[a:b], np.zeros(len(pts), np.float32), 0.0, i1 - i0, False)
        # The real recorder keeps the nearest return per pixel and does not test for occlusion.
        # the real recorder keeps the nearest return per pixel but no occlusion test
        # Project the points into the picture.
        u, v, z, sel, pc = project_idx(rec, pts)
        # Keep dots between the minimum and maximum distance.
        keep = (z >= p.rmin) & (z <= p.rmax)
        # The points and the dots.
        return comp, Dots(u[keep], v[keep], z[keep], comp.age[sel[keep]], sel[keep], pc[keep])


# The wall check: ways to see whether the correction worked.
# ---------------------------------------------------------------------------------------------------------------------------
# The wall check
# ---------------------------------------------------------------------------------------------------------------------------

# Count the points as seen from above, in a grid.
def topdown(rec, pts_L, band=0.5, xr=(-4.0, 4.0), zr=(0.0, 8.0), cell=0.05):
    """Counts of points seen from above (camera frame: x across, z ahead), keeping only the points within `band` metres of the camera's
    height.  Rows run along z, columns along x."""
    # The points in camera axes.
    pc = pts_L.astype(np.float64) @ rec.R_cl.T + rec.t_cl
    # Keep points near the camera's height (a horizontal slice).
    m = np.abs(pc[:, 1]) <= band
    # Only those.
    pc = pc[m]
    # Number of cells across.
    nx = int(round((xr[1] - xr[0]) / cell))
    # Number of cells away from the camera.
    nz = int(round((zr[1] - zr[0]) / cell))
    # Count the points in each cell.
    H, _, _ = np.histogram2d(pc[:, 2], pc[:, 0], bins=[nz, nx], range=[zr, xr])
    # The grid of counts.
    return H


# Points nearer than this are left out of the crispness score (see the note: they move with the rig).
CRISP_RMIN = 1.0       # m.  Points nearer than this are left out of the crispness score: on a hand-held rig they are mostly the person and the
                       # rig itself, which move WITH the sensor, so they are crisp when stacked as they are and blur when "corrected".  They
                       # are only 6-15 % of the dots on the real recordings but dense enough to decide the score (on one real recording they
                       # made the best correction look worse than none); beyond 1 m all three real recordings agree.


# A score: how tightly the points sit on thin surfaces. Higher is better.
def crispness(rec, pts_L, cell=0.05, rmax=8.0, rmin=CRISP_RMIN):
    """How tightly the points sit on thin sheets, in 3D: the average number of points in the 5 cm cell a point falls in, for the points
    between rmin and rmax from the camera.  Surfaces that line up give a high number, surfaces smeared by motion a low one.  Compare the
    SAME points with different settings (or with and without the correction); the number means nothing between different pictures."""
    # No points.
    if len(pts_L) == 0:
        # Score zero.
        return 0.0
    # The points in camera axes.
    pc = pts_L.astype(np.float64) @ rec.R_cl.T + rec.t_cl
    # Each point's squared distance from the camera.
    r2 = np.einsum("ij,ij->i", pc, pc)
    # Keep points between the minimum and maximum distance.
    pc = pc[(r2 <= rmax * rmax) & (r2 >= rmin * rmin)]
    # None left.
    if len(pc) == 0:
        # Score zero.
        return 0.0
    # Which 5 cm cell each point falls in.
    idx = np.floor(pc / cell).astype(np.int64)
    # One number per cell, so cells can be counted.
    key = (idx[:, 0] * 1000003 + idx[:, 1]) * 1000003 + idx[:, 2]
    # How many points are in each occupied cell.
    _, cnt = np.unique(key, return_counts=True)
    # As real numbers.
    cnt = cnt.astype(np.float64)
    # The average number of points in the cell a point lies in: high when points pile up on surfaces, low when motion smears them.
    return float((cnt * cnt).sum() / cnt.sum())


# Compare the stack with and without the correction for picture k.
def wall_check(bf, k, p, band=0.5):
    """(top-down counts uncorrected, top-down counts corrected, crispness uncorrected, crispness corrected) for the window of picture k."""
    # The corrected points.
    comp_c = bf.compensate(k, p, True)
    # The same points, uncorrected.
    comp_r = bf.compensate(k, p, False)
    # Top-down counts, corrected.
    Hc = topdown(bf.rec, comp_c.pts, band)
    # Top-down counts, uncorrected.
    Hr = topdown(bf.rec, comp_r.pts, band)
    # Both grids and both crispness scores.
    return Hr, Hc, crispness(bf.rec, comp_r.pts), crispness(bf.rec, comp_c.pts)


# The average crispness of the corrected points over several pictures.
def score(bf, ks, p):
    """Mean crispness of the corrected stack over several pictures: what auto_axes and the tuners maximise."""
    # One number: what the searches try to make as large as possible.
    return float(np.mean([crispness(bf.rec, bf.compensate(k, p, True).pts) for k in ks]))


# Choose pictures taken while the rig turns fastest, where a wrong setting shows most.
def pick_moving_photos(rec, n=4):
    """Pictures taken while the rig turns fastest: the ones where a wrong setting shows most."""
    # Without IMU data...
    if len(rec.imu_w) < 2 or rec.n_photos() == 0:
        # ...just take the first few pictures.
        return list(range(min(n, rec.n_photos())))
    # How fast the rig turns at each IMU sample.
    speed = np.linalg.norm(rec.imu_w, axis=1)
    # The IMU sample times.
    t = rec.imu_t
    # The time of every picture.
    ts = np.array([rec.photo_sensor_time(k) for k in range(rec.n_photos())])
    # The turning speed at each picture.
    sp = np.interp(ts, t, speed)
    # Ignore pictures at the very start and end, where there are not enough packets around them.
    margin = np.where((ts > rec.pk_t[0] + 1.0) & (ts < rec.pk_t[-1] - 0.2), 1.0, 0.0)
    # The pictures, fastest turning first.
    order = np.argsort(-(sp * margin))
    # The chosen pictures.
    out = []
    # Go down the list...
    for k in order:
        # ...keeping a picture only if it is not within three pictures of one already chosen...
        if all(abs(int(k) - o) > 3 for o in out):
            # ...so they are spread out.
            out.append(int(k))
        # Enough pictures.
        if len(out) >= n:
            # Stop.
            break
    # The chosen pictures in time order.
    return sorted(out)


# Try each way the IMU can be mounted (and both quaternion senses) and find the one that makes the picture crispest.
def auto_axes(bf, p, photos=None, progress=None):
    """Tries the 24 ways the IMU can be mounted (and both quaternion senses) and returns (best_params, table) where table lists
    (score, axes, invert) best first.  The score is the crispness of the stacked points over a few pictures where the rig turns fast."""
    # The pictures to score on.
    photos = photos or pick_moving_photos(bf.rec)
    # The scores.
    rows = []
    # The 24 mountings.
    mats = rot.axes_24()
    # Try each in turn.
    for n, M in enumerate(mats):
        # With both quaternion senses, or only the normal one if the gyro is used.
        for inv in ((False, True) if p.source == "quat" else (False,)):
            # The settings with this mounting.
            q = p.with_(axes=M, invert=inv)
            # Score it.
            rows.append((score(bf, photos, q), M, inv))
        # Report progress after each mounting.
        if progress:
            # How far along we are.
            progress(n + 1, len(mats))
    # Best score first.
    rows.sort(key=lambda r: -r[0])
    # The settings with the best mounting, and the whole table.
    return p.with_(axes=rows[0][1], invert=rows[0][2]), rows


# ---------------------------------------------------------------------------------------------------------------------------
# Tuning one setting at a time
# ---------------------------------------------------------------------------------------------------------------------------

# A copy of the settings with one value changed.
def set_field(p, field, value):
    """A copy of p with one setting changed.  field: delay | pivot_back | vx | vy | vz (velocity in camera axes) | back | fwd."""
    # The speed is stored as three numbers; change one of them.
    if field in ("vx", "vy", "vz"):
        # The three speeds as a list.
        vel = list(p.velocity)
        # Change the one asked for.
        vel["xyz".index(field[1])] = float(value)
        # The settings with the new speed.
        return p.with_(velocity=tuple(vel))
    # Any other setting: change it directly.
    return p.with_(**{field: float(value)})


# Try several values of one setting and score each.
def scan(bf, ks, p, field, values, progress=None):
    """[(score, value), ...]: the crispness of the corrected stack for each candidate of one setting."""
    # The scores.
    rows = []
    # Each value in turn.
    for n, v in enumerate(values):
        # Score the settings with this value.
        rows.append((score(bf, ks, set_field(p, field, v)), float(v)))
        # Report progress after each value.
        if progress:
            # How far along we are.
            progress(n + 1, len(values))
    # The (score, value) pairs.
    return rows


# Find the best value of one setting: a coarse search, then a fine search around the best.
def tune(bf, ks, p, field, lo, hi, coarse, fine, progress=None):
    """Looks for the value of one setting that makes the stack crispest: a coarse scan of [lo, hi], then a fine one around the best.
    Returns (best_value, all_rows, gain) where gain is best score / score at the starting value."""
    # The score before any change.
    start = score(bf, ks, p)
    # The coarse search over the whole range.
    rows = scan(bf, ks, p, field, np.arange(lo, hi + 1e-9, coarse), progress)
    # The best value from it.
    v0 = max(rows)[1]
    # The fine search just around that value.
    rows += scan(bf, ks, p, field, np.arange(v0 - coarse, v0 + coarse + 1e-9, fine))
    # The best of all the values tried.
    best = max(rows)
    # The best value, all the scores, and how many times better than the start it is.
    return best[1], rows, best[0] / max(start, 1e-9)
