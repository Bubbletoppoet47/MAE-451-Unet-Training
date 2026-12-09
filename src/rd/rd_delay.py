"""
rd_delay.py - finds the camera delay from the motion itself, no scene knowledge needed.

When the rig turns, the picture shifts between two frames by about (turn rate) x (focal length) x (time between frames).  The gyro
measures the turn rate.  Slide the gyro's curve in time against the picture-shift curve until they match: how far it was slid is
how long the picture was delayed.  (Stacking LiDAR cannot find this by itself: it moves all the points together, so the stack
looks equally crisp whatever the delay.)

The answer is in the program's own convention: a picture's time is its Pi arrival time minus the delay, placed on the L2's clock
by the clock map.  It folds in everything that makes the picture late (the camera, the USB, the Pi) and the small fixed lateness of
the L2 packets, so it is meant to be used as it is, not read as "the camera takes 60 ms".
"""
import cv2
import numpy as np

MAX_GAP_S = 0.15            # only pairs of pictures this close in time are compared: the picture moves little between them, and the gyro's
                            # rate over the gap is a fair measure of the turn


BOOT_RESAMPLES = 200        # how many times the pairs are resampled to see how much the answer moves
BOOT_BLOCK = 20             # ... in runs of this many neighbouring pairs (they are not independent: the rig turns in swings)
BOOT_PCT = (5.0, 95.0)      # the span reported as "the delay is somewhere in here"


def pair_shifts(rec, ks, width=160):
    """(shift_px, response) for the pairs of pictures (k, k+1), k in ks (ascending): the same measurement as image_shifts, but only for the
    pairs asked for, so a recording whose pictures are close together in some places and far apart in others can use just the close ones."""
    out_s, out_r = [], []
    win = None
    last_k, last_g = None, None
    scale = 1.0

    def load(k):
        nonlocal win, scale
        g = cv2.imread(rec.image_path(k), cv2.IMREAD_GRAYSCALE)
        if g is None:
            return None
        scale = width / g.shape[1]
        g = cv2.resize(g, (width, int(round(g.shape[0] * scale))), interpolation=cv2.INTER_AREA).astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
        return g

    for k in ks:
        a = last_g if last_k == k else load(k)
        b = load(k + 1)
        last_k, last_g = k + 1, b
        if a is None or b is None:
            out_s.append(np.nan)
            out_r.append(0.0)
            continue
        (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
        out_s.append(float(np.hypot(dx, dy)) / scale)
        out_r.append(float(resp))
    return np.array(out_s), np.array(out_r)


def close_pairs(rec, max_gap=MAX_GAP_S):
    """Indices k where picture k and k+1 were taken no more than max_gap apart (all of them at 12 a second or more, about 9 in 10 at 8, 3 in 4 at 7, 4 in 10 at 6, almost none at 5 or less, none in an older adaptive recording)."""
    if rec.n_photos() < 2:
        return np.zeros(0, int)
    return np.nonzero(np.diff(np.asarray(rec.f_t, float)) <= max_gap)[0]


def _corr_rows(a, b):
    """Correlation of each row of a with the vector b (0 where a row is flat)."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean()
    den = np.sqrt((a * a).sum(1) * (b * b).sum())
    return np.where(den > 0, (a @ b) / np.where(den > 0, den, 1.0), 0.0)


def _boot_range(turns, seen, cands, n_boot=BOOT_RESAMPLES, block=BOOT_BLOCK, pct=BOOT_PCT, seed=1):
    """The span of delays the answer moves over when the pairs are resampled in runs of `block` neighbours: (low, high) in seconds."""
    n = turns.shape[1]
    rng = np.random.default_rng(seed)
    block = max(1, min(block, n))
    n_blocks = -(-n // block)
    best = np.zeros(n_boot)
    for r in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        best[r] = cands[int(np.argmax(_corr_rows(turns[:, idx], seen[idx])))]
    lo, hi = np.percentile(best, pct)
    return float(lo), float(hi)


def estimate_delay(rec, lo=-0.10, hi=0.40, step=0.002, max_pictures=600, progress=None, max_gap=MAX_GAP_S):
    """Returns dict(delay_s, peak, quality, pictures, note, range_s, width_s).
    delay_s is None when the recording does not turn enough to tell, or when too few pictures are close together (max_gap) to compare,
    as at a low picture rate or in an older adaptive recording.
    quality: correlation at the best delay (1 = the two curves are the same shape).
    range_s / width_s: how well the delay is pinned down.  The pairs of pictures are resampled (in runs, BOOT_RESAMPLES times) and the best
    delay found again each time; range_s is the 5th to 95th percentile of those, width_s its length.  A clean simulated recording gives a
    few ms, a hand-held real one much more.
    The pairs used are the (at most max_pictures) close pairs of neighbouring pictures where the gyro is busiest."""
    if len(rec.imu_w) < 10 or rec.n_photos() < 12:
        return dict(delay_s=None, peak=0.0, quality=0.0, pictures=0, note="needs pictures and gyro samples")
    cand = close_pairs(rec, max_gap)
    if len(cand) < 10:
        return dict(delay_s=None, peak=0.0, quality=0.0, pictures=int(len(cand)),
                    note=f"only {len(cand)} pairs of neighbouring pictures are less than {max_gap:g} s apart (a low picture rate, or an older adaptive recording): "
                         "record a short clip at 12 pictures a second or ALL PICTURES to measure the delay")
    ts_c = np.array([rec.photo_sensor_time(int(k)) for k in cand])
    sp_c = np.interp(ts_c, rec.imu_t, np.linalg.norm(rec.imu_w, axis=1))
    ks = np.sort(cand[np.argsort(-sp_c)[:max_pictures]])
    shift, resp = pair_shifts(rec, ks)
    ok = np.isfinite(shift) & (resp > 0.03)
    if ok.sum() < 10 or np.nanstd(shift[ok]) < 0.5:
        return dict(delay_s=None, peak=0.0, quality=0.0, pictures=int(ok.sum()),
                    note="the pictures hardly move (or have no texture to follow): turn the rig briskly while recording")
    f = float(rec.K[0, 0])
    t_a = np.array([rec.f_t[int(k)] for k in ks])                        # shift i is between picture ks[i] and ks[i]+1
    t_b = np.array([rec.f_t[int(k) + 1] for k in ks])
    sp_rate = shift / f * 1.0                                            # radians turned between the two pictures (small angles)
    cands = np.arange(lo, hi + 1e-9, step)
    sub = np.linspace(0, 1, 5)
    turns = np.zeros((len(cands), int(ok.sum())))            # what the gyro says the rig turned between two pictures, for each delay
    for n, d in enumerate(cands):
        tt = (t_a[:, None] + (t_b - t_a)[:, None] * sub[None, :]) - d     # Pi time of the exposure, five points between the two pictures
        ts = rec.clock.to_sensor(tt) if rec.clock.mode == "sensor" else tt
        # the rotation vector between the two pictures: the mean rate over the interval times its length (gyro axes)
        w = np.stack([np.interp(ts.ravel(), rec.imu_t, rec.imu_w[:, c]).reshape(ts.shape) for c in range(3)], 2).mean(1)
        turns[n] = (np.linalg.norm(w, axis=1) * (t_b - t_a))[ok]
        if progress and n % 20 == 0:
            progress(n, len(cands))
    seen = sp_rate[ok]                                       # what the pictures say
    sc = _corr_rows(turns, seen)
    i = int(np.nanargmax(sc))
    d = float(cands[i])
    if 0 < i < len(cands) - 1:                                          # a parabola through the three points around the peak
        y0, y1, y2 = sc[i - 1], sc[i], sc[i + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            d += float(0.5 * (y0 - y2) / den * step)
    note = "" if sc[i] > 0.8 else "the match is weak (correlation %.2f): check the result by eye" % sc[i]
    lo_d, hi_d = _boot_range(turns, seen, cands)
    return dict(delay_s=d, peak=float(sc[i]), quality=float(sc[i]), pictures=int(ok.sum()), note=note,
                curve=(cands, sc), range_s=(lo_d, hi_d), width_s=hi_d - lo_d)
