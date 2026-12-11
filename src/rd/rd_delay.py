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
import cv2  # OpenCV: reading pictures and measuring how far a picture moved
import numpy as np  # numpy: arrays and statistics

# Only compare two pictures taken this close together in time.
MAX_GAP_S = 0.15            # only pairs of pictures this close in time are compared: the picture moves little between them, and the gyro's
                            # rate over the gap is a fair measure of the turn


# Settings for the "how sure is the answer" check: how many resamplings...
BOOT_RESAMPLES = 200        # how many times the pairs are resampled to see how much the answer moves
# ...and how many neighbouring pairs are kept together in each piece.
BOOT_BLOCK = 20             # ... in runs of this many neighbouring pairs (they are not independent: the rig turns in swings)
# The reported range runs from the 5th to the 95th percentile of the answers.
BOOT_PCT = (5.0, 95.0)      # the span reported as "the delay is somewhere in here"


# For each pair of neighbouring pictures, measure how many pixels the picture shifted.
def pair_shifts(rec, ks, width=160):
    """(shift_px, response) for the pairs of pictures (k, k+1), k in ks (ascending): the same measurement as image_shifts, but only for the
    pairs asked for, so a recording whose pictures are close together in some places and far apart in others can use just the close ones."""
    # The shifts found and how clear each measurement was.
    out_s, out_r = [], []
    # A smoothing window, made once from the first picture's size.
    win = None
    # The previous picture, kept so each picture is read only once.
    last_k, last_g = None, None
    # How much the pictures were shrunk (set when the first picture is read).
    scale = 1.0

    # Read picture k as a small grey picture.
    def load(k):
        # Let this inner function set the two outer values.
        nonlocal win, scale
        # Read it in grey.
        g = cv2.imread(rec.image_path(k), cv2.IMREAD_GRAYSCALE)
        # The file could not be read.
        if g is None:
            # Say so.
            return None
        # Shrink factor to make it `width` pixels wide.
        scale = width / g.shape[1]
        # Shrink it; smaller pictures are faster to compare.
        g = cv2.resize(g, (width, int(round(g.shape[0] * scale))), interpolation=cv2.INTER_AREA).astype(np.float32)
        # First picture only.
        if win is None:
            # A soft-edged window, so the picture's borders do not disturb the comparison.
            win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
        # The small grey picture.
        return g

    # One pair (picture k, picture k+1) at a time.
    for k in ks:
        # Picture k: reuse the one just read if it is the same, otherwise read it.
        a = last_g if last_k == k else load(k)
        # Picture k+1.
        b = load(k + 1)
        # Remember it for the next pair.
        last_k, last_g = k + 1, b
        # One of the pictures could not be read.
        if a is None or b is None:
            # Record "no shift" ...
            out_s.append(np.nan)
            # ... with no confidence.
            out_r.append(0.0)
            # Go on with the next pair.
            continue
        # Find how far b is shifted from a (dx, dy pixels) and how clear the match is (resp).
        (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
        # The shift's length, converted back to full-size pixels.
        out_s.append(float(np.hypot(dx, dy)) / scale)
        # The match quality.
        out_r.append(float(resp))
    # The shifts and the match qualities.
    return np.array(out_s), np.array(out_r)


# Which pairs of neighbouring pictures were taken close enough in time to compare.
def close_pairs(rec, max_gap=MAX_GAP_S):
    """Indices k where picture k and k+1 were taken no more than max_gap apart (all of them at 12 a second or more, about 9 in 10 at 8, 3 in 4 at 7, 4 in 10 at 6, almost none at 5 or less, none in an older adaptive recording)."""
    # Fewer than two pictures: no pairs at all.
    if rec.n_photos() < 2:
        # An empty list.
        return np.zeros(0, int)
    # The numbers k where the gap between picture k and k+1 is small enough.
    return np.nonzero(np.diff(np.asarray(rec.f_t, float)) <= max_gap)[0]


# Compare each row of a with the vector b: 1 = same shape, 0 = unrelated.
def _corr_rows(a, b):
    """Correlation of each row of a with the vector b (0 where a row is flat)."""
    # Take each row's average away.
    a = a - a.mean(1, keepdims=True)
    # Same for b.
    b = b - b.mean()
    # The usual correlation denominator.
    den = np.sqrt((a * a).sum(1) * (b * b).sum())
    # Correlation of every row with b (0 where a row is flat, to avoid dividing by zero).
    return np.where(den > 0, (a @ b) / np.where(den > 0, den, 1.0), 0.0)


# Estimate how much the answer would wander if the data were slightly different.
def _boot_range(turns, seen, cands, n_boot=BOOT_RESAMPLES, block=BOOT_BLOCK, pct=BOOT_PCT, seed=1):
    """The span of delays the answer moves over when the pairs are resampled in runs of `block` neighbours: (low, high) in seconds."""
    # How many pairs there are.
    n = turns.shape[1]
    # A repeatable random generator.
    rng = np.random.default_rng(seed)
    # The piece size cannot be larger than the data.
    block = max(1, min(block, n))
    # How many pieces are needed to cover all the pairs (rounded up).
    n_blocks = -(-n // block)
    # The best delay found in each resampling.
    best = np.zeros(n_boot)
    # Repeat many times.
    for r in range(n_boot):
        # Pick random starting points for the pieces.
        starts = rng.integers(0, n - block + 1, n_blocks)
        # The pairs those pieces cover, cut to the original length.
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        # The delay that matches best when only those pairs are used.
        best[r] = cands[int(np.argmax(_corr_rows(turns[:, idx], seen[idx])))]
    # The low and high ends of the answers.
    lo, hi = np.percentile(best, pct)
    # The range in seconds.
    return float(lo), float(hi)


# Find how late the camera pictures are, by matching the picture motion to the gyro.
def estimate_delay(rec, lo=-0.10, hi=0.40, step=0.002, max_pictures=600, progress=None, max_gap=MAX_GAP_S):
    """Returns dict(delay_s, peak, quality, pictures, note, range_s, width_s).
    delay_s is None when the recording does not turn enough to tell, or when too few pictures are close together (max_gap) to compare,
    as at a low picture rate or in an older adaptive recording.
    quality: correlation at the best delay (1 = the two curves are the same shape).
    range_s / width_s: how well the delay is pinned down.  The pairs of pictures are resampled (in runs, BOOT_RESAMPLES times) and the best
    delay found again each time; range_s is the 5th to 95th percentile of those, width_s its length.  A clean simulated recording gives a
    few ms, a hand-held real one much more.
    The pairs used are the (at most max_pictures) close pairs of neighbouring pictures where the gyro is busiest."""
    # Not enough gyro samples or pictures to try.
    if len(rec.imu_w) < 10 or rec.n_photos() < 12:
        # Say so.
        return dict(delay_s=None, peak=0.0, quality=0.0, pictures=0, note="needs pictures and gyro samples")
    # Pairs of pictures close enough in time.
    cand = close_pairs(rec, max_gap)
    # Too few close pairs (the picture rate was too low).
    if len(cand) < 10:
        # Say so, with advice on how to record.
        return dict(delay_s=None, peak=0.0, quality=0.0, pictures=int(len(cand)),
                    note=f"only {len(cand)} pairs of neighbouring pictures are less than {max_gap:g} s apart (a low picture rate, or an older adaptive recording): "
                         "record a short clip at 12 pictures a second or ALL PICTURES to measure the delay")
    # The sensor time of each candidate picture.
    ts_c = np.array([rec.photo_sensor_time(int(k)) for k in cand])
    # How fast the gyro says the rig was turning at each of them.
    sp_c = np.interp(ts_c, rec.imu_t, np.linalg.norm(rec.imu_w, axis=1))
    # Keep the pairs where the rig turned fastest (at most max_pictures), back in time order.
    ks = np.sort(cand[np.argsort(-sp_c)[:max_pictures]])
    # Measure how far the picture moved in each of those pairs.
    shift, resp = pair_shifts(rec, ks)
    # Keep the pairs that were measured clearly.
    ok = np.isfinite(shift) & (resp > 0.03)
    # Too few good pairs, or the pictures barely move.
    if ok.sum() < 10 or np.nanstd(shift[ok]) < 0.5:
        # Say so, with advice to turn the rig briskly.
        return dict(delay_s=None, peak=0.0, quality=0.0, pictures=int(ok.sum()),
                    note="the pictures hardly move (or have no texture to follow): turn the rig briskly while recording")
    # The camera's focal length in pixels.
    f = float(rec.K[0, 0])
    # Time of the first picture of each pair.
    t_a = np.array([rec.f_t[int(k)] for k in ks])                        # shift i is between picture ks[i] and ks[i]+1
    # Time of the second picture of each pair.
    t_b = np.array([rec.f_t[int(k) + 1] for k in ks])
    # Angle turned between the two pictures = pixel shift divided by focal length (small angles).
    sp_rate = shift / f * 1.0                                            # radians turned between the two pictures (small angles)
    # The delays to try, from lo to hi in small steps.
    cands = np.arange(lo, hi + 1e-9, step)
    # Five points in time between the two pictures.
    sub = np.linspace(0, 1, 5)
    # Table: for every delay tried, what the gyro says the rig turned in each pair.
    turns = np.zeros((len(cands), int(ok.sum())))            # what the gyro says the rig turned between two pictures, for each delay
    # Try each delay in turn.
    for n, d in enumerate(cands):
        # Exposure times if the pictures were d seconds late: five points between the two pictures.
        tt = (t_a[:, None] + (t_b - t_a)[:, None] * sub[None, :]) - d     # Pi time of the exposure, five points between the two pictures
        # Convert to the LiDAR's clock if the recording has a clock map.
        ts = rec.clock.to_sensor(tt) if rec.clock.mode == "sensor" else tt
        # the rotation vector between the two pictures: the mean rate over the interval times its length (gyro axes)
        # The gyro's turning rate at those times, averaged over the interval.
        w = np.stack([np.interp(ts.ravel(), rec.imu_t, rec.imu_w[:, c]).reshape(ts.shape) for c in range(3)], 2).mean(1)
        # Turn angle = rate times the time between the pictures.
        turns[n] = (np.linalg.norm(w, axis=1) * (t_b - t_a))[ok]
        # Report progress every 20 delays, if asked.
        if progress and n % 20 == 0:
            # Tell the caller how far along we are.
            progress(n, len(cands))
    # What the pictures say the rig turned.
    seen = sp_rate[ok]                                       # what the pictures say
    # How well each delay's gyro curve matches the pictures.
    sc = _corr_rows(turns, seen)
    # The best-matching delay.
    i = int(np.nanargmax(sc))
    # Its value in seconds.
    d = float(cands[i])
    # If the best delay is not at the edge...
    if 0 < i < len(cands) - 1:                                          # a parabola through the three points around the peak
        # ...take the match values on both sides of the peak...
        y0, y1, y2 = sc[i - 1], sc[i], sc[i + 1]
        # ...and fit a parabola through the three points...
        den = y0 - 2 * y1 + y2
        # ...which has a top only if it opens downwards.
        if den < 0:
            # Move the answer to the parabola's top, finer than the step size.
            d += float(0.5 * (y0 - y2) / den * step)
    # A warning if the best match is weak.
    note = "" if sc[i] > 0.8 else "the match is weak (correlation %.2f): check the result by eye" % sc[i]
    # How much the answer wanders (5th to 95th percentile).
    lo_d, hi_d = _boot_range(turns, seen, cands)
    # The delay, its match quality, how many pairs were used and the uncertainty range.
    return dict(delay_s=d, peak=float(sc[i]), quality=float(sc[i]), pictures=int(ok.sum()), note=note,
                curve=(cands, sc), range_s=(lo_d, hi_d), width_s=hi_d - lo_d)
