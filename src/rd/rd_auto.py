"""
rd_auto.py - sets the scrubber's settings from the recording itself, the way the Find buttons do by hand, one after the other:

    delay    how late the camera's pictures are      (gyro against how fast the pictures move: needs pictures about 0.1 s apart)
    axes     how the IMU is mounted                  (the one that makes the stacked LiDAR crispest)
    pivot    the point behind the camera it turns about (crispness again)
    speed    the forward speed                        (crispness again)

Nothing is applied just because it was the best of a bad lot.  Each step has a bar to clear, and when it does not clear it the setting
you already have is kept and the report says why.  That matters because most of these are properties of the rig (the mounting, the
camera's delay), not of one recording: a value found on a good recording stays right for a recording that cannot measure it, such as
one whose pictures are too far apart for the delay (a low picture rate).

No Qt in here, so it can be tested against the simulated recordings, where the true answers are known.
"""
import time
from dataclasses import dataclass, field

import numpy as np

import rd_backfill as bfm
import rd_delay
import rd_rot as rot

MIN_TURN_DPS = 10.0         # the rig must turn at least this fast (90th percentile of the gyro) for delay, mounting and pivot to show
MIN_CLOSE_PAIRS = 30        # the delay needs at least this many pairs of neighbouring pictures less than rd_delay.MAX_GAP_S apart
                            # (2 s at 15 a second; fewer at a low picture rate, almost none at 5 a second or less or in an old adaptive recording)
KEEP_IF_WITHIN = 0.97       # axes: the current mounting is kept when its score is within 3 % of the best
CLEAR_MARGIN = 1.10         # axes: the best beats the second best by this much to be called clear (below it: "close")
CLEAR_DELAY_QUALITY = 0.8   # delay: correlation of the two curves
CLEAR_DELAY_WIDTH_S = 0.05  # delay: called clear only when resampling the pictures keeps the answer within this span (sim: 0.01, real: 0.16)
MIN_DELAY_QUALITY = 0.6     # below this the delay is not applied
MIN_AXES_GAIN = 1.05        # axes: the best mounting must make the stack this much crisper than not correcting at all
MIN_PIVOT_GAIN = 1.05       # the stack has to get this much crisper for the turning point to be changed
MIN_SPEED_GAIN = 1.10       # ... and this much for a speed (the strongest claim of the four)
# The turning point and the speed are never called "clear": they are only proven on simulated recordings, where the true answers are
# known.  On three real hand-held recordings the turning point came out at 0.30, 0.42 and 0.58 m and the speed was found on one of them.
UNPROVEN = "Only proven on simulated recordings so far; on real ones it has varied from recording to recording."


class Cancelled(Exception):
    """Raised from the progress callback when the user presses Cancel."""


@dataclass
class Step:
    name: str                 # delay | axes | pivot | speed
    status: str               # set | kept | skipped
    sure: str                 # clear | close | weak | "" (when nothing was set)
    text: str


@dataclass
class Result:
    params: object
    steps: list = field(default_factory=list)
    seconds: float = 0.0

    def lines(self):
        return [s.text for s in self.steps]

    def step(self, name):
        return next(s for s in self.steps if s.name == name)


def turn_rate_dps(rec, pct=90):
    """How fast the rig turns: this percentile of the gyro's rate, degrees per second; 0 when there is no IMU."""
    if len(rec.imu_w) < 10:
        return 0.0
    return float(np.degrees(np.percentile(np.linalg.norm(rec.imu_w, axis=1), pct)))


def median_gap_s(rec):
    """Median time between neighbouring pictures; None with fewer than two."""
    if rec.n_photos() < 2:
        return None
    return float(np.median(np.diff(np.asarray(rec.f_t, float))))


def close_pair_count(rec):
    """(pairs of neighbouring pictures close enough in time to compare, all pairs)."""
    return int(len(rd_delay.close_pairs(rec))), max(rec.n_photos() - 1, 0)


def _axes_text(p):
    return rot.axes_name(p.axes) + (", orientation reversed" if p.invert else "")


def auto_setup(bf, base, photos=None, progress=None, cancelled=None):
    """Runs the four steps on the recording behind `bf`, starting from the settings `base` (a Params).  Returns a Result whose params
    are `base` with whatever was found changed.  progress(done, total, text) is called now and then; cancelled() is asked now and then
    and raises Cancelled when it says yes (nothing is returned then: the caller keeps its own settings)."""
    t_start = time.monotonic()
    rec = bf.rec
    p = base
    steps = []
    photos = list(photos) if photos else bfm.pick_moving_photos(rec, 4)
    names = ("delay", "axes", "pivot", "speed")
    labels = {"delay": "Looking for the camera delay...", "axes": "Trying the ways the IMU can be mounted...",
              "pivot": "Looking for the turning point...", "speed": "Looking for the forward speed..."}

    def reporter(i):
        def f(a, b):
            if cancelled and cancelled():
                raise Cancelled()
            if progress:
                progress(int(1000 * (i + a / max(b, 1)) / len(names)), 1000, labels[names[i]])
        return f

    def check():
        if cancelled and cancelled():
            raise Cancelled()

    has_imu = len(rec.imu_w) >= 10
    turn = turn_rate_dps(rec)
    turns = has_imu and turn >= MIN_TURN_DPS
    why_not = ("there is no IMU in this recording" if not has_imu
               else f"the rig hardly turns here (90 % of the time it turns slower than {turn:.0f} deg/s; it needs {MIN_TURN_DPS:.0f})")

    def guard(name, fn):
        """A step that fails says so and keeps what it had, instead of closing the program."""
        check()
        try:
            return fn()
        except Cancelled:
            raise
        except Exception as e:      # noqa: BLE001
            return Step(name, "skipped", "", f"{name}: could not run ({type(e).__name__}: {e}). Kept what you had.")

    # ---- delay
    def do_delay():
        nonlocal p
        cur = p.delay * 1000.0
        if not turns:
            return Step("delay", "skipped", "", f"Delay: kept {cur:.0f} ms: {why_not}.")
        n_close, n_pairs = close_pair_count(rec)
        if n_close < MIN_CLOSE_PAIRS:
            gap = median_gap_s(rec)
            g = ("too few pictures" if gap is None else
                 f"only {n_close} of {n_pairs} neighbouring pictures are less than {rd_delay.MAX_GAP_S:g} s apart "
                 f"(the typical gap is {gap:.2f} s: a low picture rate, or an older adaptive recording)")
            return Step("delay", "kept", "", f"Delay: kept {cur:.0f} ms: {g}. Measuring it needs pictures close together, "
                                              "so record a short clip at 12 pictures a second or ALL PICTURES to find it.")
        r = rd_delay.estimate_delay(rec, progress=reporter(0))
        if r["delay_s"] is None:
            return Step("delay", "kept", "", f"Delay: kept {cur:.0f} ms: {r['note']}.")
        if r["quality"] < MIN_DELAY_QUALITY:
            return Step("delay", "kept", "weak", f"Delay: kept {cur:.0f} ms. The match was too weak to use (correlation {r['quality']:.2f}, "
                                                 f"it needs {MIN_DELAY_QUALITY:.1f}).")
        lo_s, hi_s = r["range_s"]
        if lo_s <= p.delay <= hi_s:
            return Step("delay", "kept", "", f"Delay: kept {cur:.0f} ms. This recording cannot tell delays from {lo_s * 1000:.0f} to "
                                             f"{hi_s * 1000:.0f} ms apart (best {r['delay_s'] * 1000:.0f} ms, correlation {r['quality']:.2f}) and "
                                             "yours is inside, so it is not moved.")
        p = p.with_(delay=r["delay_s"])
        sharp = (hi_s - lo_s) <= CLEAR_DELAY_WIDTH_S
        sure = "clear" if (r["quality"] >= CLEAR_DELAY_QUALITY and sharp) else "weak"
        txt = (f"Delay: set to {r['delay_s'] * 1000:.0f} ms (correlation {r['quality']:.2f}, {r['pictures']} pictures). "
               f"Resampling the pictures puts it anywhere from {lo_s * 1000:.0f} to {hi_s * 1000:.0f} ms.")
        if sure == "weak":
            txt += " It is not pinned down well by this recording: a longer clip of brisk turning at 12 a second or more should narrow it."
        return Step("delay", "set", sure, txt)

    steps.append(guard("delay", do_delay))

    # ---- axes
    def do_axes():
        nonlocal p
        if not turns or not photos:
            return Step("axes", "skipped", "", f"IMU axes: kept {_axes_text(p)}: {why_not}.")
        best, rows = bfm.auto_axes(bf, p, photos, progress=reporter(1))
        top = rows[0][0]
        second = rows[1][0] if len(rows) > 1 else 0.0
        margin = top / max(second, 1e-9)
        cur = next((r[0] for r in rows if np.allclose(r[1], p.axes) and r[2] == p.invert), None)
        raw = float(np.mean([bfm.crispness(rec, bf.compensate(k, p, False).pts) for k in photos]))
        if cur is not None and cur >= KEEP_IF_WITHIN * top:
            return Step("axes", "kept", "", f"IMU axes: kept {_axes_text(p)}: no other mounting is better by more than "
                                            f"{100 * (1 - KEEP_IF_WITHIN):.0f} %.")
        if raw > 0 and top < MIN_AXES_GAIN * raw:
            return Step("axes", "kept", "", f"IMU axes: kept {_axes_text(p)}. The best mounting ({_axes_text(best)}) makes the stack only "
                                            f"{top / raw:.2f} times as crisp as not correcting, which cannot be told from noise (it needs "
                                            f"{MIN_AXES_GAIN:.2f}).")
        p = p.with_(axes=best.axes, invert=best.invert)
        sure = "clear" if margin >= CLEAR_MARGIN else "close"
        txt = (f"IMU axes: set to {_axes_text(p)}. It beats the next best by {100 * (margin - 1):.0f} %"
               + (f", and the correction makes the stack {top / raw:.2f} times as crisp as uncorrected." if raw > 0 else "."))
        return Step("axes", "set", sure, txt + ("" if sure == "clear" else " That is close: the rig has to turn about more than one axis "
                                                                              "to tell them apart. Check the wall picture by eye."))

    steps.append(guard("axes", do_axes))

    # ---- pivot
    def do_pivot():
        nonlocal p
        if not turns or not photos:
            return Step("pivot", "skipped", "", f"Turning point: kept {p.pivot_back:.2f} m: {why_not}.")
        v, _rows, gain = bfm.tune(bf, photos, p, "pivot_back", 0.0, 1.5, 0.1, 0.02, progress=reporter(2))
        if gain < MIN_PIVOT_GAIN:
            return Step("pivot", "kept", "", f"Turning point: kept {p.pivot_back:.2f} m behind the camera: no other point makes the stack "
                                             f"{100 * (MIN_PIVOT_GAIN - 1):.0f} % crisper.")
        p = bfm.set_field(p, "pivot_back", v)
        return Step("pivot", "set", "close",
                    f"Turning point: set to {v:.2f} m behind the camera (the stack is {gain:.2f} times as crisp as before). "
                    f"{UNPROVEN} Check the wall picture by eye.")

    steps.append(guard("pivot", do_pivot))

    # ---- speed
    def do_speed():
        nonlocal p
        if not has_imu or not photos:
            return Step("speed", "skipped", "", f"Forward speed: kept {p.velocity[2]:.1f} m/s: there is no IMU in this recording.")
        v, _rows, gain = bfm.tune(bf, photos, p, "vz", -3.0, 6.0, 0.5, 0.1, progress=reporter(3))
        if gain < MIN_SPEED_GAIN:
            return Step("speed", "kept", "", f"Forward speed: kept {p.velocity[2]:.1f} m/s: no speed makes the stack "
                                             f"{100 * (MIN_SPEED_GAIN - 1):.0f} % crisper.")
        p = bfm.set_field(p, "vz", v)
        return Step("speed", "set", "close",
                    f"Forward speed: set to {v:.1f} m/s (the stack is {gain:.2f} times as crisp as before). "
                    f"{UNPROVEN} Check the wall picture by eye.")

    steps.append(guard("speed", do_speed))
    if progress:
        progress(1000, 1000, "Done")
    return Result(p, steps, time.monotonic() - t_start)
