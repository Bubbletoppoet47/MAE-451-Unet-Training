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
import time  # measures how long the search took
from dataclasses import dataclass, field  # small record classes (Step, Result)

# numpy: statistics on the gyro
import numpy as np

# Moves LiDAR dots to a picture's moment; also scores how crisp the result is.
import rd_backfill as bfm
# Finds the camera delay.
import rd_delay
# Rotation helpers.
import rd_rot as rot

# How fast the rig must turn for the delay, mounting and turning point to be measurable.
MIN_TURN_DPS = 10.0         # the rig must turn at least this fast (90th percentile of the gyro) for delay, mounting and pivot to show
# The delay needs at least this many pairs of pictures that were taken close together.
MIN_CLOSE_PAIRS = 30        # the delay needs at least this many pairs of neighbouring pictures less than rd_delay.MAX_GAP_S apart
                            # (2 s at 15 a second; fewer at a low picture rate, almost none at 5 a second or less or in an old adaptive recording)
# Keep the current IMU mounting unless another one is better by more than 3 %.
KEEP_IF_WITHIN = 0.97       # axes: the current mounting is kept when its score is within 3 % of the best
# The best mounting must beat the second best by 10 % to count as "clear".
CLEAR_MARGIN = 1.10         # axes: the best beats the second best by this much to be called clear (below it: "close")
# A delay match this good (correlation) counts as clear.
CLEAR_DELAY_QUALITY = 0.8   # delay: correlation of the two curves
# ... and so must a narrow uncertainty range.
CLEAR_DELAY_WIDTH_S = 0.05  # delay: called clear only when resampling the pictures keeps the answer within this span (sim: 0.01, real: 0.16)
# A delay match worse than this is not used at all.
MIN_DELAY_QUALITY = 0.6     # below this the delay is not applied
# A mounting must make the picture at least 5 % crisper than no correction to be used.
MIN_AXES_GAIN = 1.05        # axes: the best mounting must make the stack this much crisper than not correcting at all
# Same for changing the turning point.
MIN_PIVOT_GAIN = 1.05       # the stack has to get this much crisper for the turning point to be changed
# Same for a forward speed, but 10 %.
MIN_SPEED_GAIN = 1.10       # ... and this much for a speed (the strongest claim of the four)
# The turning point and the speed are never called "clear": they are only proven on simulated recordings, where the true answers are
# known.  On three real hand-held recordings the turning point came out at 0.30, 0.42 and 0.58 m and the speed was found on one of them.
# A warning added to the turning point and speed results.
UNPROVEN = "Only proven on simulated recordings so far; on real ones it has varied from recording to recording."


# Raised when the user cancels the search.
class Cancelled(Exception):
    """Raised from the progress callback when the user presses Cancel."""


# The next class is a plain record.
@dataclass
# The outcome of one of the four steps.
class Step:
    # Which step: delay, axes, pivot or speed.
    name: str                 # delay | axes | pivot | speed
    # Whether the setting was changed (set), left as it was (kept) or not tried (skipped).
    status: str               # set | kept | skipped
    # How sure the answer is: clear, close or weak (empty if nothing was set).
    sure: str                 # clear | close | weak | "" (when nothing was set)
    # The sentence shown to the user.
    text: str


# The next class is a plain record too.
@dataclass
# The outcome of the whole search.
class Result:
    # The settings after the search.
    params: object
    # The four Step records.
    steps: list = field(default_factory=list)
    # How long the search took.
    seconds: float = 0.0

    # The sentences of all the steps.
    def lines(self):
        # One sentence per step.
        return [s.text for s in self.steps]

    # Find one step by name.
    def step(self, name):
        # The first step with that name.
        return next(s for s in self.steps if s.name == name)


# How fast the rig turns, in degrees per second.
def turn_rate_dps(rec, pct=90):
    """How fast the rig turns: this percentile of the gyro's rate, degrees per second; 0 when there is no IMU."""
    # Without enough gyro data...
    if len(rec.imu_w) < 10:
        # ...say it does not turn.
        return 0.0
    # The 90th percentile of the gyro's turning rate: the rig turns at least this fast 10 % of the time.
    return float(np.degrees(np.percentile(np.linalg.norm(rec.imu_w, axis=1), pct)))


# The typical time between two neighbouring pictures.
def median_gap_s(rec):
    """Median time between neighbouring pictures; None with fewer than two."""
    # Fewer than two pictures: no gap to measure.
    if rec.n_photos() < 2:
        # Say so.
        return None
    # The median of the gaps.
    return float(np.median(np.diff(np.asarray(rec.f_t, float))))


# How many pairs of neighbouring pictures were taken close enough together.
def close_pair_count(rec):
    """(pairs of neighbouring pictures close enough in time to compare, all pairs)."""
    # The close pairs, and all pairs.
    return int(len(rd_delay.close_pairs(rec))), max(rec.n_photos() - 1, 0)


# The IMU mounting in words, with a note if the orientation is reversed.
def _axes_text(p):
    # The words.
    return rot.axes_name(p.axes) + (", orientation reversed" if p.invert else "")


# Run the four steps in turn: delay, mounting, turning point, speed.
def auto_setup(bf, base, photos=None, progress=None, cancelled=None):
    """Runs the four steps on the recording behind `bf`, starting from the settings `base` (a Params).  Returns a Result whose params
    are `base` with whatever was found changed.  progress(done, total, text) is called now and then; cancelled() is asked now and then
    and raises Cancelled when it says yes (nothing is returned then: the caller keeps its own settings)."""
    # Start the clock.
    t_start = time.monotonic()
    # The recording being set up.
    rec = bf.rec
    # The settings, changed step by step.
    p = base
    # The outcome of each step.
    steps = []
    # The pictures used for scoring: those given, or four where the rig moves most.
    photos = list(photos) if photos else bfm.pick_moving_photos(rec, 4)
    # The four steps in order.
    names = ("delay", "axes", "pivot", "speed")
    # The message shown while each step runs.
    labels = {"delay": "Looking for the camera delay...", "axes": "Trying the ways the IMU can be mounted...",
              "pivot": "Looking for the turning point...", "speed": "Looking for the forward speed..."}

    # Make a progress function for step number i.
    def reporter(i):
        # Called now and then by a step.
        def f(a, b):
            # If the user pressed Cancel...
            if cancelled and cancelled():
                # ...stop everything.
                raise Cancelled()
            # Otherwise, if someone wants progress...
            if progress:
                # ...report how far along the whole search is (out of 1000).
                progress(int(1000 * (i + a / max(b, 1)) / len(names)), 1000, labels[names[i]])
        # Give back the progress function.
        return f

    # Stop at once if the user cancelled.
    def check():
        # The user pressed Cancel.
        if cancelled and cancelled():
            # Stop.
            raise Cancelled()

    # Is there enough gyro data?
    has_imu = len(rec.imu_w) >= 10
    # How fast the rig turns.
    turn = turn_rate_dps(rec)
    # Does it turn fast enough for the steps to work?
    turns = has_imu and turn >= MIN_TURN_DPS
    # The reason to show when it does not.
    why_not = ("there is no IMU in this recording" if not has_imu
               else f"the rig hardly turns here (90 % of the time it turns slower than {turn:.0f} deg/s; it needs {MIN_TURN_DPS:.0f})")

    # Run a step; if it fails, say so and keep the old setting.
    def guard(name, fn):
        """A step that fails says so and keeps what it had, instead of closing the program."""
        # Stop first if the user cancelled.
        check()
        # Run the step.
        try:
            # Its result.
            return fn()
        # Cancelling is passed up, not hidden.
        except Cancelled:
            # Pass it on.
            raise
        # Any other error...
        except Exception as e:      # noqa: BLE001
            # ...becomes a "skipped" step with the error in its text.
            return Step(name, "skipped", "", f"{name}: could not run ({type(e).__name__}: {e}). Kept what you had.")

    # Step 1: the camera delay.
    # ---- delay
    # Find the camera delay from the gyro and the picture motion.
    def do_delay():
        # The step may change the settings.
        nonlocal p
        # The current delay in milliseconds.
        cur = p.delay * 1000.0
        # The rig does not turn enough: keep the current delay.
        if not turns:
            # Say why.
            return Step("delay", "skipped", "", f"Delay: kept {cur:.0f} ms: {why_not}.")
        # How many picture pairs are close enough in time.
        n_close, n_pairs = close_pair_count(rec)
        # Too few: the picture rate was too low.
        if n_close < MIN_CLOSE_PAIRS:
            # The typical gap, for the message.
            gap = median_gap_s(rec)
            # The reason in words.
            g = ("too few pictures" if gap is None else
                 f"only {n_close} of {n_pairs} neighbouring pictures are less than {rd_delay.MAX_GAP_S:g} s apart "
                 f"(the typical gap is {gap:.2f} s: a low picture rate, or an older adaptive recording)")
            # Keep the current delay and say how to record next time.
            return Step("delay", "kept", "", f"Delay: kept {cur:.0f} ms: {g}. Measuring it needs pictures close together, "
                                              "so record a short clip at 12 pictures a second or ALL PICTURES to find it.")
        # Measure the delay.
        r = rd_delay.estimate_delay(rec, progress=reporter(0))
        # It could not be measured.
        if r["delay_s"] is None:
            # Keep the current delay and say why.
            return Step("delay", "kept", "", f"Delay: kept {cur:.0f} ms: {r['note']}.")
        # The match was too weak to trust.
        if r["quality"] < MIN_DELAY_QUALITY:
            # Keep the current delay.
            return Step("delay", "kept", "weak", f"Delay: kept {cur:.0f} ms. The match was too weak to use (correlation {r['quality']:.2f}, "
                                                 f"it needs {MIN_DELAY_QUALITY:.1f}).")
        # The range the answer wanders over.
        lo_s, hi_s = r["range_s"]
        # The current delay lies inside that range...
        if lo_s <= p.delay <= hi_s:
            # ...so this recording cannot tell it from the new one: leave it.
            return Step("delay", "kept", "", f"Delay: kept {cur:.0f} ms. This recording cannot tell delays from {lo_s * 1000:.0f} to "
                                             f"{hi_s * 1000:.0f} ms apart (best {r['delay_s'] * 1000:.0f} ms, correlation {r['quality']:.2f}) and "
                                             "yours is inside, so it is not moved.")
        # Use the measured delay.
        p = p.with_(delay=r["delay_s"])
        # Is the range narrow?
        sharp = (hi_s - lo_s) <= CLEAR_DELAY_WIDTH_S
        # Call it clear only if the match is good and the range narrow.
        sure = "clear" if (r["quality"] >= CLEAR_DELAY_QUALITY and sharp) else "weak"
        # The sentence for the user.
        txt = (f"Delay: set to {r['delay_s'] * 1000:.0f} ms (correlation {r['quality']:.2f}, {r['pictures']} pictures). "
               f"Resampling the pictures puts it anywhere from {lo_s * 1000:.0f} to {hi_s * 1000:.0f} ms.")
        # A weak answer gets some advice.
        if sure == "weak":
            # Say how to improve it.
            txt += " It is not pinned down well by this recording: a longer clip of brisk turning at 12 a second or more should narrow it."
        # The finished step.
        return Step("delay", "set", sure, txt)

    # Run step 1 and keep its outcome.
    steps.append(guard("delay", do_delay))

    # Step 2: how the IMU is mounted.
    # ---- axes
    # Try the possible IMU mountings and keep the one that makes the LiDAR picture crispest.
    def do_axes():
        # The step may change the settings.
        nonlocal p
        # Nothing to measure with: keep the mounting.
        if not turns or not photos:
            # Say why.
            return Step("axes", "skipped", "", f"IMU axes: kept {_axes_text(p)}: {why_not}.")
        # Score the mountings; the list comes back with the best first.
        best, rows = bfm.auto_axes(bf, p, photos, progress=reporter(1))
        # The best score.
        top = rows[0][0]
        # The second best score.
        second = rows[1][0] if len(rows) > 1 else 0.0
        # How much the best beats the second best.
        margin = top / max(second, 1e-9)
        # The score of the mounting that is set now.
        cur = next((r[0] for r in rows if np.allclose(r[1], p.axes) and r[2] == p.invert), None)
        # The score with no correction at all.
        raw = float(np.mean([bfm.crispness(rec, bf.compensate(k, p, False).pts) for k in photos]))
        # The current mounting is nearly as good as the best: keep it.
        if cur is not None and cur >= KEEP_IF_WITHIN * top:
            # Say so.
            return Step("axes", "kept", "", f"IMU axes: kept {_axes_text(p)}: no other mounting is better by more than "
                                            f"{100 * (1 - KEEP_IF_WITHIN):.0f} %.")
        # Even the best barely beats no correction: it could be noise.
        if raw > 0 and top < MIN_AXES_GAIN * raw:
            # Keep the mounting and say so.
            return Step("axes", "kept", "", f"IMU axes: kept {_axes_text(p)}. The best mounting ({_axes_text(best)}) makes the stack only "
                                            f"{top / raw:.2f} times as crisp as not correcting, which cannot be told from noise (it needs "
                                            f"{MIN_AXES_GAIN:.2f}).")
        # Use the best mounting.
        p = p.with_(axes=best.axes, invert=best.invert)
        # Clear only if it beats the runner-up by a good margin.
        sure = "clear" if margin >= CLEAR_MARGIN else "close"
        # The sentence for the user.
        txt = (f"IMU axes: set to {_axes_text(p)}. It beats the next best by {100 * (margin - 1):.0f} %"
               + (f", and the correction makes the stack {top / raw:.2f} times as crisp as uncorrected." if raw > 0 else "."))
        # The finished step, with advice if it was close.
        return Step("axes", "set", sure, txt + ("" if sure == "clear" else " That is close: the rig has to turn about more than one axis "
                                                                              "to tell them apart. Check the wall picture by eye."))

    # Run step 2 and keep its outcome.
    steps.append(guard("axes", do_axes))

    # Step 3: the point behind the camera that the rig turns about.
    # ---- pivot
    # Try distances from 0 to 1.5 m and keep the one that makes the picture crispest.
    def do_pivot():
        # The step may change the settings.
        nonlocal p
        # Nothing to measure with: keep the turning point.
        if not turns or not photos:
            # Say why.
            return Step("pivot", "skipped", "", f"Turning point: kept {p.pivot_back:.2f} m: {why_not}.")
        # Search for the best value; gain says how much crisper it is than the current one.
        v, _rows, gain = bfm.tune(bf, photos, p, "pivot_back", 0.0, 1.5, 0.1, 0.02, progress=reporter(2))
        # Not enough better: keep the current point.
        if gain < MIN_PIVOT_GAIN:
            # Say so.
            return Step("pivot", "kept", "", f"Turning point: kept {p.pivot_back:.2f} m behind the camera: no other point makes the stack "
                                             f"{100 * (MIN_PIVOT_GAIN - 1):.0f} % crisper.")
        # Use the best value.
        p = bfm.set_field(p, "pivot_back", v)
        # The finished step; never called "clear" because it is only proven on simulations.
        return Step("pivot", "set", "close",
                    f"Turning point: set to {v:.2f} m behind the camera (the stack is {gain:.2f} times as crisp as before). "
                    f"{UNPROVEN} Check the wall picture by eye.")

    # Run step 3 and keep its outcome.
    steps.append(guard("pivot", do_pivot))

    # Step 4: the forward speed.
    # ---- speed
    # Try forward speeds from -3 to 6 m/s and keep the one that makes the picture crispest.
    def do_speed():
        # The step may change the settings.
        nonlocal p
        # Nothing to measure with: keep the speed.
        if not has_imu or not photos:
            # Say why.
            return Step("speed", "skipped", "", f"Forward speed: kept {p.velocity[2]:.1f} m/s: there is no IMU in this recording.")
        # Search for the best speed.
        v, _rows, gain = bfm.tune(bf, photos, p, "vz", -3.0, 6.0, 0.5, 0.1, progress=reporter(3))
        # Not enough better: keep the current speed.
        if gain < MIN_SPEED_GAIN:
            # Say so.
            return Step("speed", "kept", "", f"Forward speed: kept {p.velocity[2]:.1f} m/s: no speed makes the stack "
                                             f"{100 * (MIN_SPEED_GAIN - 1):.0f} % crisper.")
        # Use the best speed.
        p = bfm.set_field(p, "vz", v)
        # The finished step; never called "clear", like the turning point.
        return Step("speed", "set", "close",
                    f"Forward speed: set to {v:.1f} m/s (the stack is {gain:.2f} times as crisp as before). "
                    f"{UNPROVEN} Check the wall picture by eye.")

    # Run step 4 and keep its outcome.
    steps.append(guard("speed", do_speed))
    # Tell the caller we are done.
    if progress:
        # 100 per cent.
        progress(1000, 1000, "Done")
    # The final settings, the four steps and the time taken.
    return Result(p, steps, time.monotonic() - t_start)
