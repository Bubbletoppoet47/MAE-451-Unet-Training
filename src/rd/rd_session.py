"""
rd_session.py - opens a raw R&D recording: pictures, LiDAR points per packet, IMU samples, the calibration, and the clock that ties the
L2's own time to the Pi's.

Two clocks are involved.  The L2 stamps every packet with ITS time; the Pi writes down when each packet ARRIVED and when each
picture ARRIVED, on the Pi's clock.  The L2 clock and the Pi clock differ by an unknown amount that drifts a little, and every
packet is late by a different amount (the network, the Pi being busy), never early.  So the smallest "arrival minus stamp" over a
short stretch is the best estimate of the real offset, and a line through those smallest values follows the drift.  That gives
the map from a picture's Pi time to L2 time; points and IMU are then compared with each other in L2 time (no network jitter).

If the L2's packets carry no usable time (all zero, going backwards), the packet counter is used instead: the packets leave the L2
evenly, so arrival time against counter is a line, and the line is the smoothed arrival time.  That is less exact (the LiDAR and the
IMU are then each smoothed on their own), and the report says which was used.
"""
import os  # file paths

# numpy: arrays and fitting
import numpy as np

# The recording's file layout and the packet log reader.
import rd_format as fmt
# Decodes the LiDAR and IMU packets.
import rd_lidar as ll
# Rotation helpers.
import rd_rot as rot

# How many packets make one block when looking for the smallest lateness.
BLOCK = 200            # packets per block for the lower envelope (about a second of LiDAR)


# Fit a straight line that runs along the bottom of the points (the smallest values).
def fit_envelope(x, y, block=BLOCK):
    """Line y = a + b*(x - x[0]) under the points: the smallest y of each block of samples, then a least-squares line through those."""
    # The x values as numbers.
    x = np.asarray(x, float)
    # The y values as numbers.
    y = np.asarray(y, float)
    # How many points.
    n = len(x)
    # The starting x; the line is measured from here.
    x0 = x[0]
    # How many whole blocks there are.
    nb = n // block
    # Too few blocks for a line...
    if nb < 3:
        # ...so use the smallest y as a flat line.
        return float(np.min(y)), 0.0, float(x0)
    # The lowest point of each block.
    xs, ys = [], []
    # Go through the blocks (the last one takes any leftover points).
    for i in range(nb):
        # The points of this block.
        sl = slice(i * block, (i + 1) * block if i < nb - 1 else n)
        # The lowest point in the block.
        j = int(np.argmin(y[sl])) + sl.start
        # Its x (measured from the start)...
        xs.append(x[j] - x0)
        # ...and its y.
        ys.append(y[j])
    # A least-squares line through those lowest points: slope b, offset a.
    b, a = np.polyfit(xs, ys, 1)
    # Offset, slope and starting x.
    return float(a), float(b), float(x0)


# A jump in the Pi's clock bigger than this counts as the clock being set.
STEP_MIN_S = 1.0       # a jump in the Pi clock bigger than this (beyond the usual gap between packets) is treated as the clock being set


# Find places where the Pi's clock jumped.
def find_steps(t, seq=None, min_step=STEP_MIN_S):
    """Jumps of the Pi clock inside one stream of time stamps taken in order.  Returns [(i, size_s)]: size_s is how much extra time passed
    between sample i-1 and sample i (negative when the clock went back).  With `seq` (the L2's packet counter) a jump only counts when
    the counter says no packets were missed across it: a real stall loses packets, a clock being set does not."""
    # The times as numbers.
    t = np.asarray(t, float)
    # Too few to judge.
    if len(t) < 3:
        # No jumps.
        return []
    # The time between neighbours.
    d = np.diff(t)
    # The usual gap.
    typ = float(np.median(d))
    # The jumps found.
    out = []
    # Every gap that differs a lot from the usual one.
    for i in np.nonzero(np.abs(d - typ) > min_step)[0]:
        # If the packet counter is available...
        if seq is not None:
            # ...how many counts passed across the gap.
            ds = int(seq[i + 1]) - int(seq[i])
            # A real stall loses packets; a clock being set does not.
            if not (0 < ds <= 100):
                # So skip jumps where many packets are missing.
                continue
        # Record where it happened and how big it was.
        out.append((int(i) + 1, float(d[i] - typ)))
    # The list of jumps.
    return out


# Take the clock jumps out of a list of times.
def remove_steps(t, steps):
    """t with each step taken out (everything from index i on moves by -size)."""
    # A copy of the times.
    t = np.array(t, float)
    # For each jump...
    for i, size in steps:
        # ...move everything after it back by the jump's size.
        t[i:] -= size
    # The corrected times.
    return t


# The conversion between the LiDAR's clock and the Pi's clock.
class ClockMap:
    """pi = sensor + a + b*(sensor - ref).  mode 'sensor': the L2's stamps are used; 'arrival': smoothed arrival time is used."""

    # Store the offset a, the drift b, the reference time, the mode and a note.
    def __init__(self, a=0.0, b=0.0, ref=0.0, mode="sensor", note=""):
        # The numbers that define the conversion.
        self.a, self.b, self.ref, self.mode, self.note = a, b, ref, mode, note

    # LiDAR time to Pi time.
    def to_pi(self, s):
        # The times as numbers.
        s = np.asarray(s, float)
        # Add the offset and the drift.
        return s + self.a + self.b * (s - self.ref)

    # Pi time to LiDAR time (the reverse).
    def to_sensor(self, p):
        # The times as numbers.
        p = np.asarray(p, float)
        # Undo the offset and the drift.
        return (p - self.a + self.b * self.ref) / (1.0 + self.b)


# Check whether the LiDAR's own time stamps can be trusted.
def stamps_usable(t_sensor, t_recv):
    """(True, '') when the L2's time stamps can be trusted, else (False, why)."""
    # Too few packets to tell.
    if len(t_sensor) < 20:
        # Say why not.
        return False, "too few packets to judge the L2's time stamps"
    # Some stamps are not real numbers.
    if not np.all(np.isfinite(t_sensor)):
        # Say why not.
        return False, "the L2's time stamps are not numbers"
    # All stamps are equal: the packets carry no time.
    if np.ptp(t_sensor) <= 0:
        # Say why not.
        return False, "the L2's packets carry no time (all stamps equal)"
    # More than 1 % of the stamps go backwards.
    if np.mean(np.diff(t_sensor) < 0) > 0.01:
        # Say why not.
        return False, "the L2's time stamps go backwards"
    # How much time the stamps cover...
    span_s = t_sensor[-1] - t_sensor[0]
    # ...and how much the Pi's clock says passed.
    span_r = t_recv[-1] - t_recv[0]
    # The two should agree within 5 %.
    if span_r <= 0 or abs(span_s / span_r - 1.0) > 0.05:
        # They do not: say by how much.
        return False, f"the L2's time runs at {span_s / max(span_r, 1e-9):.2f} times the speed of the Pi's clock"
    # The stamps can be trusted.
    return True, ""


# How fast the LiDAR's clock runs compared with the Pi's.
def stamp_rate(t_sensor, t_recv):
    """How fast the L2's stamps run compared with the Pi's clock (stamp seconds per real second), when they are steady enough to say, else None."""
    # The stamps as numbers.
    t_sensor = np.asarray(t_sensor, float)
    # The arrival times as numbers.
    t_recv = np.asarray(t_recv, float)
    # Too few packets, not real numbers, or no time passing.
    if len(t_sensor) < 50 or not np.all(np.isfinite(t_sensor)) or np.ptp(t_sensor) <= 0 or np.ptp(t_recv) <= 0:
        # Cannot say.
        return None
    # Stamps go backwards too often.
    if np.mean(np.diff(t_sensor) < 0) > 0.01:
        # Cannot say.
        return None
    # The stamps and arrivals must follow each other closely.
    if np.corrcoef(t_sensor, t_recv)[0, 1] < 0.999:
        # Cannot say.
        return None
    # The ratio of the two time spans.
    r = float(np.ptp(t_sensor) / np.ptp(t_recv))
    # Give it only if it is believable (between 0.2 and 5).
    return r if 0.2 < r < 5.0 else None


# Replace the jittery arrival times with a smooth line against the packet counter.
def smooth_arrival(seq, t_recv):
    """Packets leave the L2 evenly, so arrival time is a line in the packet counter, plus lateness.  Returns that line at every packet."""
    # The packet counters as numbers.
    seq = np.asarray(seq, float)
    # the counter may restart or wrap: only the increasing run is a line, so unwrap resets by carrying on from the last value
    # The counter step from packet to packet.
    steps = np.diff(seq)
    # A restart or wrap counts as one step.
    steps = np.where(steps <= 0, 1.0, steps)
    # A counter that only ever goes up.
    c = np.concatenate([[0.0], np.cumsum(steps)])
    # A line along the bottom of the arrival times (packets are late, never early).
    a, b, x0 = fit_envelope(c, t_recv)
    # If that gave a flat line...
    if b == 0.0 and len(c) > 1:
        # ...use the overall slope instead...
        b = (t_recv[-1] - t_recv[0]) / max(c[-1], 1.0)
        # ...and put the line under the earliest arrivals.
        a = float(np.min(t_recv - b * c))
        # The smooth times.
        return a + b * c
    # The smooth arrival time of every packet.
    return a + b * (c - x0)


# Everything in one raw recording: pictures, LiDAR points, IMU, calibration and the clock.
class Recording:
    """Everything in one raw recording.  Build it with Recording.load(folder)."""

    # Make the next function a plain function of the class.
    @staticmethod
    # Open a recording from its folder.
    def load(folder, clock="auto", progress=None):
        # An empty recording object.
        rec = Recording()
        # Remember where it is.
        rec.folder = folder
        # Read all the files.
        rec._load(clock, progress or (lambda *a: None))
        # The finished recording.
        return rec

    # ---- loading
    # Read every file of the recording.
    def _load(self, clock, progress):
        # The recording's folder.
        folder = self.folder
        # The settings file.
        self.meta = fmt.read_meta(folder)
        # Picture width and height.
        self.size = tuple(self.meta["image_size"])
        # The camera matrix.
        self.K = np.array(self.meta["camera_matrix"], float)
        # The lens distortion numbers.
        self.dist = np.array(self.meta.get("distortion", [0, 0, 0, 0, 0]), float)
        # The rotation from the LiDAR's axes to the camera's.
        self.R_cl = np.array(self.meta["R_camera_from_lidar"], float)
        # The shift from the LiDAR to the camera (metres).
        self.t_cl = np.array(self.meta["t_camera_from_lidar_m"], float)
        # The recording's name.
        self.name = os.path.basename(os.path.normpath(folder))
        # Notes to show the user about what was found.
        self.notes = []

        # The list of pictures.
        rows = fmt.read_frames_csv(os.path.join(folder, fmt.FRAMES_CSV))
        # Keep the pictures whose file exists.
        rows = [r for r in rows if os.path.exists(os.path.join(folder, r[2]))]
        # Picture numbers.
        self.f_idx = np.array([r[0] for r in rows], int)
        # Picture arrival times (Pi clock).
        self.f_t = np.array([r[1] for r in rows], float)
        # Picture file names.
        self.f_file = [r[2] for r in rows]

        # Size of the packet log.
        size = os.path.getsize(os.path.join(folder, fmt.UDP_FILE))
        # Lists for the LiDAR packets: arrival time, counter, time stamp, number of points.
        pk_recv, pk_seq, pk_stamp, pk_n = [], [], [], []
        # Lists for the points: positions, brightness, time within the packet.
        xyz, inten, dts = [], [], []
        # Lists for the IMU packets: arrival, counter, stamp, orientation, turning rate, acceleration.
        im_recv, im_seq, im_stamp, im_q, im_w, im_a = [], [], [], [], [], []
        # Packets that are neither points nor IMU.
        other = 0
        # Packets that could not be decoded.
        bad = 0
        # Packets read so far.
        seen = 0
        # Read every packet in the log, in arrival order.
        for t, data in fmt.read_udp_log(os.path.join(folder, fmt.UDP_FILE)):
            # What kind of packet is it?
            info = fmt.peek(data)
            # Not a LiDAR packet at all.
            if info is None:
                # Count it...
                bad += 1
                # ...and go on.
                continue
            # A packet of points.
            if info[0] == fmt.TYPE_POINT:
                # Decode it.
                d = ll.parse_point_packet(data)
                # Damaged or incomplete.
                if d is None:
                    # Count it...
                    bad += 1
                    # ...and go on.
                    continue
                # Keep its arrival time...
                pk_recv.append(t)
                # ...its counter...
                pk_seq.append(d["seq"])
                # ...its time stamp...
                pk_stamp.append(d["stamp"])
                # ...how many points it holds...
                pk_n.append(len(d["pts"]))
                # ...the points' positions...
                xyz.append(d["pts"][:, :3])
                # ...their brightness...
                inten.append(d["pts"][:, 3].astype(np.uint8))
                # ...and the time of each point within the packet.
                dts.append(d["dt"])
            # An IMU packet.
            elif info[0] == fmt.TYPE_IMU:
                # Decode it.
                d = ll.parse_imu_packet(data)
                # Damaged or incomplete.
                if d is None:
                    # Count it...
                    bad += 1
                    # ...and go on.
                    continue
                # Keep its arrival time...
                im_recv.append(t)
                # ...its counter...
                im_seq.append(d["seq"])
                # ...its time stamp...
                im_stamp.append(d["stamp"])
                # ...its orientation...
                im_q.append(d["q"])
                # ...its turning rates...
                im_w.append(d["w"])
                # ...and its accelerations.
                im_a.append(d["a"])
            # Some other kind of packet.
            else:
                # Just count it.
                other += 1
            # Count the packet.
            seen += 1
            # Every 5000 packets...
            if seen % 5000 == 0:
                # ...tell the caller how far along we are.
                progress(seen, 0, "Reading the LiDAR packets")
        # Keep the two counts for the report.
        self.n_other, self.n_bad = other, bad
        # Turn the lists into arrays: arrival times of the LiDAR packets.
        self.pk_recv = np.array(pk_recv, float)
        # Their counters.
        self.pk_seq = np.array(pk_seq, np.int64)
        # Their time stamps.
        self.pk_stamp = np.array(pk_stamp, float)
        # Where each packet's points start in the big list of points.
        self.pk_off = np.concatenate([[0], np.cumsum(pk_n)]).astype(np.int64)
        # All the points of the recording, one after the other.
        self.pts = np.concatenate(xyz).astype(np.float32) if xyz else np.zeros((0, 3), np.float32)
        # Their brightness.
        self.pts_i = np.concatenate(inten) if inten else np.zeros(0, np.uint8)
        # The time of each point within its packet, as recorded.
        self._pt_dt_raw = np.concatenate(dts).astype(np.float32) if dts else np.zeros(0, np.float32)
        # A working copy that may be rescaled later.
        self.pt_dt = self._pt_dt_raw.copy()
        # The IMU arrays: arrival times...
        self.imu_recv = np.array(im_recv, float)
        # ...counters...
        self.imu_seq = np.array(im_seq, np.int64)
        # ...time stamps...
        self.imu_stamp = np.array(im_stamp, float)
        # ...orientations (one quaternion per sample)...
        self.imu_q = np.array(im_q, float).reshape(-1, 4)
        # ...turning rates...
        self.imu_w = np.array(im_w, float).reshape(-1, 3)
        # ...and accelerations.
        self.imu_a = np.array(im_a, float).reshape(-1, 3)
        # With fewer than two LiDAR packets there is nothing to work with.
        if len(self.pk_recv) < 2:
            # Say so.
            raise ValueError("this recording has no LiDAR packets")

        # Take out any jump of the Pi's clock.
        self._remove_clock_steps()
        # Work out how the two clocks relate.
        self._set_clock(clock)
        # Remember the size of the packet log.
        self.udp_bytes = size
        # Numbers about the recording, for display.
        self.report = self._make_report()

    # If the Pi's clock was set during the recording, take that jump out of every time.
    def _remove_clock_steps(self):
        """The Pi has no battery clock: after a restart its time can be set (by the network) in the middle of a recording, and every Pi time
        stamp after that is hours or minutes off from those before.  The packet streams show it (the L2's packet counter carries on without a
        gap while the arrival time jumps); the same jump is then taken out of the other streams.  The files are not changed."""
        # The jumps found.
        self.clock_steps = []
        # Jumps seen in the LiDAR packets.
        steps_p = find_steps(self.pk_recv, self.pk_seq)
        # Jumps seen in the IMU packets.
        steps_i = find_steps(self.imu_recv, self.imu_seq) if len(self.imu_recv) else []
        # None: nothing to do.
        if not steps_p and not steps_i:
            # Done.
            return
        # Keep the picture times as recorded.
        raw_f = self.f_t.copy()
        # Pictures can only be corrected where a packet jump of the same size confirms it.
        # packets: each stream with its own steps; pictures: the picture jump that matches (within a second) one of the packet jumps
        # The sizes of the jumps the packets showed.
        known = [sz for _i, sz in steps_p + steps_i]
        # The packets arrive hundreds of times a second, so they give the jump's size more exactly than one gap between pictures.
        # the size comes from the packets (hundreds of them per second: good to a millisecond or two), not from the one picture gap
        # The picture jumps that match a packet jump (within a second), each given the packets' size.
        steps_f = [(i, min(known, key=lambda k: abs(k - sz))) for i, sz in find_steps(self.f_t) if any(abs(sz - k) < 1.0 for k in known)]
        # Correct the LiDAR arrival times.
        self.pk_recv = remove_steps(self.pk_recv, steps_p)
        # If the IMU had jumps...
        if steps_i:
            # ...correct its arrival times too.
            self.imu_recv = remove_steps(self.imu_recv, steps_i)
        # Correct the picture times.
        self.f_t = remove_steps(self.f_t, steps_f)
        # Record where each jump was and how big.
        self.clock_steps = [dict(after_s=float(self.pk_recv[i - 1] - self.pk_recv[0]) if i > 0 else 0.0, seconds=sz) for i, sz in steps_p]
        # Add a note for the user that the clock was set and the jump was removed.
        self.notes.append("The Pi's clock was set during this recording (" + ", ".join(f"{sz:+.0f} s" for _i, sz in steps_p or steps_i)
                          + "); that jump has been taken out of the times.")
        # Keep the original picture times.
        self._f_t_raw = raw_f

    # Choose how to line up the LiDAR's clock with the Pi's: use the LiDAR's time stamps, or smoothed arrival times.
    def _set_clock(self, mode):
        # Can the LiDAR packets' stamps be trusted?
        ok_p, why_p = stamps_usable(self.pk_stamp, self.pk_recv)
        # Can the IMU packets' stamps be trusted?
        ok_i, why_i = (stamps_usable(self.imu_stamp, self.imu_recv) if len(self.imu_stamp) else (True, ""))
        # Use the stamps if asked, or in automatic mode if both can be trusted.
        use_stamps = (mode == "sensor") or (mode == "auto" and ok_p and ok_i)
        # Stamps were demanded but cannot be used.
        if mode == "sensor" and not ok_p:
            # Say why.
            raise ValueError("cannot use the L2's time stamps: " + why_p)
        # Case 1: use the LiDAR's own time stamps.
        if use_stamps:
            # Fit a line to the smallest "arrival minus stamp" values: that is the clock offset and drift.
            a, b, ref = fit_envelope(self.pk_stamp, self.pk_recv - self.pk_stamp)
            # The clock conversion built from them.
            self.clock = ClockMap(a, b, ref, "sensor", "L2 time stamps, lined up with the Pi clock")
            # The stamps run at the normal speed.
            self.stamp_rate = 1.0
            # The points' times within packets are used as recorded.
            self.pt_dt = self._pt_dt_raw.copy()
            # LiDAR packet times: the stamps.
            self.pk_t = self.pk_stamp.copy()
            # IMU sample times: the stamps.
            self.imu_t = self.imu_stamp.copy()
            # With enough IMU samples...
            if len(self.imu_stamp) >= 3 * BLOCK:
                # ...fit the IMU's own clock line...
                ai, bi, refi = fit_envelope(self.imu_stamp, self.imu_recv - self.imu_stamp)
                # ...and note how far it is from the LiDAR's (a check).
                self.imu_clock_diff_s = float(ai + bi * (self.imu_stamp[0] - refi) - (a + b * (self.imu_stamp[0] - ref)))
            # Too few IMU samples.
            else:
                # No check possible.
                self.imu_clock_diff_s = None
        # Case 2: the stamps cannot be used, so smooth the arrival times instead.
        else:
            # The reason, for the note.
            why = why_p or why_i or "asked for"
            # A conversion with no offset: the times are used as they arrive, smoothed.
            self.clock = ClockMap(0.0, 0.0, 0.0, "arrival", f"smoothed arrival time ({why})")
            # The times inside each packet are in the LiDAR's own seconds: convert them to real seconds.
            # the times inside each packet (when each point was measured) are in the L2's own seconds: bring them to real seconds too
            # How fast the LiDAR's clock runs, if it can be told.
            rate = stamp_rate(self.pk_stamp, self.pk_recv)
            # Remember it.
            self.stamp_rate = rate
            # Rescale the points' times within the packets.
            self.pt_dt = (self._pt_dt_raw / (rate if rate else 1.0)).astype(np.float32)
            # LiDAR packet times: smoothed arrival times.
            self.pk_t = smooth_arrival(self.pk_seq, self.pk_recv)
            # IMU sample times: smoothed arrival times.
            self.imu_t = smooth_arrival(self.imu_seq, self.imu_recv) if len(self.imu_recv) > 1 else self.imu_recv.copy()
            # No check possible.
            self.imu_clock_diff_s = None
        # Remember which way was used.
        self.clock_mode = self.clock.mode

    # Switch the way the clocks are lined up, then refresh the report.
    def set_clock(self, mode):
        """'auto', 'sensor' or 'arrival'."""
        # Do the switch.
        self._set_clock(mode)
        # Update the numbers.
        self.report = self._make_report()

    # ---- numbers about the recording
    # Count packets that were lost, from gaps in the counter.
    def _gaps(self, seq):
        # Too few packets.
        if len(seq) < 2:
            # None lost.
            return 0
        # Counter step between packets.
        d = np.diff(seq)
        # Add up the missing counts (ignoring huge jumps, which are restarts).
        return int(np.sum(d[(d > 1) & (d < 1_000_000)] - 1))

    # Collect the numbers that describe the recording.
    def _make_report(self):
        # The report.
        r = {}
        # How long the packets cover, in seconds.
        span = float(self.pk_recv[-1] - self.pk_recv[0])
        # Length of the recording.
        r["seconds"] = span
        # Number of pictures.
        r["pictures"] = len(self.f_t)
        # Pictures per second.
        r["picture_rate"] = (len(self.f_t) - 1) / max(self.f_t[-1] - self.f_t[0], 1e-9) if len(self.f_t) > 1 else 0.0
        # Number of LiDAR packets.
        r["lidar_packets"] = len(self.pk_recv)
        # LiDAR packets per second.
        r["lidar_rate"] = (len(self.pk_recv) - 1) / max(span, 1e-9)
        # Total number of points.
        r["lidar_points"] = int(len(self.pts))
        # LiDAR packets lost.
        r["lidar_lost"] = self._gaps(self.pk_seq)
        # Number of IMU samples.
        r["imu_packets"] = len(self.imu_recv)
        # IMU samples per second.
        r["imu_rate"] = (len(self.imu_recv) - 1) / max(self.imu_recv[-1] - self.imu_recv[0], 1e-9) if len(self.imu_recv) > 1 else 0.0
        # IMU samples lost.
        r["imu_lost"] = self._gaps(self.imu_seq)
        # How the clocks were lined up, in words.
        r["clock"] = self.clock.note
        # Which way: sensor stamps or arrival times.
        r["clock_mode"] = self.clock.mode
        # Only when the stamps were used...
        if self.clock.mode == "sensor":
            # ...the drift between the two clocks, in parts per million...
            r["clock_drift_ppm"] = self.clock.b * 1e6
            # ...how far the IMU's clock is from the LiDAR's...
            r["lidar_vs_imu_clock_ms"] = None if self.imu_clock_diff_s is None else self.imu_clock_diff_s * 1e3
            # ...how late each packet arrived compared with the fitted line...
            lateness = (self.pk_recv - self.pk_stamp) - (self.clock.a + self.clock.b * (self.pk_stamp - self.clock.ref))
            # ...the typical lateness...
            r["arrival_lateness_median_ms"] = float(np.median(lateness) * 1e3)
            # ...and the worst 1 %.
            r["arrival_lateness_p99_ms"] = float(np.percentile(lateness, 99) * 1e3)
        # The report.
        return r

    # The report as lines of text for the user.
    def summary_lines(self):
        # The numbers.
        r = self.report
        # The main lines: length and pictures, LiDAR, IMU, clock.
        lines = [f"{r['seconds']:.1f} s    {r['pictures']} pictures ({r['picture_rate']:.1f}/s)",
                 f"LiDAR {r['lidar_packets']} packets ({r['lidar_rate']:.0f}/s), {r['lidar_points'] / 1e6:.2f} M points, {r['lidar_lost']} lost",
                 (f"IMU {r['imu_packets']} samples ({r['imu_rate']:.0f}/s), {r['imu_lost']} lost" if r["imu_packets"]
                  else "IMU: none in this recording - there is no motion to correct with"),
                 "clock: " + r["clock"]]
        # Add drift and lateness only if they were measured.
        if r.get("clock_drift_ppm") is not None:
            # The drift and how late packets arrive.
            lines.append(f"L2 clock drift {r['clock_drift_ppm']:+.0f} ppm; packets arrive {r['arrival_lateness_median_ms']:.1f} ms late "
                         f"typically, {r['arrival_lateness_p99_ms']:.1f} ms at the worst 1 %")
        # Add any notes found while loading.
        lines.extend(self.notes)
        # The lines.
        return lines

    # ---- picking pieces out
    # How many pictures the recording has.
    def n_photos(self):
        # The count.
        return len(self.f_t)

    # The LiDAR-clock time at which picture k was taken.
    def photo_sensor_time(self, k, delay=0.0):
        """The L2 time at which picture k was taken: its Pi arrival time minus the camera delay, mapped onto the L2 clock."""
        # The picture's arrival time minus the camera delay...
        t_pi = self.f_t[k] - delay
        # ...converted to the LiDAR's clock if the stamps are used.
        return float(self.clock.to_sensor(t_pi)) if self.clock.mode == "sensor" else float(t_pi)

    # Which packets fall between two times: first, and last plus one.
    def packet_range(self, t0, t1):
        """Packets whose time lies in [t0, t1] (internal time): (first, last+1)."""
        # Binary search in the packet times.
        return int(np.searchsorted(self.pk_t, t0, "left")), int(np.searchsorted(self.pk_t, t1, "right"))

    # The file of picture k.
    def image_path(self, k):
        # Its full path.
        return os.path.join(self.folder, self.f_file[k])


# The gyro's average over the whole recording: its resting offset, if the rig ends up pointing as it started.
def estimate_gyro_bias(rec):
    """The average angular rate over the whole recording (rad/s, in the IMU's axes).  Right when the rig ends up pointing the way it
    started (standing and swinging it about); wrong when it has really turned (walking round a corner)."""
    # No gyro data.
    if len(rec.imu_w) == 0:
        # No offset.
        return np.zeros(3)
    # The average turning rate on each axis.
    return rec.imu_w.mean(axis=0)


# The IMU's orientation over time.
class Track:
    """Orientation of the IMU over time (internal time): t (n,), q (n,4) continuous quaternions."""

    # Store the times, the orientations and where they came from.
    def __init__(self, t, q, source):
        # Keep them.
        self.t, self.q, self.source = t, q, source

    # The rotation matrix at time t.
    def R_at(self, t):
        # Look up the orientation at that time and turn it into a matrix.
        return rot.quat_to_mat(rot.quat_at(self.t, self.q, t))


# Build an orientation track from the IMU: from the quaternions or by adding up the gyro.
def make_track(rec, source="quat", gyro_bias=None):
    # Not enough IMU samples.
    if len(rec.imu_t) < 2:
        # No track.
        return None
    # Build it from the gyro's turning rates.
    if source == "gyro":
        # The rates, minus the gyro's resting offset if one is given.
        w = rec.imu_w - (np.zeros(3) if gyro_bias is None else np.asarray(gyro_bias))
        # Add up the rates to get orientations.
        return Track(rec.imu_t, rot.integrate_gyro(rec.imu_t, w), "gyro")
    # Otherwise use the IMU's own quaternions, with signs made continuous.
    return Track(rec.imu_t, rot.make_continuous(rec.imu_q), "quat")
