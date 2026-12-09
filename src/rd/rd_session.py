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
import os

import numpy as np

import rd_format as fmt
import rd_lidar as ll
import rd_rot as rot

BLOCK = 200            # packets per block for the lower envelope (about a second of LiDAR)


def fit_envelope(x, y, block=BLOCK):
    """Line y = a + b*(x - x[0]) under the points: the smallest y of each block of samples, then a least-squares line through those."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    x0 = x[0]
    nb = n // block
    if nb < 3:
        return float(np.min(y)), 0.0, float(x0)
    xs, ys = [], []
    for i in range(nb):
        sl = slice(i * block, (i + 1) * block if i < nb - 1 else n)
        j = int(np.argmin(y[sl])) + sl.start
        xs.append(x[j] - x0)
        ys.append(y[j])
    b, a = np.polyfit(xs, ys, 1)
    return float(a), float(b), float(x0)


STEP_MIN_S = 1.0       # a jump in the Pi clock bigger than this (beyond the usual gap between packets) is treated as the clock being set


def find_steps(t, seq=None, min_step=STEP_MIN_S):
    """Jumps of the Pi clock inside one stream of time stamps taken in order.  Returns [(i, size_s)]: size_s is how much extra time passed
    between sample i-1 and sample i (negative when the clock went back).  With `seq` (the L2's packet counter) a jump only counts when
    the counter says no packets were missed across it: a real stall loses packets, a clock being set does not."""
    t = np.asarray(t, float)
    if len(t) < 3:
        return []
    d = np.diff(t)
    typ = float(np.median(d))
    out = []
    for i in np.nonzero(np.abs(d - typ) > min_step)[0]:
        if seq is not None:
            ds = int(seq[i + 1]) - int(seq[i])
            if not (0 < ds <= 100):
                continue
        out.append((int(i) + 1, float(d[i] - typ)))
    return out


def remove_steps(t, steps):
    """t with each step taken out (everything from index i on moves by -size)."""
    t = np.array(t, float)
    for i, size in steps:
        t[i:] -= size
    return t


class ClockMap:
    """pi = sensor + a + b*(sensor - ref).  mode 'sensor': the L2's stamps are used; 'arrival': smoothed arrival time is used."""

    def __init__(self, a=0.0, b=0.0, ref=0.0, mode="sensor", note=""):
        self.a, self.b, self.ref, self.mode, self.note = a, b, ref, mode, note

    def to_pi(self, s):
        s = np.asarray(s, float)
        return s + self.a + self.b * (s - self.ref)

    def to_sensor(self, p):
        p = np.asarray(p, float)
        return (p - self.a + self.b * self.ref) / (1.0 + self.b)


def stamps_usable(t_sensor, t_recv):
    """(True, '') when the L2's time stamps can be trusted, else (False, why)."""
    if len(t_sensor) < 20:
        return False, "too few packets to judge the L2's time stamps"
    if not np.all(np.isfinite(t_sensor)):
        return False, "the L2's time stamps are not numbers"
    if np.ptp(t_sensor) <= 0:
        return False, "the L2's packets carry no time (all stamps equal)"
    if np.mean(np.diff(t_sensor) < 0) > 0.01:
        return False, "the L2's time stamps go backwards"
    span_s = t_sensor[-1] - t_sensor[0]
    span_r = t_recv[-1] - t_recv[0]
    if span_r <= 0 or abs(span_s / span_r - 1.0) > 0.05:
        return False, f"the L2's time runs at {span_s / max(span_r, 1e-9):.2f} times the speed of the Pi's clock"
    return True, ""


def stamp_rate(t_sensor, t_recv):
    """How fast the L2's stamps run compared with the Pi's clock (stamp seconds per real second), when they are steady enough to say, else None."""
    t_sensor = np.asarray(t_sensor, float)
    t_recv = np.asarray(t_recv, float)
    if len(t_sensor) < 50 or not np.all(np.isfinite(t_sensor)) or np.ptp(t_sensor) <= 0 or np.ptp(t_recv) <= 0:
        return None
    if np.mean(np.diff(t_sensor) < 0) > 0.01:
        return None
    if np.corrcoef(t_sensor, t_recv)[0, 1] < 0.999:
        return None
    r = float(np.ptp(t_sensor) / np.ptp(t_recv))
    return r if 0.2 < r < 5.0 else None


def smooth_arrival(seq, t_recv):
    """Packets leave the L2 evenly, so arrival time is a line in the packet counter, plus lateness.  Returns that line at every packet."""
    seq = np.asarray(seq, float)
    # the counter may restart or wrap: only the increasing run is a line, so unwrap resets by carrying on from the last value
    steps = np.diff(seq)
    steps = np.where(steps <= 0, 1.0, steps)
    c = np.concatenate([[0.0], np.cumsum(steps)])
    a, b, x0 = fit_envelope(c, t_recv)
    if b == 0.0 and len(c) > 1:
        b = (t_recv[-1] - t_recv[0]) / max(c[-1], 1.0)
        a = float(np.min(t_recv - b * c))
        return a + b * c
    return a + b * (c - x0)


class Recording:
    """Everything in one raw recording.  Build it with Recording.load(folder)."""

    @staticmethod
    def load(folder, clock="auto", progress=None):
        rec = Recording()
        rec.folder = folder
        rec._load(clock, progress or (lambda *a: None))
        return rec

    # ---- loading
    def _load(self, clock, progress):
        folder = self.folder
        self.meta = fmt.read_meta(folder)
        self.size = tuple(self.meta["image_size"])
        self.K = np.array(self.meta["camera_matrix"], float)
        self.dist = np.array(self.meta.get("distortion", [0, 0, 0, 0, 0]), float)
        self.R_cl = np.array(self.meta["R_camera_from_lidar"], float)
        self.t_cl = np.array(self.meta["t_camera_from_lidar_m"], float)
        self.name = os.path.basename(os.path.normpath(folder))
        self.notes = []

        rows = fmt.read_frames_csv(os.path.join(folder, fmt.FRAMES_CSV))
        rows = [r for r in rows if os.path.exists(os.path.join(folder, r[2]))]
        self.f_idx = np.array([r[0] for r in rows], int)
        self.f_t = np.array([r[1] for r in rows], float)
        self.f_file = [r[2] for r in rows]

        size = os.path.getsize(os.path.join(folder, fmt.UDP_FILE))
        pk_recv, pk_seq, pk_stamp, pk_n = [], [], [], []
        xyz, inten, dts = [], [], []
        im_recv, im_seq, im_stamp, im_q, im_w, im_a = [], [], [], [], [], []
        other = 0
        bad = 0
        seen = 0
        for t, data in fmt.read_udp_log(os.path.join(folder, fmt.UDP_FILE)):
            info = fmt.peek(data)
            if info is None:
                bad += 1
                continue
            if info[0] == fmt.TYPE_POINT:
                d = ll.parse_point_packet(data)
                if d is None:
                    bad += 1
                    continue
                pk_recv.append(t)
                pk_seq.append(d["seq"])
                pk_stamp.append(d["stamp"])
                pk_n.append(len(d["pts"]))
                xyz.append(d["pts"][:, :3])
                inten.append(d["pts"][:, 3].astype(np.uint8))
                dts.append(d["dt"])
            elif info[0] == fmt.TYPE_IMU:
                d = ll.parse_imu_packet(data)
                if d is None:
                    bad += 1
                    continue
                im_recv.append(t)
                im_seq.append(d["seq"])
                im_stamp.append(d["stamp"])
                im_q.append(d["q"])
                im_w.append(d["w"])
                im_a.append(d["a"])
            else:
                other += 1
            seen += 1
            if seen % 5000 == 0:
                progress(seen, 0, "Reading the LiDAR packets")
        self.n_other, self.n_bad = other, bad
        self.pk_recv = np.array(pk_recv, float)
        self.pk_seq = np.array(pk_seq, np.int64)
        self.pk_stamp = np.array(pk_stamp, float)
        self.pk_off = np.concatenate([[0], np.cumsum(pk_n)]).astype(np.int64)
        self.pts = np.concatenate(xyz).astype(np.float32) if xyz else np.zeros((0, 3), np.float32)
        self.pts_i = np.concatenate(inten) if inten else np.zeros(0, np.uint8)
        self._pt_dt_raw = np.concatenate(dts).astype(np.float32) if dts else np.zeros(0, np.float32)
        self.pt_dt = self._pt_dt_raw.copy()
        self.imu_recv = np.array(im_recv, float)
        self.imu_seq = np.array(im_seq, np.int64)
        self.imu_stamp = np.array(im_stamp, float)
        self.imu_q = np.array(im_q, float).reshape(-1, 4)
        self.imu_w = np.array(im_w, float).reshape(-1, 3)
        self.imu_a = np.array(im_a, float).reshape(-1, 3)
        if len(self.pk_recv) < 2:
            raise ValueError("this recording has no LiDAR packets")

        self._remove_clock_steps()
        self._set_clock(clock)
        self.udp_bytes = size
        self.report = self._make_report()

    def _remove_clock_steps(self):
        """The Pi has no battery clock: after a restart its time can be set (by the network) in the middle of a recording, and every Pi time
        stamp after that is hours or minutes off from those before.  The packet streams show it (the L2's packet counter carries on without a
        gap while the arrival time jumps); the same jump is then taken out of the other streams.  The files are not changed."""
        self.clock_steps = []
        steps_p = find_steps(self.pk_recv, self.pk_seq)
        steps_i = find_steps(self.imu_recv, self.imu_seq) if len(self.imu_recv) else []
        if not steps_p and not steps_i:
            return
        raw_f = self.f_t.copy()
        # packets: each stream with its own steps; pictures: the picture jump that matches (within a second) one of the packet jumps
        known = [sz for _i, sz in steps_p + steps_i]
        # the size comes from the packets (hundreds of them per second: good to a millisecond or two), not from the one picture gap
        steps_f = [(i, min(known, key=lambda k: abs(k - sz))) for i, sz in find_steps(self.f_t) if any(abs(sz - k) < 1.0 for k in known)]
        self.pk_recv = remove_steps(self.pk_recv, steps_p)
        if steps_i:
            self.imu_recv = remove_steps(self.imu_recv, steps_i)
        self.f_t = remove_steps(self.f_t, steps_f)
        self.clock_steps = [dict(after_s=float(self.pk_recv[i - 1] - self.pk_recv[0]) if i > 0 else 0.0, seconds=sz) for i, sz in steps_p]
        self.notes.append("The Pi's clock was set during this recording (" + ", ".join(f"{sz:+.0f} s" for _i, sz in steps_p or steps_i)
                          + "); that jump has been taken out of the times.")
        self._f_t_raw = raw_f

    def _set_clock(self, mode):
        ok_p, why_p = stamps_usable(self.pk_stamp, self.pk_recv)
        ok_i, why_i = (stamps_usable(self.imu_stamp, self.imu_recv) if len(self.imu_stamp) else (True, ""))
        use_stamps = (mode == "sensor") or (mode == "auto" and ok_p and ok_i)
        if mode == "sensor" and not ok_p:
            raise ValueError("cannot use the L2's time stamps: " + why_p)
        if use_stamps:
            a, b, ref = fit_envelope(self.pk_stamp, self.pk_recv - self.pk_stamp)
            self.clock = ClockMap(a, b, ref, "sensor", "L2 time stamps, lined up with the Pi clock")
            self.stamp_rate = 1.0
            self.pt_dt = self._pt_dt_raw.copy()
            self.pk_t = self.pk_stamp.copy()
            self.imu_t = self.imu_stamp.copy()
            if len(self.imu_stamp) >= 3 * BLOCK:
                ai, bi, refi = fit_envelope(self.imu_stamp, self.imu_recv - self.imu_stamp)
                self.imu_clock_diff_s = float(ai + bi * (self.imu_stamp[0] - refi) - (a + b * (self.imu_stamp[0] - ref)))
            else:
                self.imu_clock_diff_s = None
        else:
            why = why_p or why_i or "asked for"
            self.clock = ClockMap(0.0, 0.0, 0.0, "arrival", f"smoothed arrival time ({why})")
            # the times inside each packet (when each point was measured) are in the L2's own seconds: bring them to real seconds too
            rate = stamp_rate(self.pk_stamp, self.pk_recv)
            self.stamp_rate = rate
            self.pt_dt = (self._pt_dt_raw / (rate if rate else 1.0)).astype(np.float32)
            self.pk_t = smooth_arrival(self.pk_seq, self.pk_recv)
            self.imu_t = smooth_arrival(self.imu_seq, self.imu_recv) if len(self.imu_recv) > 1 else self.imu_recv.copy()
            self.imu_clock_diff_s = None
        self.clock_mode = self.clock.mode

    def set_clock(self, mode):
        """'auto', 'sensor' or 'arrival'."""
        self._set_clock(mode)
        self.report = self._make_report()

    # ---- numbers about the recording
    def _gaps(self, seq):
        if len(seq) < 2:
            return 0
        d = np.diff(seq)
        return int(np.sum(d[(d > 1) & (d < 1_000_000)] - 1))

    def _make_report(self):
        r = {}
        span = float(self.pk_recv[-1] - self.pk_recv[0])
        r["seconds"] = span
        r["pictures"] = len(self.f_t)
        r["picture_rate"] = (len(self.f_t) - 1) / max(self.f_t[-1] - self.f_t[0], 1e-9) if len(self.f_t) > 1 else 0.0
        r["lidar_packets"] = len(self.pk_recv)
        r["lidar_rate"] = (len(self.pk_recv) - 1) / max(span, 1e-9)
        r["lidar_points"] = int(len(self.pts))
        r["lidar_lost"] = self._gaps(self.pk_seq)
        r["imu_packets"] = len(self.imu_recv)
        r["imu_rate"] = (len(self.imu_recv) - 1) / max(self.imu_recv[-1] - self.imu_recv[0], 1e-9) if len(self.imu_recv) > 1 else 0.0
        r["imu_lost"] = self._gaps(self.imu_seq)
        r["clock"] = self.clock.note
        r["clock_mode"] = self.clock.mode
        if self.clock.mode == "sensor":
            r["clock_drift_ppm"] = self.clock.b * 1e6
            r["lidar_vs_imu_clock_ms"] = None if self.imu_clock_diff_s is None else self.imu_clock_diff_s * 1e3
            lateness = (self.pk_recv - self.pk_stamp) - (self.clock.a + self.clock.b * (self.pk_stamp - self.clock.ref))
            r["arrival_lateness_median_ms"] = float(np.median(lateness) * 1e3)
            r["arrival_lateness_p99_ms"] = float(np.percentile(lateness, 99) * 1e3)
        return r

    def summary_lines(self):
        r = self.report
        lines = [f"{r['seconds']:.1f} s    {r['pictures']} pictures ({r['picture_rate']:.1f}/s)",
                 f"LiDAR {r['lidar_packets']} packets ({r['lidar_rate']:.0f}/s), {r['lidar_points'] / 1e6:.2f} M points, {r['lidar_lost']} lost",
                 (f"IMU {r['imu_packets']} samples ({r['imu_rate']:.0f}/s), {r['imu_lost']} lost" if r["imu_packets"]
                  else "IMU: none in this recording - there is no motion to correct with"),
                 "clock: " + r["clock"]]
        if r.get("clock_drift_ppm") is not None:
            lines.append(f"L2 clock drift {r['clock_drift_ppm']:+.0f} ppm; packets arrive {r['arrival_lateness_median_ms']:.1f} ms late "
                         f"typically, {r['arrival_lateness_p99_ms']:.1f} ms at the worst 1 %")
        lines.extend(self.notes)
        return lines

    # ---- picking pieces out
    def n_photos(self):
        return len(self.f_t)

    def photo_sensor_time(self, k, delay=0.0):
        """The L2 time at which picture k was taken: its Pi arrival time minus the camera delay, mapped onto the L2 clock."""
        t_pi = self.f_t[k] - delay
        return float(self.clock.to_sensor(t_pi)) if self.clock.mode == "sensor" else float(t_pi)

    def packet_range(self, t0, t1):
        """Packets whose time lies in [t0, t1] (internal time): (first, last+1)."""
        return int(np.searchsorted(self.pk_t, t0, "left")), int(np.searchsorted(self.pk_t, t1, "right"))

    def image_path(self, k):
        return os.path.join(self.folder, self.f_file[k])


def estimate_gyro_bias(rec):
    """The average angular rate over the whole recording (rad/s, in the IMU's axes).  Right when the rig ends up pointing the way it
    started (standing and swinging it about); wrong when it has really turned (walking round a corner)."""
    if len(rec.imu_w) == 0:
        return np.zeros(3)
    return rec.imu_w.mean(axis=0)


class Track:
    """Orientation of the IMU over time (internal time): t (n,), q (n,4) continuous quaternions."""

    def __init__(self, t, q, source):
        self.t, self.q, self.source = t, q, source

    def R_at(self, t):
        return rot.quat_to_mat(rot.quat_at(self.t, self.q, t))


def make_track(rec, source="quat", gyro_bias=None):
    if len(rec.imu_t) < 2:
        return None
    if source == "gyro":
        w = rec.imu_w - (np.zeros(3) if gyro_bias is None else np.asarray(gyro_bias))
        return Track(rec.imu_t, rot.integrate_gyro(rec.imu_t, w), "gyro")
    return Track(rec.imu_t, rot.make_continuous(rec.imu_q), "quat")
