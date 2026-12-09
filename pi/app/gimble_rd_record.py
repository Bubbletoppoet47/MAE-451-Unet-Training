"""
gimble_rd_record.py - the R&D recorder.  Saves RAW data only, so it can be processed afterwards on the PC (Gimble_RD scrubber):

    every camera picture, with the Pi's clock at the moment it arrived
    every LiDAR UDP packet exactly as it came (points and IMU), with the Pi's clock at the moment it arrived
    the camera and LiDAR calibration and settings Record data saves

Nothing is calculated here: no dots on the picture, no depth maps.  The files go to rd_dataset/<date_time>/ next to dataset/ on the
drive; the normal programs never look in rd_dataset/.  See rd_format.py for the files.

Which pictures are saved (the PICTURES button / M key / --rate): a steady number of pictures per second that YOU choose (12, 8, 6, 4, 2 or
1 a second, or every picture the camera gives), also while recording.  The LiDAR and IMU packets are ALWAYS all kept, whatever the picture
rate, so every saved picture can later be given as much LiDAR from before and after it as the PC program finds useful, however fast the rig
moved.  Pictures are what fills the drive (about 4/5 of the bytes at the camera's full rate), so the rate is what keeps a long recording
going.  When the drive falls behind, the rate is halved, then quartered, instead of pictures being lost at random.
When you stop, the screen says SAVING until everything is on the drive, then SAFE TO REMOVE THE DRIVE.

From a phone (the PHONE button, --no-phone to switch it off): the Pi must be on the same network as the phone (the phone's hotspot, or the
same Wi-Fi).  PHONE shows a QR code; scanning it opens a page that starts and stops the recording, sets the pictures per second and shows
the same numbers as this screen, including whether it is safe to pull the drive.  The page also shows a PREVIEW (a small, rough still of the
camera's newest picture, about 5 a second while ready, 2 while recording; a switch on the page turns it off) to line up the shot.  The
preview gives way first: it slows when the drive falls behind and stops while saving.  See rd_phone.py.

Run:   double-click "Record RD data"   (or  python3 app/gimble_rd_record.py  --help)
Do not run it while Gimble is running: both want the LiDAR's port and the camera.
"""
import argparse
import datetime
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("OpenCV missing: sudo apt install -y python3-opencv")

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM_VERSION = "2.4"       # this recorder.  (version() below is the Gimble app's number from app/VERSION, which this program does not own.)
sys.path.insert(0, HERE)

import rd_format as fmt  # noqa: E402

try:
    import rd_phone  # noqa: E402   (start / stop / pictures per second from a phone; without this file the recorder works as before, with no PHONE button)
except ImportError:
    rd_phone = None

try:
    import gimble_paths as gpaths  # noqa: E402   (where the settings, recordings and the log are on the drive)
except ImportError:                       # run from somewhere else (tests): everything lives next to the program
    gpaths = None

ROOT = gpaths.ROOT if gpaths else os.path.dirname(HERE)
LOG_FILE = gpaths.LOG_FILE if gpaths else os.path.join(ROOT, "logs", "gimble_log.txt")
DEFAULT_RANGE = (0.15, 10.0)
LOW_DISK = 1_000_000_000          # warn below this many bytes free
STOP_DISK = 150_000_000           # stop recording (and save what there is) below this
WAITING_PICTURES_BYTES = 400_000_000   # at most this much COMPRESSED picture data waits in memory for the drive (a picture is about 70 KB)
RAW_QUEUE = 24                   # camera pictures waiting to be compressed (uncompressed, about 1 MB each); the compressing keeps up easily
RATE_CHOICES = (0, 12, 8, 6, 4, 2, 1)     # pictures per second, in the order the button goes through them; 0 = every picture the camera gives
DEFAULT_RATE = 8                          # about what the drive can take for a long time next to the LiDAR (see the README)
BACKOFF_AT = (0.5, 0.8)                   # waiting pictures this full: the rate is halved, then quartered
PREVIEW_HZ = 5.0                          # the phone page's preview: pictures a second while ready ...
PREVIEW_HZ_RECORDING = 2.0                # ... while recording ...
PREVIEW_HZ_BUSY = 1.0                     # ... while recording and the drive is falling behind (and none at all while saving or far behind)
BTN_BG = (70, 70, 70)
BTN_RED = (40, 40, 200)
BTN_GREEN = (60, 140, 60)
TXT = (255, 255, 255)


_WALL0 = time.time()
_MONO0 = time.monotonic()


def now():
    """The clock every time stamp in a recording comes from: the Pi's clock when the program started, then advanced by the steady clock.
    A Pi has no battery clock, so the network can SET its time in the middle of a recording (the first real recording jumped +751 s);
    time.time() would jump with it, this does not."""
    return _WALL0 + (time.monotonic() - _MONO0)


def sync_drive():
    """Asks the system to write everything still waiting in memory to the drive (the stick).  Returns False where it cannot."""
    try:
        if hasattr(os, "sync"):
            os.sync()
            return True
    except OSError:
        pass
    return False


def log(msg):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    try:
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def version():
    try:
        with open(os.path.join(HERE, "VERSION"), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return "?"


def free_bytes(path):
    """Free space on the drive that holds `path` (which need not exist yet); 0 when it cannot be read."""
    p = os.path.abspath(path)
    while p and not os.path.exists(p):
        up = os.path.dirname(p)
        if up == p:
            break
        p = up
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return 0


def setting_path(name):
    return gpaths.setting(name) if gpaths else os.path.join(ROOT, "settings", name)


# ---------------------------------------------------------------------------------------------------------------------------
# Calibration (read the same way Record data reads it)
# ---------------------------------------------------------------------------------------------------------------------------

def load_calibration(intrinsics_path, extrinsics_path):
    """The calibration fields of meta.json, worked out exactly as gimble_pi.py does it: p_cam = R @ p_lidar + t."""
    from lidar_camera_overlay import Extrinsics, Intrinsics, rot_adj     # the drive's own files
    import gimble_lens as GL
    intr = Intrinsics(intrinsics_path)
    note = "NOT CALIBRATED - using default axes"
    ext = Extrinsics(np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1.0]]), [0.0955, 0.0, 0.0])
    ext_json = None
    if os.path.exists(extrinsics_path):
        try:
            with open(extrinsics_path) as f:
                d = json.load(f)
            ext = Extrinsics.from_json(d)
            ext_json = d
            c = d.get("calibration")
            note = f"Calibrated {c['saved'][:10]}, {c['views']} views" if c else "Alignment saved by hand"
        except (OSError, KeyError, ValueError) as e:
            log(f"couldn't read {extrinsics_path}: {e}")
    Radj = rot_adj(*ext.ang)
    R = Radj @ ext.M
    t = -Radj @ ext.c
    try:
        lid = ext_json["calibration"].get("lens_id") if ext_json and ext_json.get("calibration") else None
        if lid and lid != GL.lens_id(intr.lens):
            note += " (other lens: run Calibrate Camera again)"
    except (KeyError, TypeError, AttributeError):
        pass
    # camera_matrix / distortion stay the OLD model's numbers (programs that only know that model keep working); "calibration" holds
    # the lens that is really in use (fisheye after calibrate_lens.py) together with the LiDAR alignment: what depth maps are made from
    return dict(image_size=[intr.width, intr.height], camera_matrix=intr.legacy_K.tolist(), distortion=intr.legacy_dist.tolist(),
                calibration=GL.calibration_block(intr.lens, R, t, note),
                R_camera_from_lidar=R.tolist(), t_camera_from_lidar_m=t.tolist(), calibration_note=note, extrinsics_file=ext_json)


def read_range():
    """The dot range Record data uses (settings/gimble_settings.json), kept in meta.json for the scrubber's defaults."""
    try:
        with open(setting_path("gimble_settings.json")) as f:
            st = json.load(f)
        return [float(st["range_min_m"]), float(st["range_max_m"])]
    except (OSError, KeyError, TypeError, ValueError):
        return list(DEFAULT_RANGE)


# ---------------------------------------------------------------------------------------------------------------------------
# What gets written
# ---------------------------------------------------------------------------------------------------------------------------

class PictureRate:
    """Decides which camera pictures are saved: a steady `rate` pictures per second (0 = every picture the camera gives).  LiDAR and IMU
    packets never go through this: they are all kept.

    The pictures are chosen by the clock, not by counting: a tick every 1/rate seconds, anchored at the first picture, and the first
    picture to arrive at or after each tick is saved.  So the AVERAGE rate is the one asked for whatever the camera's own rate is (a
    camera giving 15.8 a second asked for 12 gives gaps of one or two camera periods, 63 or 126 ms, averaging 12 a second); a rate above
    what the camera gives is simply every picture.  A camera that stalls does not make a burst of pictures afterwards.

    When the drive is falling behind (`fill` is how full the waiting pictures are, 0..1) the rate is halved, then quartered: fewer pictures
    instead of random losses.  `backoff_s` counts the seconds that happened."""

    def __init__(self, rate=DEFAULT_RATE):
        self.rate = self.clean(rate)
        self.counts = {}                    # reason -> pictures saved for that reason (first | rate | all)
        self.skipped = 0
        self.backoff_s = 0.0
        self.rate_changes = []              # (seconds since the first picture, rate)
        self._t0 = None
        self._next = None                   # the next tick
        self._n = 0                         # pictures seen, for rate 0
        self._last_t = None

    @staticmethod
    def clean(rate):
        """The rate as a number: 0 for 'every picture', otherwise pictures per second (never negative)."""
        try:
            r = float(rate)
        except (TypeError, ValueError):
            return float(DEFAULT_RATE)
        return max(r, 0.0)

    def settings(self):
        return dict(rate=self.rate, rate_choices=list(RATE_CHOICES), backoff_at=list(BACKOFF_AT))

    def set_rate(self, rate, t=None):
        rate = self.clean(rate)
        if rate != self.rate:
            self.rate = rate
            self._next = None               # the ticks start again from the next picture
            self._n = 0
            self.rate_changes.append((None if self._t0 is None or t is None else round(t - self._t0, 3), rate))

    def next_choice(self):
        """The rate after this one in RATE_CHOICES (a rate typed on the command line that is not in the list goes to the first)."""
        if self.rate in RATE_CHOICES:
            return float(RATE_CHOICES[(RATE_CHOICES.index(self.rate) + 1) % len(RATE_CHOICES)])
        return float(RATE_CHOICES[0])

    def _keep(self, t, reason):
        self.counts[reason] = self.counts.get(reason, 0) + 1
        return True, reason

    def decide(self, t, fill=0.0):
        """(save, reason) for the picture that arrived at time t."""
        slow = 1 if fill < BACKOFF_AT[0] else (2 if fill < BACKOFF_AT[1] else 4)
        if self._last_t is not None and slow > 1:
            self.backoff_s += max(t - self._last_t, 0.0)
        self._last_t = t
        first = self._t0 is None
        if first:
            self._t0 = t
        if self.rate <= 0:                  # every picture (every 2nd or 4th while the drive is behind)
            self._n += 1
            if (self._n - 1) % slow:
                self.skipped += 1
                return False, ""
            return self._keep(t, "first" if first else "all")
        interval = slow / self.rate
        if self._next is None or t >= self._next:
            nxt = (t if self._next is None else self._next) + interval
            self._next = nxt if nxt > t else t + interval       # a stall (or a change of rate) never makes up for lost time
            return self._keep(t, "first" if first else "rate")
        self.skipped += 1
        return False, ""


class RdSession:
    """One recording folder.  Handed pictures and packets with add_frame / add_udp; three threads do the work, so a slow drive never holds up
    the camera or the LiDAR socket:

        camera -> raw queue -> encoder thread (asks the PictureRate, compresses to JPEG) -> compressed queue -> writer thread -> drive
        LiDAR/IMU packets -> queue (about 40 000, two minutes of data) -> writer thread -> udp.bin

    What waits for the drive is the compressed picture (about 70 KB, not the 1 MB frame), up to `budget_bytes`.  Only past that is a picture
    dropped (and counted, and the screen warns); packets are only dropped if their queue is full.  close() returns when everything is on the
    drive (phase 'done'): until then the drive must not be pulled."""

    def __init__(self, root, meta, quality=92, frame_queue=RAW_QUEUE, udp_queue=40000, budget_bytes=WAITING_PICTURES_BYTES, rate=None):
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(root, stamp)
        n = 2
        while os.path.exists(self.dir):              # two recordings in the same second never share a folder
            self.dir = os.path.join(root, f"{stamp}_{n}")
            n += 1
        os.makedirs(os.path.join(self.dir, fmt.FRAMES_DIR))
        self.meta = meta
        self.quality = int(quality)
        self.rate = rate or PictureRate(0)           # which pictures are saved; the default here is every one (the Recorder passes its own)
        self.budget = int(budget_bytes)
        self.t_start = now()
        self.meta.setdefault("rd", {})["started"] = datetime.datetime.now().isoformat(timespec="seconds")
        self.meta["rd"]["pi_clock_at_start"] = self.t_start
        self.meta["rd"]["system_clock_at_start"] = time.time()
        self._write_meta()
        self._csv = open(os.path.join(self.dir, fmt.FRAMES_CSV), "w", newline="")
        self._csv.write("idx,time_unix,file,reason,turn_deg,change\n")
        self._udp = fmt.UdpLogWriter(os.path.join(self.dir, fmt.UDP_FILE))
        self.rq = queue.Queue(maxsize=frame_queue)
        self.wq = queue.Queue()
        self.uq = queue.Queue(maxsize=udp_queue)
        self._lock = threading.Lock()
        self._wait_bytes = 0
        self.frames_seen = 0
        self.frames_saved = 0
        self.frames_skipped = 0          # not wanted at the chosen rate
        self.frames_dropped = 0          # wanted but lost because the drive could not keep up
        self.frames_failed = 0           # not saved because compressing or writing failed
        self.udp_dropped = 0
        self.udp_written = 0
        self.bytes = 0
        self.last_drop_t = 0.0
        self.phase = "recording"         # recording -> writing -> syncing -> done
        self.synced = False
        self.flush_seconds = None
        self._idx = 0
        self._closed = False
        self.t_stop = None                  # when the pictures and packets stopped coming in (STOP), as opposed to when the saving ended
        self._te = threading.Thread(target=self._run_encode, daemon=True)
        self._tf = threading.Thread(target=self._run_frames, daemon=True)
        self._tu = threading.Thread(target=self._run_udp, daemon=True)
        self._te.start()
        self._tf.start()
        self._tu.start()

    def _write_meta(self):
        tmp = os.path.join(self.dir, fmt.META_FILE + ".tmp")
        with open(tmp, "w") as f:
            json.dump(self.meta, f, indent=2)
        os.replace(tmp, os.path.join(self.dir, fmt.META_FILE))

    def mark_stopped(self):
        """Notes the moment nothing more is coming in.  The recording time in meta.json ends here: what follows (the camera report, writing out
        what is waiting, the sync to the stick) is saving, and can take far longer than the recording did."""
        if self.t_stop is None:
            self.t_stop = now()
        return self.t_stop

    def add_frame(self, t, frame):
        self.frames_seen += 1
        try:
            self.rq.put_nowait((t, frame))
            return True
        except queue.Full:                           # the compressing is not keeping up (it should: this is a sign the Pi is overloaded)
            self.frames_dropped += 1
            self.last_drop_t = now()
            return False

    def add_udp(self, t, data):
        try:
            self.uq.put_nowait((t, data))
            return True
        except queue.Full:
            self.udp_dropped += 1
            self.last_drop_t = now()
            return False

    def waiting_bytes(self):
        return self._wait_bytes

    def fill(self):
        """How full the room for waiting pictures is, 0..1."""
        return max(self._wait_bytes / max(self.budget, 1), self.rq.qsize() / max(self.rq.maxsize, 1))

    def pending(self):
        return self.rq.qsize() + self.wq.qsize() + self.uq.qsize()

    def _run_encode(self):
        while True:
            item = self.rq.get()
            if item is None:
                self.wq.put(None)
                break
            t, frame = item
            try:
                save, reason = self.rate.decide(t, self.fill())
            except Exception as e:      # noqa: BLE001  (a fault in the rule must never cost a picture)
                log(f"picture rule: {e}")
                save, reason = True, "rule-error"
            if not save:
                self.frames_skipped += 1
                continue
            try:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if not ok:
                    raise OSError("imencode returned False")
                data = buf.tobytes()
            except Exception as e:      # noqa: BLE001
                self.frames_failed += 1
                log(f"picture could not be compressed: {e}")
                continue
            with self._lock:
                room = self._wait_bytes + len(data) <= self.budget
                if room:
                    self._wait_bytes += len(data)
            if not room:
                self.frames_dropped += 1
                self.last_drop_t = now()
                continue
            self.wq.put((t, data, reason))

    def _write_picture(self, path, data):
        with open(path, "wb") as f:
            f.write(data)

    def _run_frames(self):
        last_flush = time.monotonic()
        while True:
            item = self.wq.get()
            if item is None:
                break
            t, data, reason = item
            self._idx += 1
            name = f"{fmt.FRAMES_DIR}/{self._idx:06d}.jpg"
            try:
                self._write_picture(os.path.join(self.dir, name), data)
                self._csv.write(f"{self._idx},{t:.4f},{name},{reason},0.00,0.000\n")
                self.frames_saved += 1
                self.bytes += len(data)
            except Exception as e:      # noqa: BLE001  (one bad picture must not stop the others)
                self.frames_failed += 1
                log(f"picture {self._idx}: {e}")
            finally:
                with self._lock:
                    self._wait_bytes -= len(data)
            if time.monotonic() - last_flush > 1.0:
                try:
                    self._csv.flush()
                except OSError:
                    pass
                last_flush = time.monotonic()

    def _run_udp(self):
        last_flush = last_sync = time.monotonic()
        while True:
            try:
                item = self.uq.get(timeout=0.5)
            except queue.Empty:
                item = False
            if item is None:
                break
            if item is not False:
                try:
                    self._udp.write(*item)
                    self.udp_written += 1
                except OSError as e:
                    log(f"udp.bin: {e}")
            t_now = time.monotonic()
            if t_now - last_flush > 0.5:
                try:
                    self._udp.flush(sync=t_now - last_sync > 2.0)
                except OSError:
                    pass
                last_flush = t_now
                if t_now - last_sync > 2.0:
                    last_sync = t_now

    def close(self, extra=None):
        """Waits until everything handed over is on the drive (no time limit: what was counted is saved), writes the end of meta.json and
        asks the system to flush the drive.  Only after that (phase 'done', synced True) is it safe to pull the drive."""
        if self._closed:
            return
        self._closed = True
        self.mark_stopped()
        self.phase = "writing"
        self.rq.put(None)
        self.uq.put(None)
        self._te.join()
        self._tf.join()
        self._tu.join()
        self.phase = "syncing"
        try:
            self._csv.close()
        except OSError:
            pass
        self._udp.close()
        rd = self.meta["rd"]
        tr = self.rate
        seconds = round(self.t_stop - self.t_start, 3)            # how long it recorded; camera_pictures_per_second is pictures over this
        rd.update(ended=datetime.datetime.now().isoformat(timespec="seconds"), seconds=seconds, saving_seconds=round(now() - self.t_stop, 3),
                  pictures_seen=self.frames_seen, pictures_saved=self.frames_saved, pictures_skipped_by_rate=self.frames_skipped,
                  pictures_dropped_drive_too_slow=self.frames_dropped, pictures_failed=self.frames_failed, udp_records=self.udp_written,
                  udp_dropped_queue_full=self.udp_dropped, bytes_pictures=self.bytes, bytes_udp=self._udp.bytes,
                  camera_pictures_per_second=round(self.frames_seen / seconds, 2) if seconds > 0 else None,
                  picture_rate_at_end=tr.rate, saved_because=dict(tr.counts), rate_changes=list(tr.rate_changes),
                  rate_backoff_seconds=round(tr.backoff_s, 2))
        if extra:
            rd.update(extra)
        try:
            self._write_meta()
        except OSError as e:
            log(f"meta.json: {e}")
        t_sync = now()
        self.synced = sync_drive()
        self.flush_seconds = round(now() - t_sync, 3)       # not in meta.json (it was written before the flush, so that the flush saves it too): it goes to the log
        self.phase = "done"


# ---------------------------------------------------------------------------------------------------------------------------
# What comes in
# ---------------------------------------------------------------------------------------------------------------------------

class UdpListener:
    """Receives the L2's UDP datagrams.  Each is stamped with the Pi's clock the moment it is read and handed to `sink` untouched.
    Also counts packets and gaps in the packet counter, for the screen."""

    def __init__(self, local_ip="0.0.0.0", local_port=6201):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        try:
            self.sock.bind((local_ip, local_port))
        except OSError:
            self.sock.close()
            raise
        self.sock.settimeout(0.3)
        self.port = self.sock.getsockname()[1]
        self.sink = None
        self.count = {fmt.TYPE_POINT: 0, fmt.TYPE_IMU: 0}
        self.lost = {fmt.TYPE_POINT: 0, fmt.TYPE_IMU: 0}
        self.other = 0
        self._last_seq = {}
        self.last_t = 0.0
        self._running = False
        self._th = None

    def start(self):
        self._running = True
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def stop(self):
        self._running = False
        if self._th:
            self._th.join(timeout=1.5)
        self.sock.close()

    def _run(self):
        while self._running:
            try:
                data, _ = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            t = now()
            info = fmt.peek(data)
            if info is None:
                self.other += 1
                continue
            ptype, seq, _stamp = info
            if ptype in self.count:
                self.count[ptype] += 1
                self.last_t = t
                if seq is not None:
                    prev = self._last_seq.get(ptype)
                    if prev is not None and 1 < ((seq - prev) & 0xFFFFFFFF) < 1_000_000:
                        self.lost[ptype] += ((seq - prev) & 0xFFFFFFFF) - 1
                    self._last_seq[ptype] = seq
                sink = self.sink
                if sink is not None:
                    sink(t, data)
            else:
                self.other += 1

    def alive(self, within=1.0):
        return (now() - self.last_t) < within


class CameraThread:
    """Reads the camera as fast as it delivers and stamps each picture the moment read() returns (Pi clock).  `opener(idx)` returns
    something with read() and release(), or None."""

    def __init__(self, opener, index=None, size=None, scan=range(16)):
        self.opener = opener
        self.index = index
        self.size = size
        self.scan = list(scan)
        self.cap = None
        self.latest = None               # (t, frame)
        self.count = 0
        self.sink = None
        self.size_mismatch = None
        self._running = False
        self._th = None
        self._try_t = 0.0
        self.switch_to = None
        self.props = {}                  # what OpenCV says the camera is set to (camera_properties), read here between pictures, never from another thread
        self._props_t = 0.0

    def start(self):
        self._running = True
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def stop(self):
        self._running = False
        if self._th:
            self._th.join(timeout=3.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def next_camera(self):
        """Asks the camera thread to move on to the next /dev/video."""
        self.switch_to = ((self.index if self.index is not None else -1) + 1) % 16

    def _open(self, order):
        for idx in order:
            cap = self.opener(idx)
            if cap is not None:
                self.cap, self.index = cap, idx
                self.props, self._props_t = camera_properties(cap), time.monotonic()
                log(f"Camera /dev/video{idx}")
                return True
        return False

    def _run(self):
        while self._running:
            if self.switch_to is not None:
                want, self.switch_to = self.switch_to, None
                old, self.cap = self.cap, None
                if old is not None:
                    old.release()
                order = list(range(want, 16)) + list(range(0, want))
                if not self._open(order):
                    log("No other camera found")
                self.latest = None
                continue
            if self.cap is None:
                if time.monotonic() - self._try_t > 2.0:
                    self._try_t = time.monotonic()
                    self._open([self.index] if self.index is not None else self.scan)
                else:
                    time.sleep(0.05)
                continue
            ok, fr = self.cap.read()
            t = now()
            if not ok or fr is None:
                self.cap.release()
                self.cap = None
                self.latest = None
                log("Camera lost - reconnecting")
                continue
            if self.size and (fr.shape[1], fr.shape[0]) != tuple(self.size):
                self.size_mismatch = f"camera gives {fr.shape[1]}x{fr.shape[0]}, calibration is for {self.size[0]}x{self.size[1]}"
            else:
                self.size_mismatch = None
            self.latest = (t, fr)
            self.count += 1
            if time.monotonic() - self._props_t > 2.0:
                self.props, self._props_t = camera_properties(self.cap), time.monotonic()
            sink = self.sink
            if sink is not None:
                sink(t, fr)


def open_v4l2(width, height, fps=30):
    def opener(idx):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, fr = cap.read()
        if not ok or fr is None:
            cap.release()
            return None
        return cap
    return opener


CAMERA_PROPS = (("fps", "CAP_PROP_FPS"), ("auto_exposure", "CAP_PROP_AUTO_EXPOSURE"), ("exposure", "CAP_PROP_EXPOSURE"),
                ("gain", "CAP_PROP_GAIN"), ("brightness", "CAP_PROP_BRIGHTNESS"), ("auto_wb", "CAP_PROP_AUTO_WB"),
                ("autofocus", "CAP_PROP_AUTOFOCUS"))


def camera_properties(cap):
    """What OpenCV says the camera is set to (frame rate, exposure, gain ...), as numbers; what it cannot read is left out.  The numbers are
    the driver's own units (for exposure, usually 100 microseconds under V4L2).  {} for anything that is not a real capture."""
    get = getattr(cap, "get", None)
    out = {}
    if get is None:
        return out
    for name, attr in CAMERA_PROPS:
        pid = getattr(cv2, attr, None)
        if pid is None:
            continue
        try:
            out[name] = float(get(pid))
        except Exception:      # noqa: BLE001  (a camera that will not say is not a reason to stop)
            continue
    return out


def v4l2_report(index, timeout=4.0):
    """The text v4l2-ctl gives for /dev/video<index>: every setting and control (with the exposure the camera is using now) and every
    picture format with the frame rates it offers.  Best effort: a note instead where v4l2-ctl is not installed."""
    exe = shutil.which("v4l2-ctl")
    if exe is None:
        return "v4l2-ctl is not installed on this Pi (sudo apt install -y v4l-utils), so the camera's controls could not be listed.\n"
    if index is None:
        return "no camera is open.\n"
    out = []
    for args in (["--all"], ["--list-formats-ext"]):
        cmd = [exe, "-d", f"/dev/video{index}"] + args
        out.append("$ " + " ".join(cmd))
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
            out.append((r.stdout or "") + (("\n[stderr] " + r.stderr) if r.stderr.strip() else ""))
        except (OSError, subprocess.SubprocessError) as e:
            out.append(f"[could not run: {e}]")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------------------------------------
# The recorder: sources + sessions, no screen
# ---------------------------------------------------------------------------------------------------------------------------

class Recorder:
    def __init__(self, listener, camera, root, calibration, quality=92, range_m=None, fps=30, rate=DEFAULT_RATE, budget_bytes=WAITING_PICTURES_BYTES):
        self.rx = listener
        self.cam = camera
        self.root = root
        self.calibration = calibration
        self.quality = quality
        self.range_m = range_m or list(DEFAULT_RANGE)
        self.fps = fps
        self.rate = PictureRate.clean(rate)               # pictures per second to save (0: every picture), also changed while recording
        self.budget_bytes = int(budget_bytes)
        self.session = None
        self.finishing = []              # (session, thread)
        self.safe = False                # everything is on the drive and nothing is being recorded: the drive may be pulled
        self.last = None                 # the last recording that was saved: name, pictures, packets (for the phone page)
        self.msg = ""
        self.msg_until = 0.0
        self.disk_free = free_bytes(root)
        self._disk_t = 0.0
        self._rate = {"t": now(), "cam": 0, "pt": 0, "imu": 0, "cam_hz": 0.0, "pt_hz": 0.0, "imu_hz": 0.0}

    def flash(self, text, secs=4.0):
        self.msg, self.msg_until = text, now() + secs
        log(text)

    @property
    def recording(self):
        return self.session is not None

    def set_rate(self, rate):
        """Pictures per second to save (0: every picture the camera gives), also while recording."""
        self.rate = PictureRate.clean(rate)
        if self.session is not None:
            self.session.rate.set_rate(self.rate, now())
        self.flash("Saving every picture" if self.rate <= 0 else f"Saving {self.rate:g} pictures a second", 3)

    def next_rate(self):
        """The PICTURES button: on to the next rate in RATE_CHOICES."""
        self.set_rate(PictureRate(self.rate).next_choice())

    def meta(self):
        m = dict(self.calibration)
        m.update(created=datetime.datetime.now().isoformat(timespec="seconds"),
                 lidar_frame="Unitree L2, metres; p_cam = R @ p_lidar + t", camera_lag_s=0.0, depth_range_m=self.range_m,
                 rd=dict(format=fmt.FORMAT, program="gimble_rd_record.py", program_version=PROGRAM_VERSION,
                         gimble_app_version=version(),
                         camera=dict(device=self.cam.index, fourcc="MJPG", requested_fps=self.fps, jpeg_quality=self.quality,
                                     opencv_at_start=dict(self.cam.props)),
                         pictures=PictureRate(self.rate).settings(),
                         lidar=dict(port=self.rx.port),
                         note="raw recording: pictures, LiDAR and IMU packets; nothing is calculated (see rd_format.py)"))
        return m

    def start(self):
        if self.session is not None:
            return False
        if not self.rx.alive():
            self.flash("No LiDAR data - not recording", 5)
            return False
        if self.cam.latest is None:
            self.flash("No camera picture - not recording", 5)
            return False
        os.makedirs(self.root, exist_ok=True)
        s = RdSession(self.root, self.meta(), self.quality, budget_bytes=self.budget_bytes, rate=PictureRate(self.rate))
        self._copy_calibration(s.dir)
        s.info_thread = threading.Thread(target=self._camera_info, args=(s, "when the recording started"), daemon=True)
        s.info_thread.start()
        self._base = dict(pt=self.rx.count[fmt.TYPE_POINT], imu=self.rx.count[fmt.TYPE_IMU], lost_pt=self.rx.lost[fmt.TYPE_POINT],
                          lost_imu=self.rx.lost[fmt.TYPE_IMU])
        self.session = s
        self.safe = False
        self.rx.sink = s.add_udp
        self.cam.sink = s.add_frame
        self.flash(f"Recording to {os.path.basename(s.dir)}")
        log(f"Session {s.dir}")
        return True

    def _camera_info(self, s, when):
        """Appends to camera_info.txt in the recording what the camera is set to and offers.  Exposure is the thing to read: if the camera
        lengthens it in dim light it cannot deliver 30 pictures a second."""
        try:
            text = f"===== {when} (Pi clock {now():.1f}) =====\nOpenCV (read within the last 2 s): {json.dumps(self.cam.props)}\n\n{v4l2_report(self.cam.index)}\n"
            with open(os.path.join(s.dir, "camera_info.txt"), "a", encoding="utf-8") as f:
                f.write(text)
        except Exception as e:      # noqa: BLE001  (information only: it must never stop a recording)
            log(f"camera info: {e}")

    def _copy_calibration(self, folder):
        os.makedirs(os.path.join(folder, "calibration"), exist_ok=True)
        for name in ("camera_intrinsics.json", "camera_lens.json", "lidar_camera_extrinsics.json", "gimble_calibration.json", "gimble_settings.json"):
            src = setting_path(name)
            if os.path.exists(src):
                try:
                    shutil.copyfile(src, os.path.join(folder, "calibration", name))
                except OSError:
                    pass

    def stop(self, wait=True, reason=""):
        """Ends the recording.  wait=False saves the last pictures and packets in the background (poll_finishing says when done).
        reason: why it stopped by itself (shown on the screen and written to meta.json)."""
        s, self.session = self.session, None
        self.rx.sink = None
        self.cam.sink = None
        if s is None:
            return None
        s.mark_stopped()
        extra = dict(lidar_packets_seen=self.rx.count[fmt.TYPE_POINT] - self._base["pt"], imu_packets_seen=self.rx.count[fmt.TYPE_IMU] - self._base["imu"],
                     lidar_lost_by_counter=self.rx.lost[fmt.TYPE_POINT] - self._base["lost_pt"],
                     imu_lost_by_counter=self.rx.lost[fmt.TYPE_IMU] - self._base["lost_imu"])
        if reason:
            extra["stopped_because"] = reason
        s.stop_reason = reason
        th = threading.Thread(target=self._finish, args=(s, extra), daemon=False)
        self.finishing.append((s, th))
        th.start()
        self.flash(f"{reason + ' - s' if reason else 'S'}topped, saving {s.pending()} items...", 10 if reason else 4)
        if wait:
            th.join()
            self.poll_finishing()
        return s

    def _finish(self, s, extra):
        th = getattr(s, "info_thread", None)
        if th is not None:
            th.join(timeout=6.0)
        self._camera_info(s, "when the recording ended")
        extra["camera_opencv_at_end"] = dict(self.cam.props)
        s.close(extra)
        log(f"Session {s.dir}: {s.frames_saved} pictures, {s.udp_written} packets saved"
            + (f", {s.frames_skipped} pictures not wanted at the chosen rate" if s.frames_skipped else "")
            + (f", {s.frames_dropped} pictures dropped (drive too slow)" if s.frames_dropped else "")
            + (f"; drive flushed in {s.flush_seconds:.1f} s" if s.synced else "; could not flush the drive"))

    def poll_finishing(self):
        for item in list(self.finishing):
            s, th = item
            if not th.is_alive():
                self.finishing.remove(item)
                why = getattr(s, "stop_reason", "")
                self.last = dict(name=os.path.basename(s.dir), pictures=s.frames_saved, packets=s.udp_written)
                self.flash((why + " - saved " if why else "Saved ") + f"{s.frames_saved} pictures and {s.udp_written} packets to {os.path.basename(s.dir)}",
                           12 if why else 6)
                if not self.finishing and self.session is None:
                    self.safe = bool(s.synced)

    def wait_all(self):
        for _s, th in list(self.finishing):
            th.join()
        self.poll_finishing()

    def tick(self):
        """Called about 10 times a second: rates for the screen and the disk check."""
        t_now = now()
        r = self._rate
        if t_now - r["t"] >= 1.0:
            dt = t_now - r["t"]
            cam, pt, imu = self.cam.count, self.rx.count[fmt.TYPE_POINT], self.rx.count[fmt.TYPE_IMU]
            r["cam_hz"], r["pt_hz"], r["imu_hz"] = (cam - r["cam"]) / dt, (pt - r["pt"]) / dt, (imu - r["imu"]) / dt
            r["t"], r["cam"], r["pt"], r["imu"] = t_now, cam, pt, imu
        if t_now - self._disk_t > 2.0:
            self._disk_t = t_now
            self.disk_free = free_bytes(self.root)
            if self.session is not None and self.disk_free < STOP_DISK:
                self.stop(wait=False, reason="Drive is full")
        self.poll_finishing()

    def stats(self):
        s = self.session
        r = self._rate
        fin = [fs for fs, th in self.finishing if th.is_alive()]
        d = dict(recording=s is not None, cam_hz=r["cam_hz"], pt_hz=r["pt_hz"], imu_hz=r["imu_hz"], lidar_ok=self.rx.alive(),
                 camera_ok=self.cam.latest is not None, free=self.disk_free, msg=self.msg if now() < self.msg_until else "",
                 lost_pt=self.rx.lost[fmt.TYPE_POINT], lost_imu=self.rx.lost[fmt.TYPE_IMU], size_mismatch=self.cam.size_mismatch,
                 saving=len(fin), saving_phase=(fin[0].phase if fin else ""), saving_left=sum(fs.pending() for fs in fin),
                 safe=self.safe and not fin and s is None, rate=self.rate)
        if s is not None:
            d.update(seconds=now() - s.t_start, frames=s.frames_saved, frames_dropped=s.frames_dropped, queue=s.pending(),
                     udp_dropped=s.udp_dropped, mb=(s.bytes + s._udp.bytes) / 1e6, recent_drop=now() - s.last_drop_t < 5.0,
                     failed=s.frames_failed, name=os.path.basename(s.dir), queue_frac=s.fill(), seen=s.frames_seen,
                     throttled=s.fill() >= BACKOFF_AT[0])
        return d

    @staticmethod
    def warnings(st):
        """The warnings for a stats() dict (the screen draws them in orange, the phone page shows them in an amber bar)."""
        warn = []
        if st["recording"] and (st["recent_drop"] or st["frames_dropped"]):
            warn.append(f"DRIVE TOO SLOW: {st['frames_dropped']} pictures dropped" + (f", {st['udp_dropped']} packets" if st["udp_dropped"] else ""))
        if st["recording"] and st["throttled"]:
            warn.append("drive is slow: saving fewer pictures a second to keep up")
        elif st["recording"] and st["queue_frac"] > 0.6:
            warn.append("drive is falling behind")
        if st["size_mismatch"]:
            warn.append(st["size_mismatch"])
        if st["recording"] and st["failed"]:
            warn.append(f"{st['failed']} pictures could not be written")
        if not st["recording"] and st["free"] < LOW_DISK:
            warn.append("drive nearly full")
        return warn

    @staticmethod
    def preview_allowance(st):
        """(pictures a second the phone's preview may have now, why it has none or fewer) for a stats() dict.  The preview is the first thing
        to give way: it is only for lining up the shot, so it never takes anything from the recording or from saving."""
        if not st["camera_ok"]:
            return 0.0, "No camera picture"
        if st["saving"]:
            return 0.0, "Preview paused while saving"
        if st["recording"]:
            fill = st.get("queue_frac", 0.0)
            if fill >= BACKOFF_AT[1]:
                return 0.0, "Preview paused: the drive is falling behind"
            if fill >= BACKOFF_AT[0]:
                return PREVIEW_HZ_BUSY, "Preview slowed: the drive is falling behind"
            return PREVIEW_HZ_RECORDING, ""
        return PREVIEW_HZ, ""

    def preview_frame(self):
        """(Pi time, picture) of the camera's newest picture, or None: what the phone's preview is made from.  The screen loop calls this.
        The camera thread hands over a new array for every picture and never changes one afterwards, so reading it here is safe."""
        return self.cam.latest

    def phone_status(self):
        """What the phone page shows (plain numbers and text only).  rd_phone.PhoneLink asks for this from the screen loop, so the web
        thread never touches the live recorder."""
        st = self.stats()
        if st["recording"]:
            state = "recording"
        elif st["saving"]:
            state = "saving"
        elif st["safe"]:
            state = "safe"
        else:
            state = "ready"
        problems = []
        if not st["recording"]:
            if not st["lidar_ok"]:
                problems.append("No LiDAR data")
            if not st["camera_ok"]:
                problems.append("No camera picture")
        hz, why = self.preview_allowance(st)
        out = dict(state=state, can_start=(not st["recording"] and not problems), problems=problems, warnings=self.warnings(st),
                   preview_hz=hz, preview_why=why,
                   rate=round(float(st["rate"]), 2), msg=st["msg"], cam_hz=round(st["cam_hz"], 1), pt_hz=round(st["pt_hz"], 1),
                   imu_hz=round(st["imu_hz"], 1), lidar_ok=bool(st["lidar_ok"]), camera_ok=bool(st["camera_ok"]), lost_pt=int(st["lost_pt"]),
                   lost_imu=int(st["lost_imu"]), free=int(st["free"]), saving_phase=st["saving_phase"], saving_left=int(st["saving_left"]),
                   last=self.last)
        if st["recording"]:
            out.update(seconds=round(st["seconds"], 1), frames=int(st["frames"]), seen=int(st["seen"]), mb=round(st["mb"], 1),
                       queue=int(st["queue"]), name=st["name"])
        return out


# ---------------------------------------------------------------------------------------------------------------------------
# The screen
# ---------------------------------------------------------------------------------------------------------------------------

def shadow_text(img, text, org, scale=0.55, color=TXT):
    """Text with a dark edge (the same text drawn a pixel to each side: in OpenCV 5 a thicker stroke would also be wider)."""
    x, y = org
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def fmt_s(x):
    x = int(x)
    return f"{x // 60:d}:{x % 60:02d}"


class Screen:
    PANEL_W = 150
    BTN_H = 62

    def __init__(self, recorder, size=(800, 480), phone=None):
        self.rec = recorder
        self.sw, self.sh = size
        self.running = True
        self.quit_armed = 0.0
        self.phone = phone                  # an rd_phone.PhoneLink, or None: no PHONE button
        self.show_phone = False             # the QR code is on the screen
        self._last_tick = 0.0
        self.buttons = {}
        self.layout()

    def layout(self):
        x = self.sw - self.PANEL_W + 8
        w = self.PANEL_W - 16
        h = self.BTN_H
        self.buttons = {"rec": (x, 10, w, h * 2), "rate": (x, 20 + h * 2, w, h), "cam": (x, 30 + h * 3, w, h)}
        if self.phone is not None:
            self.buttons["phone"] = (x, 40 + h * 4, w, h)
        self.buttons["quit"] = (x, self.sh - h - 10, w, h)

    def label(self, key, st):
        if key == "rec":
            return ("STOP", BTN_RED) if st["recording"] else ("REC", BTN_GREEN)
        if key == "rate":
            return ("ALL PICTURES", (150, 90, 30)) if st["rate"] <= 0 else (f"{st['rate']:g} PICS/S", (150, 110, 40))
        if key == "cam":
            return "NEXT CAMERA", BTN_BG
        if key == "phone":
            return ("PHONE", (200, 130, 30)) if self.show_phone else ("PHONE", BTN_BG)
        return ("TAP AGAIN", (0, 130, 220)) if now() < self.quit_armed else ("QUIT", BTN_BG)

    def hit(self, x, y):
        for k, (bx, by, bw, bh) in self.buttons.items():
            if bx <= x < bx + bw and by <= y < by + bh:
                return k
        return None

    def press(self, key):
        r = self.rec
        if key == "phone":
            self.show_phone = not self.show_phone
            return
        self.show_phone = False             # any other button closes the QR code
        if key == "rec":
            if r.recording:
                r.stop(wait=False)
            else:
                r.start()
        elif key == "rate":
            r.next_rate()
        elif key == "cam":
            r.cam.next_camera()
        elif key == "quit":
            if r.recording and now() >= self.quit_armed:
                self.quit_armed = now() + 3.0
                r.flash("Recording - tap QUIT again to stop and quit", 3)
            else:
                self.running = False

    def on_mouse(self, event, x, y, _flags=0, _param=None):
        if event == cv2.EVENT_LBUTTONDOWN:
            k = self.hit(x, y)
            if k:
                self.press(k)
            elif self.show_phone:           # a tap anywhere else closes the QR code
                self.show_phone = False

    def on_key(self, k):
        if k in (32, ord("r")):
            self.press("rec")
        elif k == ord("m"):
            self.press("rate")
        elif k == ord("p") and self.phone is not None:
            self.press("phone")
        elif k in (ord("q"), 27):
            self.press("quit")

    def compose(self):
        r = self.rec
        st = r.stats()
        canvas = np.full((self.sh, self.sw, 3), 30, np.uint8)
        vw, vh = self.sw - self.PANEL_W, self.sh
        latest = r.cam.latest
        if latest is not None:
            fr = latest[1]
            s = min(vw / fr.shape[1], vh / fr.shape[0])
            w, h = int(fr.shape[1] * s), int(fr.shape[0] * s)
            small = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            x0, y0 = (vw - w) // 2, (vh - h) // 2
            canvas[y0:y0 + h, x0:x0 + w] = small
        else:
            shadow_text(canvas, "NO CAMERA", (vw // 2 - 60, vh // 2), 0.8, (0, 120, 255))
        # the numbers
        y = 22
        if st["recording"]:
            shadow_text(canvas, f"REC {fmt_s(st['seconds'])}   {st['name']}", (10, y), 0.6, (80, 80, 255))
        elif st["saving"]:
            if st["saving_phase"] == "syncing":
                shadow_text(canvas, "WRITING TO THE DRIVE - do not pull it yet", (10, y), 0.6, (0, 160, 255))
            else:
                shadow_text(canvas, f"SAVING ({st['saving_left']} left) - do not pull the drive", (10, y), 0.6, (0, 160, 255))
        elif st["safe"]:
            shadow_text(canvas, "SAFE TO REMOVE THE DRIVE", (10, y), 0.65, (90, 230, 90))
        else:
            shadow_text(canvas, "READY - raw recording, nothing is calculated here", (10, y), 0.55)
        y += 22
        shadow_text(canvas, f"camera {st['cam_hz']:4.1f}/s" + (f"   saved {st['frames']} of {st['seen']}" if st["recording"] else ""), (10, y), 0.5,
                    TXT if st["camera_ok"] else (0, 120, 255))
        y += 20
        said = "every one" if st["rate"] <= 0 else f"{st['rate']:g} a second"
        shadow_text(canvas, f"pictures: {said}" + ("" if st["recording"] else "   (PICS/S button or M key)"), (10, y), 0.5)
        y += 20
        shadow_text(canvas, (f"LiDAR {st['pt_hz']:4.0f}/s   lost {st['lost_pt']}" if st["lidar_ok"] else "NO LIDAR DATA"), (10, y), 0.5,
                    TXT if st["lidar_ok"] else (0, 120, 255))
        y += 20
        shadow_text(canvas, f"IMU   {st['imu_hz']:4.0f}/s   lost {st['lost_imu']}", (10, y), 0.5, TXT if st["imu_hz"] > 1 or not st["lidar_ok"] else (0, 120, 255))
        y += 20
        line = f"drive free {st['free'] / 1e9:.1f} GB"
        if st["recording"]:
            line += f"   written {st['mb']:.0f} MB   waiting {st['queue']}"
        shadow_text(canvas, line, (10, y), 0.5, TXT if st["free"] > LOW_DISK else (0, 120, 255))
        if self.phone is not None:
            y += 20
            text, ok = self.phone_line()
            shadow_text(canvas, text, (10, y), 0.5, TXT if ok else (0, 120, 255))
        for w_ in r.warnings(st):
            y += 22
            shadow_text(canvas, w_, (10, y), 0.55, (0, 120, 255))
        if st["msg"]:
            shadow_text(canvas, st["msg"], (10, self.sh - 14), 0.55, (120, 255, 255))
        if self.show_phone and self.phone is not None:
            self.draw_phone(canvas, vw)
        # the buttons
        for key, (bx, by, bw, bh) in self.buttons.items():
            text, col = self.label(key, st)
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), col, -1)
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (200, 200, 200), 1)
            scale = 1.0 if key == "rec" else 0.55
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            cv2.putText(canvas, text, (bx + (bw - tw) // 2, by + bh // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, scale, TXT, 1, cv2.LINE_AA)
        return canvas

    def service(self):
        """The work between two pictures of the screen: the recorder's clock (about 10 times a second) and the phone's commands."""
        if now() - self._last_tick > 0.1:
            self._last_tick = now()
            self.rec.tick()
        if self.phone is not None:
            self.phone.service(self.rec)

    def phone_line(self):
        """(text, ok): the status line about the phone control."""
        p = self.phone
        if p.port is None:
            return "phone control is off: " + (p.error or "not started"), False
        addr = p.address()
        if addr is None:
            return "phone: the Pi is on no network (join the phone's hotspot)", False
        return f"phone {addr}:{p.port}" + ("   connected" if p.connected() else "   (PHONE button: QR code)"), True

    def draw_phone(self, canvas, vw):
        """The QR code over the picture: the phone scans it to open the page.  Where OpenCV cannot make one the address is written out."""
        p = self.phone
        cv2.rectangle(canvas, (0, 0), (vw, self.sh), (30, 30, 30), -1)

        def centre(text, y, scale, color=TXT):
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            shadow_text(canvas, text, (max(4, (vw - tw) // 2), y), scale, color)

        centre("Scan with your phone", 36, 0.9)
        url = p.url() if p.port is not None else None
        if url is None:
            centre("Phone control is off" if p.port is None else "The Pi is on no network", 150, 0.8, (0, 160, 255))
            centre(p.error if p.port is None else "Join the phone's hotspot (or the Wi-Fi it is on), then press PHONE again.", 190, 0.5, (200, 200, 200))
            centre("Tap anywhere to close.", self.sh - 24, 0.5, (200, 200, 200))
            return
        y = 52
        mods = rd_phone.qr_modules(url)
        if mods is not None:
            n = mods.shape[0]
            avail = max(n, min(self.sh - y - 130, vw - 40))
            scale = max(1, avail // n)
            img = cv2.resize(np.where(mods, 0, 255).astype(np.uint8), (n * scale, n * scale), interpolation=cv2.INTER_NEAREST)
            img = cv2.copyMakeBorder(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            x0 = (vw - img.shape[1]) // 2
            canvas[y:y + img.shape[0], x0:x0 + img.shape[1]] = img
            y += img.shape[0] + 28
            centre(f"{p.address()}:{p.port}", y, 0.7)
        else:
            centre("This OpenCV cannot draw a QR code. Open this in the phone's browser:", y + 40, 0.5, (200, 200, 200))
            centre(f"{p.address()}:{p.port}", y + 80, 0.8)
            centre("/?k=" + p.key, y + 115, 0.7)
            y += 115
        centre("Phone and Pi on the same Wi-Fi or hotspot.", min(y + 26, self.sh - 40), 0.45, (200, 200, 200))
        centre("The code carries the key: whoever sees this screen can control the recorder.", min(y + 46, self.sh - 22), 0.45, (200, 200, 200))
        centre("Tap anywhere to close.", self.sh - 6, 0.45, (200, 200, 200))

    def run(self, windowed=False):
        win = "Gimble R&D record"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        if windowed:
            cv2.resizeWindow(win, self.sw, self.sh)
        else:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(win, self.on_mouse)
        waitkey = getattr(cv2, "waitKeyEx", cv2.waitKey)
        while self.running:
            self.service()
            cv2.imshow(win, self.compose())
            self.on_key(waitkey(30) & 0xFF)
            if windowed and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------------------------------------------------------------

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screen", default="800x480", help="Screen size WxH (default 800x480, the official 7in touchscreen)")
    ap.add_argument("--windowed", action="store_true", help="Normal window instead of fullscreen")
    ap.add_argument("--camera", type=int, default=None, help="/dev/videoN to use (default: the first that works)")
    ap.add_argument("--quality", type=int, default=92, help="JPEG quality of the saved pictures (default 92)")
    ap.add_argument("--rate", type=float, default=float(DEFAULT_RATE),
                    help=f"Pictures saved per second (default {DEFAULT_RATE}); 0 = every picture the camera gives.  The PICTURES button goes through "
                         + ", ".join("all" if r == 0 else str(r) for r in RATE_CHOICES) + ".  The LiDAR and IMU are always saved in full.")
    ap.add_argument("--queue-mb", type=int, default=WAITING_PICTURES_BYTES // 1_000_000,
                    help="Memory for compressed pictures waiting for the drive, in MB (default 400, about 5000 pictures)")
    ap.add_argument("--fps", type=int, default=30, help="Frame rate asked of the camera (default 30)")
    ap.add_argument("--data-dir", default=fmt.RD_FOLDER, help="Folder (next to dataset/) the recordings go in (default rd_dataset)")
    ap.add_argument("--intrinsics", default=None)
    ap.add_argument("--extrinsics", default=None)
    ap.add_argument("--local-ip", default="0.0.0.0")
    ap.add_argument("--local-port", type=int, default=6201)
    ap.add_argument("--no-phone", action="store_true", help="No phone control (no web server, no PHONE button)")
    ap.add_argument("--phone-port", type=int, default=rd_phone.DEFAULT_PORT if rd_phone else 8088,
                    help="Port of the phone page (default 8088; the next free one is used when it is taken)")
    ap.add_argument("--no-screen", action="store_true", help="No window: record for --seconds and quit (from a terminal)")
    ap.add_argument("--seconds", type=float, default=10.0, help="With --no-screen: how long to record")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    intr = args.intrinsics or setting_path("camera_intrinsics.json")
    ext = args.extrinsics or setting_path("lidar_camera_extrinsics.json")
    try:
        cal = load_calibration(intr, ext)
    except (OSError, KeyError, ValueError) as e:
        log(f"Cannot read the camera calibration {intr}: {e}")
        sys.exit(f"Cannot read the camera calibration ({intr}): {e}\nRun Calibrate Camera (on the drive) first.")
    try:
        rx = UdpListener(args.local_ip, args.local_port)
    except OSError as e:
        log(f"LiDAR port {args.local_port}: {e}")
        sys.exit(f"The LiDAR port {args.local_port} is in use ({e}). Close Gimble first.")
    rx.start()
    w, h = cal["image_size"]
    cam = CameraThread(open_v4l2(w, h, args.fps), args.camera, size=(w, h))
    cam.start()
    rec = Recorder(rx, cam, os.path.join(ROOT, args.data_dir), cal, args.quality, read_range(), args.fps, rate=args.rate,
                   budget_bytes=args.queue_mb * 1_000_000)
    log(f"Started R&D recorder {PROGRAM_VERSION} (Gimble app {version()}). {cal['calibration_note']}")
    phone = None
    if rd_phone is not None and not args.no_phone and not args.no_screen:
        try:
            phone = rd_phone.PhoneLink(rd_phone.load_key(setting_path(rd_phone.KEY_FILE)), args.phone_port, log=log)
            if phone.start():
                log(f"Phone control: port {phone.port}, address {phone.address() or 'none yet (the Pi is on no network)'}")
            else:
                log(f"Phone control is off: {phone.error}")
        except Exception:       # noqa: BLE001  (the phone page must never stop the recorder from starting)
            import traceback
            log("Phone control is off:\n" + traceback.format_exc())
            phone = None
    try:
        if args.no_screen:
            t0 = now()
            while now() - t0 < 20 and not (rx.alive() and cam.latest is not None):
                time.sleep(0.2)
            if not rec.start():
                sys.exit("Not recording: " + (rec.msg or "no LiDAR / camera"))
            t1 = now()
            while now() - t1 < args.seconds:
                rec.tick()
                time.sleep(0.1)
            s = rec.stop(wait=True)
            print(f"Saved {s.frames_saved} pictures and {s.udp_written} packets to {s.dir}")
        else:
            sw, sh = (int(v) for v in args.screen.lower().split("x"))
            Screen(rec, (sw, sh), phone=phone).run(args.windowed)
    except Exception:       # noqa: BLE001
        import traceback
        log("CRASH:\n" + traceback.format_exc())
        raise
    finally:
        if rec.recording:
            rec.stop(wait=False)
        rec.wait_all()
        if phone is not None:
            phone.stop()
        cam.stop()
        rx.stop()
        log("Stopped.")


if __name__ == "__main__":
    main()
