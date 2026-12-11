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
import argparse  # command-line options
import datetime  # dates and times
import json  # reads and writes the settings files
import os  # file paths and folders
import queue  # queues that pass items between threads
import shutil  # copying files and free disk space
import socket  # the LiDAR's UDP port
import subprocess  # runs the v4l2-ctl program
import sys  # exit messages
import threading  # background threads
import time  # clocks

import numpy as np  # numpy: arrays (the screen is drawn in one)

try:
    import cv2  # OpenCV: the camera, the JPEG saving and the window
except ImportError:
    # Stop with a clear message when OpenCV is missing.
    sys.exit("OpenCV missing: sudo apt install -y python3-opencv")

HERE = os.path.dirname(os.path.abspath(__file__))  # the folder this file is in
PROGRAM_VERSION = "2.4"       # this recorder.  (version() below is the Gimble app's number from app/VERSION, which this program does not own.)
# Let Python find the files that sit next to this one.
sys.path.insert(0, HERE)

# The recording format: file names and how packets are read.
import rd_format as fmt  # noqa: E402

try:
    import rd_phone  # noqa: E402   (start / stop / pictures per second from a phone; without this file the recorder works as before, with no PHONE button)
except ImportError:
    rd_phone = None

try:
    import gimble_paths as gpaths  # noqa: E402   (where the settings, recordings and the log are on the drive)
except ImportError:                       # run from somewhere else (tests): everything lives next to the program
    gpaths = None

ROOT = gpaths.ROOT if gpaths else os.path.dirname(HERE)  # the folder the recordings, settings and log live in
LOG_FILE = gpaths.LOG_FILE if gpaths else os.path.join(ROOT, "logs", "gimble_log.txt")  # the log file
DEFAULT_RANGE = (0.15, 10.0)  # the dot range to use when none is saved (nearest, furthest, in metres)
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
BTN_BG = (70, 70, 70)  # a button's usual colour (grey; OpenCV colours are blue, green, red)
BTN_RED = (40, 40, 200)  # the STOP button's colour
BTN_GREEN = (60, 140, 60)  # the REC button's colour
TXT = (255, 255, 255)  # the text colour (white)


_WALL0 = time.time()  # the system clock when the program started
_MONO0 = time.monotonic()  # the steady clock at that same moment


def now():
    """The clock every time stamp in a recording comes from: the Pi's clock when the program started, then advanced by the steady clock.
    A Pi has no battery clock, so the network can SET its time in the middle of a recording (the first real recording jumped +751 s);
    time.time() would jump with it, this does not."""
    # The start time plus the seconds the steady clock has counted since.
    return _WALL0 + (time.monotonic() - _MONO0)


def sync_drive():
    """Asks the system to write everything still waiting in memory to the drive (the stick).  Returns False where it cannot."""
    try:
        # Not every system has os.sync.
        if hasattr(os, "sync"):
            # Write everything waiting in memory to the drive.
            os.sync()
            return True
    except OSError:
        pass
    # Not possible here, or it failed.
    return False


def log(msg):
    # The message with the date and time in front.
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    # Show it on the screen at once.
    print(line, flush=True)
    try:
        # Make the log's folder if it is missing.
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        # Add the line to the end of the log file.
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    # If the log cannot be written, carry on without it.
    except OSError:
        pass


def version():
    try:
        # Read the Gimble app's version number from the VERSION file.
        with open(os.path.join(HERE, "VERSION"), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        # No file: show a question mark.
        return "?"


def free_bytes(path):
    """Free space on the drive that holds `path` (which need not exist yet); 0 when it cannot be read."""
    # The full path.
    p = os.path.abspath(path)
    # Go up one folder at a time until one exists.
    while p and not os.path.exists(p):
        # The folder above.
        up = os.path.dirname(p)
        # Reached the top.
        if up == p:
            break
        p = up
    try:
        # The free bytes on that drive.
        return shutil.disk_usage(p).free
    except OSError:
        # It could not be read.
        return 0


def setting_path(name):
    # The settings file's path: from gimble_paths when it is there, otherwise in a settings folder here.
    return gpaths.setting(name) if gpaths else os.path.join(ROOT, "settings", name)


# ---------------------------------------------------------------------------------------------------------------------------
# Calibration (read the same way Record data reads it)
# ---------------------------------------------------------------------------------------------------------------------------

def load_calibration(intrinsics_path, extrinsics_path):
    """The calibration fields of meta.json, worked out exactly as gimble_pi.py does it: p_cam = R @ p_lidar + t."""
    from lidar_camera_overlay import Extrinsics, Intrinsics, rot_adj     # the drive's own files
    # the lens models
    import gimble_lens as GL
    # Read the camera file (and the new lens file, if there is one).
    intr = Intrinsics(intrinsics_path)
    # The note shown when nothing is saved yet.
    note = "NOT CALIBRATED - using default axes"
    # The default alignment, used until a saved one is read.
    ext = Extrinsics(np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1.0]]), [0.0955, 0.0, 0.0])
    # The saved file's contents (none yet).
    ext_json = None
    # Use the saved alignment when there is one.
    if os.path.exists(extrinsics_path):
        try:
            with open(extrinsics_path) as f:
                # Read it.
                d = json.load(f)
            # Make the alignment from it.
            ext = Extrinsics.from_json(d)
            # Keep its contents for meta.json.
            ext_json = d
            # The block that records how it was made, if any.
            c = d.get("calibration")
            # The note: the date and the number of views, or "saved by hand".
            note = f"Calibrated {c['saved'][:10]}, {c['views']} views" if c else "Alignment saved by hand"
        # Unreadable: log it and keep the defaults.
        except (OSError, KeyError, ValueError) as e:
            log(f"couldn't read {extrinsics_path}: {e}")
    # The small correction rotation.
    Radj = rot_adj(*ext.ang)
    # The full rotation: the axis mapping first, then the correction.
    R = Radj @ ext.M
    # The matching shift.
    t = -Radj @ ext.c
    try:
        # The lens the alignment was found with.
        lid = ext_json["calibration"].get("lens_id") if ext_json and ext_json.get("calibration") else None
        # The lens is different now: say so in the note.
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
        # Read the settings file.
        with open(setting_path("gimble_settings.json")) as f:
            st = json.load(f)
        # The nearest and furthest distances, in metres.
        return [float(st["range_min_m"]), float(st["range_max_m"])]
    except (OSError, KeyError, TypeError, ValueError):
        # No usable settings file: use the default range.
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
        # The pictures per second wanted.
        self.rate = self.clean(rate)
        self.counts = {}                    # reason -> pictures saved for that reason (first | rate | all)
        # Pictures not wanted at this rate.
        self.skipped = 0
        # Seconds spent saving fewer pictures because the drive was behind.
        self.backoff_s = 0.0
        self.rate_changes = []              # (seconds since the first picture, rate)
        self._t0 = None
        self._next = None                   # the next tick
        self._n = 0                         # pictures seen, for rate 0
        self._last_t = None  # the time of the previous picture

    @staticmethod
    def clean(rate):
        """The rate as a number: 0 for 'every picture', otherwise pictures per second (never negative)."""
        try:
            # The rate as a number.
            r = float(rate)
        except (TypeError, ValueError):
            # Not a number: use the default rate.
            return float(DEFAULT_RATE)
        # Never below 0.
        return max(r, 0.0)

    def settings(self):
        # The rate, the list of choices and the levels at which the drive counts as behind, for meta.json.
        return dict(rate=self.rate, rate_choices=list(RATE_CHOICES), backoff_at=list(BACKOFF_AT))

    def set_rate(self, rate, t=None):
        # The new rate as a number.
        rate = self.clean(rate)
        # Only when it really changed.
        if rate != self.rate:
            self.rate = rate
            self._next = None               # the ticks start again from the next picture
            self._n = 0
            # Note the change: seconds since the first picture (None if not known yet) and the new rate.
            self.rate_changes.append((None if self._t0 is None or t is None else round(t - self._t0, 3), rate))

    def next_choice(self):
        """The rate after this one in RATE_CHOICES (a rate typed on the command line that is not in the list goes to the first)."""
        # The rate is in the list...
        if self.rate in RATE_CHOICES:
            # ...so give the next one, wrapping round to the start.
            return float(RATE_CHOICES[(RATE_CHOICES.index(self.rate) + 1) % len(RATE_CHOICES)])
        # Not in the list: go to the first one.
        return float(RATE_CHOICES[0])

    def _keep(self, t, reason):
        # Count one more picture saved for this reason.
        self.counts[reason] = self.counts.get(reason, 0) + 1
        # Yes, save it.
        return True, reason

    def decide(self, t, fill=0.0):
        """(save, reason) for the picture that arrived at time t."""
        # How much to slow down: 1 is normal, 2 when the drive is falling behind, 4 when it is far behind.
        slow = 1 if fill < BACKOFF_AT[0] else (2 if fill < BACKOFF_AT[1] else 4)
        # While slowed down, add the time since the last picture to backoff_s.
        if self._last_t is not None and slow > 1:
            self.backoff_s += max(t - self._last_t, 0.0)
        # Remember this picture's time.
        self._last_t = t
        # Is this the first picture?
        first = self._t0 is None
        # The first picture starts the clock.
        if first:
            self._t0 = t
        if self.rate <= 0:                  # every picture (every 2nd or 4th while the drive is behind)
            # Count the pictures seen.
            self._n += 1
            # When slowed down, keep only every 2nd or 4th.
            if (self._n - 1) % slow:
                self.skipped += 1
                # Not this one.
                return False, ""
            # Save it.
            return self._keep(t, "first" if first else "all")
        # The seconds between saved pictures (longer when slowed down).
        interval = slow / self.rate
        # The first picture, or the next tick has come: save this one.
        if self._next is None or t >= self._next:
            # The time of the tick after this one.
            nxt = (t if self._next is None else self._next) + interval
            self._next = nxt if nxt > t else t + interval       # a stall (or a change of rate) never makes up for lost time
            # Save it.
            return self._keep(t, "first" if first else "rate")
        # Not time yet: skip this picture.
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
        # The folder's name: the date and time now.
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        # This recording's folder.
        self.dir = os.path.join(root, stamp)
        n = 2
        while os.path.exists(self.dir):              # two recordings in the same second never share a folder
            self.dir = os.path.join(root, f"{stamp}_{n}")
            n += 1
        # Make the folder, with the pictures folder inside it.
        os.makedirs(os.path.join(self.dir, fmt.FRAMES_DIR))
        # The settings and calibration for meta.json.
        self.meta = meta
        # The JPEG quality of the saved pictures.
        self.quality = int(quality)
        self.rate = rate or PictureRate(0)           # which pictures are saved; the default here is every one (the Recorder passes its own)
        # The most compressed picture data allowed to wait for the drive.
        self.budget = int(budget_bytes)
        # When the recording began.
        self.t_start = now()
        # Put the start time into meta.json's rd block...
        self.meta.setdefault("rd", {})["started"] = datetime.datetime.now().isoformat(timespec="seconds")
        # ...the Pi's clock at the start...
        self.meta["rd"]["pi_clock_at_start"] = self.t_start
        # ...and the plain system clock, for comparison.
        self.meta["rd"]["system_clock_at_start"] = time.time()
        # Write meta.json now (it is written again when the recording ends).
        self._write_meta()
        # The list of saved pictures (frames.csv).
        self._csv = open(os.path.join(self.dir, fmt.FRAMES_CSV), "w", newline="")
        # Its column names.
        self._csv.write("idx,time_unix,file,reason,turn_deg,change\n")
        # The file that holds the LiDAR and IMU packets (udp.bin).
        self._udp = fmt.UdpLogWriter(os.path.join(self.dir, fmt.UDP_FILE))
        # Camera pictures waiting to be compressed.
        self.rq = queue.Queue(maxsize=frame_queue)
        # Compressed pictures waiting to be written.
        self.wq = queue.Queue()
        # Packets waiting to be written.
        self.uq = queue.Queue(maxsize=udp_queue)
        # Guards the count of waiting bytes, which two threads change.
        self._lock = threading.Lock()
        # Bytes of compressed pictures waiting for the drive.
        self._wait_bytes = 0
        # Pictures handed to this recording.
        self.frames_seen = 0
        # Pictures written to the drive.
        self.frames_saved = 0
        self.frames_skipped = 0          # not wanted at the chosen rate
        self.frames_dropped = 0          # wanted but lost because the drive could not keep up
        self.frames_failed = 0           # not saved because compressing or writing failed
        # Packets lost because their queue was full.
        self.udp_dropped = 0
        # Packets written to the drive.
        self.udp_written = 0
        # Bytes of pictures written.
        self.bytes = 0
        # When something was last dropped (the screen warns for 5 seconds after).
        self.last_drop_t = 0.0
        self.phase = "recording"         # recording -> writing -> syncing -> done
        # Whether the final flush to the drive worked.
        self.synced = False
        # How long that flush took.
        self.flush_seconds = None
        # The number of the last picture file.
        self._idx = 0
        # Set once close() has run.
        self._closed = False
        self.t_stop = None                  # when the pictures and packets stopped coming in (STOP), as opposed to when the saving ended
        # The three threads: compressing pictures, writing pictures and writing packets.
        self._te = threading.Thread(target=self._run_encode, daemon=True)
        self._tf = threading.Thread(target=self._run_frames, daemon=True)
        self._tu = threading.Thread(target=self._run_udp, daemon=True)
        # Start them.
        self._te.start()
        self._tf.start()
        self._tu.start()

    def _write_meta(self):
        # Write to a temporary file first...
        tmp = os.path.join(self.dir, fmt.META_FILE + ".tmp")
        with open(tmp, "w") as f:
            json.dump(self.meta, f, indent=2)
        # ...then swap it in, so meta.json is never half-written.
        os.replace(tmp, os.path.join(self.dir, fmt.META_FILE))

    def mark_stopped(self):
        """Notes the moment nothing more is coming in.  The recording time in meta.json ends here: what follows (the camera report, writing out
        what is waiting, the sync to the stick) is saving, and can take far longer than the recording did."""
        # Only the first call counts.
        if self.t_stop is None:
            self.t_stop = now()
        return self.t_stop

    def add_frame(self, t, frame):
        # Count the picture.
        self.frames_seen += 1
        try:
            # Hand it to the compressing thread without waiting.
            self.rq.put_nowait((t, frame))
            return True
        except queue.Full:                           # the compressing is not keeping up (it should: this is a sign the Pi is overloaded)
            self.frames_dropped += 1
            self.last_drop_t = now()
            return False

    def add_udp(self, t, data):
        try:
            # Hand the packet to the writing thread without waiting.
            self.uq.put_nowait((t, data))
            return True
        except queue.Full:
            # The queue is full: count the packet as dropped.
            self.udp_dropped += 1
            self.last_drop_t = now()
            return False

    def waiting_bytes(self):
        return self._wait_bytes

    def fill(self):
        """How full the room for waiting pictures is, 0..1."""
        # The fuller of two: the waiting bytes against the budget, and the raw queue against its size.
        return max(self._wait_bytes / max(self.budget, 1), self.rq.qsize() / max(self.rq.maxsize, 1))

    def pending(self):
        # Everything still waiting: pictures to compress, pictures to write and packets.
        return self.rq.qsize() + self.wq.qsize() + self.uq.qsize()

    def _run_encode(self):
        # Runs until it is told to finish.
        while True:
            # The next picture (waits until there is one).
            item = self.rq.get()
            # None is the signal to finish...
            if item is None:
                # ...which is passed on to the writing thread.
                self.wq.put(None)
                break
            # The picture and the time it arrived.
            t, frame = item
            try:
                # Ask the picture rate whether to save this one.
                save, reason = self.rate.decide(t, self.fill())
            except Exception as e:      # noqa: BLE001  (a fault in the rule must never cost a picture)
                log(f"picture rule: {e}")
                # Keep the picture anyway.
                save, reason = True, "rule-error"
            # Not wanted at this rate: count it and move on.
            if not save:
                self.frames_skipped += 1
                continue
            try:
                # Compress it to JPEG.
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if not ok:
                    raise OSError("imencode returned False")
                # The compressed bytes.
                data = buf.tobytes()
            except Exception as e:      # noqa: BLE001
                # Count it as failed and carry on with the next one.
                self.frames_failed += 1
                log(f"picture could not be compressed: {e}")
                continue
            # Check that there is room in the waiting budget.
            with self._lock:
                room = self._wait_bytes + len(data) <= self.budget
                if room:
                    # Reserve the space.
                    self._wait_bytes += len(data)
            # No room: drop the picture and count it.
            if not room:
                self.frames_dropped += 1
                self.last_drop_t = now()
                continue
            # Hand it to the writing thread.
            self.wq.put((t, data, reason))

    def _write_picture(self, path, data):
        # Write the picture's bytes to its file.
        with open(path, "wb") as f:
            f.write(data)

    def _run_frames(self):
        # When the list of pictures was last flushed.
        last_flush = time.monotonic()
        while True:
            # The next compressed picture (waits until there is one).
            item = self.wq.get()
            # The signal to finish.
            if item is None:
                break
            # The time it arrived, its bytes and why it was kept.
            t, data, reason = item
            # The next picture number.
            self._idx += 1
            # Its file name, such as frames/000001.jpg.
            name = f"{fmt.FRAMES_DIR}/{self._idx:06d}.jpg"
            try:
                # Write it to the drive.
                self._write_picture(os.path.join(self.dir, name), data)
                # Add its line to the list (the last two columns are always 0 here).
                self._csv.write(f"{self._idx},{t:.4f},{name},{reason},0.00,0.000\n")
                self.frames_saved += 1
                self.bytes += len(data)
            except Exception as e:      # noqa: BLE001  (one bad picture must not stop the others)
                self.frames_failed += 1
                log(f"picture {self._idx}: {e}")
            finally:
                with self._lock:
                    # Give its space back, whether or not it was written.
                    self._wait_bytes -= len(data)
            # About once a second, flush the list to the drive.
            if time.monotonic() - last_flush > 1.0:
                try:
                    self._csv.flush()
                except OSError:
                    pass
                last_flush = time.monotonic()

    def _run_udp(self):
        # When the packet file was last flushed and last synced.
        last_flush = last_sync = time.monotonic()
        while True:
            try:
                # The next packet, waiting at most half a second.
                item = self.uq.get(timeout=0.5)
            except queue.Empty:
                # None came: go on to the flush check.
                item = False
            # The signal to finish.
            if item is None:
                break
            # A real packet: write it.
            if item is not False:
                try:
                    # Write the time and the packet.
                    self._udp.write(*item)
                    self.udp_written += 1
                except OSError as e:
                    log(f"udp.bin: {e}")
            # The time now.
            t_now = time.monotonic()
            # Every half second, flush the file...
            if t_now - last_flush > 0.5:
                try:
                    # ...and every 2 seconds also ask the system to write it to the drive.
                    self._udp.flush(sync=t_now - last_sync > 2.0)
                except OSError:
                    pass
                last_flush = t_now
                if t_now - last_sync > 2.0:
                    last_sync = t_now

    def close(self, extra=None):
        """Waits until everything handed over is on the drive (no time limit: what was counted is saved), writes the end of meta.json and
        asks the system to flush the drive.  Only after that (phase 'done', synced True) is it safe to pull the drive."""
        # Only once.
        if self._closed:
            return
        # Mark it as closed.
        self._closed = True
        # Note when the recording stopped.
        self.mark_stopped()
        # The screen shows SAVING.
        self.phase = "writing"
        # Tell the threads to finish once everything already waiting is done.
        self.rq.put(None)
        self.uq.put(None)
        # Wait until all three threads have finished.
        self._te.join()
        self._tf.join()
        self._tu.join()
        # Now the drive is being flushed.
        self.phase = "syncing"
        try:
            # Close the list of pictures.
            self._csv.close()
        except OSError:
            pass
        # Close the packet file.
        self._udp.close()
        # The recording block of meta.json.
        rd = self.meta["rd"]
        # The picture rate, for its counts.
        tr = self.rate
        seconds = round(self.t_stop - self.t_start, 3)            # how long it recorded; camera_pictures_per_second is pictures over this
        # Add the end time and the totals: pictures, packets, bytes, drops and rates.
        rd.update(ended=datetime.datetime.now().isoformat(timespec="seconds"), seconds=seconds, saving_seconds=round(now() - self.t_stop, 3),
                  pictures_seen=self.frames_seen, pictures_saved=self.frames_saved, pictures_skipped_by_rate=self.frames_skipped,
                  pictures_dropped_drive_too_slow=self.frames_dropped, pictures_failed=self.frames_failed, udp_records=self.udp_written,
                  udp_dropped_queue_full=self.udp_dropped, bytes_pictures=self.bytes, bytes_udp=self._udp.bytes,
                  camera_pictures_per_second=round(self.frames_seen / seconds, 2) if seconds > 0 else None,
                  picture_rate_at_end=tr.rate, saved_because=dict(tr.counts), rate_changes=list(tr.rate_changes),
                  rate_backoff_seconds=round(tr.backoff_s, 2))
        # Add the extra items the recorder gave.
        if extra:
            rd.update(extra)
        try:
            # Write the finished meta.json.
            self._write_meta()
        except OSError as e:
            log(f"meta.json: {e}")
        # When the flush started.
        t_sync = now()
        # Ask the system to write everything to the drive.
        self.synced = sync_drive()
        self.flush_seconds = round(now() - t_sync, 3)       # not in meta.json (it was written before the flush, so that the flush saves it too): it goes to the log
        # Finished: it is safe to pull the drive now.
        self.phase = "done"


# ---------------------------------------------------------------------------------------------------------------------------
# What comes in
# ---------------------------------------------------------------------------------------------------------------------------

class UdpListener:
    """Receives the L2's UDP datagrams.  Each is stamped with the Pi's clock the moment it is read and handed to `sink` untouched.
    Also counts packets and gaps in the packet counter, for the screen."""

    def __init__(self, local_ip="0.0.0.0", local_port=6201):
        # A UDP socket.
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # A 4 MB receive buffer, so that bursts of packets are not lost.
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        try:
            # Listen on the LiDAR's port.
            self.sock.bind((local_ip, local_port))
        except OSError:
            # The port is taken: let go of the socket and pass the error on.
            self.sock.close()
            raise
        # Wake up every 0.3 seconds to check whether to stop.
        self.sock.settimeout(0.3)
        # The port really in use.
        self.port = self.sock.getsockname()[1]
        # Where packets go: a function taking (time, packet), set while recording.
        self.sink = None
        # Packets received, by type (points and IMU).
        self.count = {fmt.TYPE_POINT: 0, fmt.TYPE_IMU: 0}
        # Packets missed, by type, worked out from the counter in each packet.
        self.lost = {fmt.TYPE_POINT: 0, fmt.TYPE_IMU: 0}
        # Packets of any other kind.
        self.other = 0
        # The last counter value seen of each type.
        self._last_seq = {}
        # When a packet last arrived.
        self.last_t = 0.0
        self._running = False
        self._th = None

    def start(self):
        self._running = True
        # Receive in a background thread.
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def stop(self):
        # Ask the thread to stop.
        self._running = False
        if self._th:
            # Wait for it, at most 1.5 seconds.
            self._th.join(timeout=1.5)
        self.sock.close()

    def _run(self):
        while self._running:
            try:
                # The next packet.
                data, _ = self.sock.recvfrom(4096)
            except socket.timeout:
                # Nothing came: go round again.
                continue
            except OSError:
                # The socket was closed: stop.
                break
            # Stamp the packet with the clock at once.
            t = now()
            # Read its type, counter and time stamp.
            info = fmt.peek(data)
            # Not a packet of a known kind: count it and move on.
            if info is None:
                self.other += 1
                continue
            # The type, the counter and the packet's own time stamp.
            ptype, seq, _stamp = info
            # A points or IMU packet.
            if ptype in self.count:
                # Count it.
                self.count[ptype] += 1
                # Note when it arrived.
                self.last_t = t
                # Look for gaps in the counter.
                if seq is not None:
                    # The previous counter of this type.
                    prev = self._last_seq.get(ptype)
                    # A jump of more than 1 (but not an absurd one) means packets were missed.
                    if prev is not None and 1 < ((seq - prev) & 0xFFFFFFFF) < 1_000_000:
                        # Count the missing ones.
                        self.lost[ptype] += ((seq - prev) & 0xFFFFFFFF) - 1
                    # Remember this counter.
                    self._last_seq[ptype] = seq
                # Take a copy, so that it cannot change between the check and the call.
                sink = self.sink
                if sink is not None:
                    # Hand the packet over untouched, with its time.
                    sink(t, data)
            else:
                self.other += 1

    def alive(self, within=1.0):
        # True when a packet came within the last second (or `within` seconds).
        return (now() - self.last_t) < within


class CameraThread:
    """Reads the camera as fast as it delivers and stamps each picture the moment read() returns (Pi clock).  `opener(idx)` returns
    something with read() and release(), or None."""

    def __init__(self, opener, index=None, size=None, scan=range(16)):
        # The function that opens a camera.
        self.opener = opener
        # The camera number wanted (None: the first that works).
        self.index = index
        # The picture size the calibration is for.
        self.size = size
        # The camera numbers to try when none is chosen.
        self.scan = list(scan)
        # The open camera.
        self.cap = None
        self.latest = None               # (t, frame)
        # Pictures read so far.
        self.count = 0
        # Where pictures go: a function taking (time, picture), set while recording.
        self.sink = None
        # A warning when the camera's picture size is not the one in the calibration.
        self.size_mismatch = None
        self._running = False
        self._th = None
        # When a camera was last tried.
        self._try_t = 0.0
        # A request to change to another camera (made by next_camera).
        self.switch_to = None
        self.props = {}                  # what OpenCV says the camera is set to (camera_properties), read here between pictures, never from another thread
        # When the settings were last read.
        self._props_t = 0.0

    def start(self):
        self._running = True
        # Read the camera in a background thread.
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def stop(self):
        # Ask the thread to stop.
        self._running = False
        if self._th:
            # Wait for it, at most 3 seconds.
            self._th.join(timeout=3.0)
        if self.cap is not None:
            # Let go of the camera.
            self.cap.release()
            self.cap = None

    def next_camera(self):
        """Asks the camera thread to move on to the next /dev/video."""
        # The number after this one (0 to 15), wrapping round.
        self.switch_to = ((self.index if self.index is not None else -1) + 1) % 16

    def _open(self, order):
        # Try each camera number in turn.
        for idx in order:
            # Open it.
            cap = self.opener(idx)
            # It works: keep it.
            if cap is not None:
                self.cap, self.index = cap, idx
                # Read its settings now.
                self.props, self._props_t = camera_properties(cap), time.monotonic()
                log(f"Camera /dev/video{idx}")
                return True
        # None of them opened.
        return False

    def _run(self):
        while self._running:
            # A change of camera was asked for.
            if self.switch_to is not None:
                # Take the request.
                want, self.switch_to = self.switch_to, None
                # Put the old camera aside...
                old, self.cap = self.cap, None
                # ...and let go of it.
                if old is not None:
                    old.release()
                # Try from the wanted number up to 15, then from 0 up to it.
                order = list(range(want, 16)) + list(range(0, want))
                # None opened: say so in the log.
                if not self._open(order):
                    log("No other camera found")
                # There is no picture now.
                self.latest = None
                continue
            # No camera is open...
            if self.cap is None:
                # ...so try again, but no more than once every 2 seconds...
                if time.monotonic() - self._try_t > 2.0:
                    self._try_t = time.monotonic()
                    # (the same camera again, or the scan list)
                    self._open([self.index] if self.index is not None else self.scan)
                else:
                    # ...otherwise wait a moment.
                    time.sleep(0.05)
                continue
            # Wait for the next picture.
            ok, fr = self.cap.read()
            # Stamp it the moment it arrives.
            t = now()
            # The camera gave nothing: let go and reconnect.
            if not ok or fr is None:
                self.cap.release()
                self.cap = None
                self.latest = None
                log("Camera lost - reconnecting")
                continue
            # Compare the picture's size with the size the calibration is for.
            if self.size and (fr.shape[1], fr.shape[0]) != tuple(self.size):
                # Different: make a warning for the screen.
                self.size_mismatch = f"camera gives {fr.shape[1]}x{fr.shape[0]}, calibration is for {self.size[0]}x{self.size[1]}"
            # The same size: no warning.
            else:
                self.size_mismatch = None
            # Keep it as the newest picture.
            self.latest = (t, fr)
            # Count it.
            self.count += 1
            # Every 2 seconds, read the camera's settings again.
            if time.monotonic() - self._props_t > 2.0:
                self.props, self._props_t = camera_properties(self.cap), time.monotonic()
            # Take a copy of the receiver.
            sink = self.sink
            if sink is not None:
                # Hand the picture over (while recording).
                sink(t, fr)


def open_v4l2(width, height, fps=30):
    # The function that opens camera number idx.
    def opener(idx):
        # Open /dev/video<idx> through Linux's V4L2.
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        # There is no such camera.
        if not cap.isOpened():
            return None
        # Ask for compressed MJPG pictures...
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        # ...of this width...
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        # ...and height...
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # ...at this many a second...
        cap.set(cv2.CAP_PROP_FPS, fps)
        # ...keeping only one picture waiting in OpenCV's buffer.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Read one picture to check that it really works.
        ok, fr = cap.read()
        if not ok or fr is None:
            cap.release()
            return None
        # It works: hand it back.
        return cap
    # The function that opens a camera.
    return opener


# The settings to read: a name for each, and OpenCV's name for it.
CAMERA_PROPS = (("fps", "CAP_PROP_FPS"), ("auto_exposure", "CAP_PROP_AUTO_EXPOSURE"), ("exposure", "CAP_PROP_EXPOSURE"),
                ("gain", "CAP_PROP_GAIN"), ("brightness", "CAP_PROP_BRIGHTNESS"), ("auto_wb", "CAP_PROP_AUTO_WB"),
                ("autofocus", "CAP_PROP_AUTOFOCUS"))


def camera_properties(cap):
    """What OpenCV says the camera is set to (frame rate, exposure, gain ...), as numbers; what it cannot read is left out.  The numbers are
    the driver's own units (for exposure, usually 100 microseconds under V4L2).  {} for anything that is not a real capture."""
    # The camera's get() function, if it has one.
    get = getattr(cap, "get", None)
    # The settings found.
    out = {}
    # Not a real camera: there is nothing to read.
    if get is None:
        return out
    # Try each setting.
    for name, attr in CAMERA_PROPS:
        # OpenCV's number for it (this OpenCV may not have it).
        pid = getattr(cv2, attr, None)
        if pid is None:
            continue
        try:
            # Read it.
            out[name] = float(get(pid))
        except Exception:      # noqa: BLE001  (a camera that will not say is not a reason to stop)
            continue
    # The settings that could be read.
    return out


def v4l2_report(index, timeout=4.0):
    """The text v4l2-ctl gives for /dev/video<index>: every setting and control (with the exposure the camera is using now) and every
    picture format with the frame rates it offers.  Best effort: a note instead where v4l2-ctl is not installed."""
    # Find the v4l2-ctl program.
    exe = shutil.which("v4l2-ctl")
    # It is not installed: give a note instead.
    if exe is None:
        return "v4l2-ctl is not installed on this Pi (sudo apt install -y v4l-utils), so the camera's controls could not be listed.\n"
    # No camera is open.
    if index is None:
        return "no camera is open.\n"
    # The text, piece by piece.
    out = []
    # Two reports: every setting, then the formats with their frame rates.
    for args in (["--all"], ["--list-formats-ext"]):
        # The command to run.
        cmd = [exe, "-d", f"/dev/video{index}"] + args
        # Write the command above its output.
        out.append("$ " + " ".join(cmd))
        try:
            # Run it, giving up after the timeout.
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
            # Add what it printed, and its error text if there was any.
            out.append((r.stdout or "") + (("\n[stderr] " + r.stderr) if r.stderr.strip() else ""))
        # Could not run it: note why.
        except (OSError, subprocess.SubprocessError) as e:
            out.append(f"[could not run: {e}]")
    # All of it as one text.
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------------------------------------
# The recorder: sources + sessions, no screen
# ---------------------------------------------------------------------------------------------------------------------------

# Ties the LiDAR listener, the camera and the recording folders together (no screen).
class Recorder:
    def __init__(self, listener, camera, root, calibration, quality=92, range_m=None, fps=30, rate=DEFAULT_RATE, budget_bytes=WAITING_PICTURES_BYTES):
        # The LiDAR listener.
        self.rx = listener
        # The camera thread.
        self.cam = camera
        # The folder the recordings go in.
        self.root = root
        # The calibration fields for meta.json.
        self.calibration = calibration
        # The JPEG quality of the saved pictures.
        self.quality = quality
        # The dot range for meta.json.
        self.range_m = range_m or list(DEFAULT_RANGE)
        # The frame rate asked of the camera.
        self.fps = fps
        self.rate = PictureRate.clean(rate)               # pictures per second to save (0: every picture), also changed while recording
        # The room for compressed pictures waiting for the drive.
        self.budget_bytes = int(budget_bytes)
        # The recording in progress, or None.
        self.session = None
        self.finishing = []              # (session, thread)
        self.safe = False                # everything is on the drive and nothing is being recorded: the drive may be pulled
        self.last = None                 # the last recording that was saved: name, pictures, packets (for the phone page)
        # The message shown on the screen...
        self.msg = ""
        # ...and when it goes away.
        self.msg_until = 0.0
        # The free bytes on the drive.
        self.disk_free = free_bytes(root)
        # When the drive was last checked.
        self._disk_t = 0.0
        # The counts and rates per second of camera pictures, points and IMU, worked out in tick().
        self._rate = {"t": now(), "cam": 0, "pt": 0, "imu": 0, "cam_hz": 0.0, "pt_hz": 0.0, "imu_hz": 0.0}

    def flash(self, text, secs=4.0):
        # Show the text until secs have passed...
        self.msg, self.msg_until = text, now() + secs
        # ...and put it in the log.
        log(text)

    @property
    def recording(self):
        # True while a recording is in progress.
        return self.session is not None

    def set_rate(self, rate):
        """Pictures per second to save (0: every picture the camera gives), also while recording."""
        # Keep the new rate for the next recordings.
        self.rate = PictureRate.clean(rate)
        # A recording is running: tell it too.
        if self.session is not None:
            self.session.rate.set_rate(self.rate, now())
        # Show the new rate on the screen.
        self.flash("Saving every picture" if self.rate <= 0 else f"Saving {self.rate:g} pictures a second", 3)

    def next_rate(self):
        """The PICTURES button: on to the next rate in RATE_CHOICES."""
        # Work out the next rate in the list and use it.
        self.set_rate(PictureRate(self.rate).next_choice())

    def meta(self):
        # Start from the calibration fields.
        m = dict(self.calibration)
        # Add the time, the LiDAR note and the rd block: the format, the program, the camera's settings, the picture rate and the LiDAR port.
        m.update(created=datetime.datetime.now().isoformat(timespec="seconds"),
                 lidar_frame="Unitree L2, metres; p_cam = R @ p_lidar + t", camera_lag_s=0.0, depth_range_m=self.range_m,
                 rd=dict(format=fmt.FORMAT, program="gimble_rd_record.py", program_version=PROGRAM_VERSION,
                         gimble_app_version=version(),
                         camera=dict(device=self.cam.index, fourcc="MJPG", requested_fps=self.fps, jpeg_quality=self.quality,
                                     opencv_at_start=dict(self.cam.props)),
                         pictures=PictureRate(self.rate).settings(),
                         lidar=dict(port=self.rx.port),
                         note="raw recording: pictures, LiDAR and IMU packets; nothing is calculated (see rd_format.py)"))
        # The whole of meta.json's start.
        return m

    def start(self):
        # Already recording.
        if self.session is not None:
            return False
        # No LiDAR packets are coming: say so and refuse.
        if not self.rx.alive():
            self.flash("No LiDAR data - not recording", 5)
            return False
        # No camera picture yet: say so and refuse.
        if self.cam.latest is None:
            self.flash("No camera picture - not recording", 5)
            return False
        # Make the recordings folder if it is missing.
        os.makedirs(self.root, exist_ok=True)
        # Start a new recording folder with its three threads.
        s = RdSession(self.root, self.meta(), self.quality, budget_bytes=self.budget_bytes, rate=PictureRate(self.rate))
        # Copy the calibration and settings files into it.
        self._copy_calibration(s.dir)
        # Write the camera's info file in the background, so that starting is not held up.
        s.info_thread = threading.Thread(target=self._camera_info, args=(s, "when the recording started"), daemon=True)
        s.info_thread.start()
        # Note the packet counts now, so that this recording's own counts can be worked out at the end.
        self._base = dict(pt=self.rx.count[fmt.TYPE_POINT], imu=self.rx.count[fmt.TYPE_IMU], lost_pt=self.rx.lost[fmt.TYPE_POINT],
                          lost_imu=self.rx.lost[fmt.TYPE_IMU])
        # Now recording.
        self.session = s
        # The drive is not safe to pull.
        self.safe = False
        # From now on packets go to the recording...
        self.rx.sink = s.add_udp
        # ...and so do pictures.
        self.cam.sink = s.add_frame
        self.flash(f"Recording to {os.path.basename(s.dir)}")
        log(f"Session {s.dir}")
        # It started.
        return True

    def _camera_info(self, s, when):
        """Appends to camera_info.txt in the recording what the camera is set to and offers.  Exposure is the thing to read: if the camera
        lengthens it in dim light it cannot deliver 30 pictures a second."""
        try:
            # The text: a heading with the time, OpenCV's settings and then the v4l2-ctl report.
            text = f"===== {when} (Pi clock {now():.1f}) =====\nOpenCV (read within the last 2 s): {json.dumps(self.cam.props)}\n\n{v4l2_report(self.cam.index)}\n"
            # Add it to camera_info.txt.
            with open(os.path.join(s.dir, "camera_info.txt"), "a", encoding="utf-8") as f:
                f.write(text)
        except Exception as e:      # noqa: BLE001  (information only: it must never stop a recording)
            log(f"camera info: {e}")

    def _copy_calibration(self, folder):
        # A calibration folder inside the recording.
        os.makedirs(os.path.join(folder, "calibration"), exist_ok=True)
        # The settings files to copy.
        for name in ("camera_intrinsics.json", "camera_lens.json", "lidar_camera_extrinsics.json", "gimble_calibration.json", "gimble_settings.json"):
            # Where this one is.
            src = setting_path(name)
            # Skip the ones that are not there.
            if os.path.exists(src):
                try:
                    # Copy it.
                    shutil.copyfile(src, os.path.join(folder, "calibration", name))
                except OSError:
                    pass

    def stop(self, wait=True, reason=""):
        """Ends the recording.  wait=False saves the last pictures and packets in the background (poll_finishing says when done).
        reason: why it stopped by itself (shown on the screen and written to meta.json)."""
        # Take the recording out, so that nothing more is recorded.
        s, self.session = self.session, None
        # Stop sending packets to it...
        self.rx.sink = None
        # ...and pictures.
        self.cam.sink = None
        # There was no recording.
        if s is None:
            return None
        # Note when the recording stopped.
        s.mark_stopped()
        # For meta.json: how many packets came in during this recording and how many were missed.
        extra = dict(lidar_packets_seen=self.rx.count[fmt.TYPE_POINT] - self._base["pt"], imu_packets_seen=self.rx.count[fmt.TYPE_IMU] - self._base["imu"],
                     lidar_lost_by_counter=self.rx.lost[fmt.TYPE_POINT] - self._base["lost_pt"],
                     imu_lost_by_counter=self.rx.lost[fmt.TYPE_IMU] - self._base["lost_imu"])
        # Say why it stopped by itself.
        if reason:
            extra["stopped_because"] = reason
        # Keep it for the message at the end.
        s.stop_reason = reason
        # Finish the saving in a thread of its own (not a daemon, so the program waits for it).
        th = threading.Thread(target=self._finish, args=(s, extra), daemon=False)
        # Keep track of it.
        self.finishing.append((s, th))
        # Start it.
        th.start()
        # Show how many items are still waiting to be saved.
        self.flash(f"{reason + ' - s' if reason else 'S'}topped, saving {s.pending()} items...", 10 if reason else 4)
        # Wait here until the saving is finished (otherwise it carries on in the background).
        if wait:
            th.join()
            # Update the status.
            self.poll_finishing()
        # The recording that was stopped.
        return s

    def _finish(self, s, extra):
        # The thread writing the camera info from the start, if there is one.
        th = getattr(s, "info_thread", None)
        if th is not None:
            # Wait for it, at most 6 seconds.
            th.join(timeout=6.0)
        # Add the camera's settings at the end.
        self._camera_info(s, "when the recording ended")
        # Keep them for meta.json too.
        extra["camera_opencv_at_end"] = dict(self.cam.props)
        # Write everything out and flush the drive (this can take a while).
        s.close(extra)
        # Log a summary, with notes on skipped or dropped pictures and whether the drive flushed.
        log(f"Session {s.dir}: {s.frames_saved} pictures, {s.udp_written} packets saved"
            + (f", {s.frames_skipped} pictures not wanted at the chosen rate" if s.frames_skipped else "")
            + (f", {s.frames_dropped} pictures dropped (drive too slow)" if s.frames_dropped else "")
            + (f"; drive flushed in {s.flush_seconds:.1f} s" if s.synced else "; could not flush the drive"))

    def poll_finishing(self):
        # Look at each recording that is still being saved.
        for item in list(self.finishing):
            s, th = item
            # This one has finished...
            if not th.is_alive():
                # ...so take it off the list.
                self.finishing.remove(item)
                # Why it stopped, if it stopped by itself.
                why = getattr(s, "stop_reason", "")
                # Remember it for the phone page.
                self.last = dict(name=os.path.basename(s.dir), pictures=s.frames_saved, packets=s.udp_written)
                # Show how many pictures and packets were saved.
                self.flash((why + " - saved " if why else "Saved ") + f"{s.frames_saved} pictures and {s.udp_written} packets to {os.path.basename(s.dir)}",
                           12 if why else 6)
                # Nothing else is saving or recording...
                if not self.finishing and self.session is None:
                    # ...so the drive is safe to pull if the flush worked.
                    self.safe = bool(s.synced)

    def wait_all(self):
        # Wait for every saving to finish.
        for _s, th in list(self.finishing):
            th.join()
        # Update the status.
        self.poll_finishing()

    def tick(self):
        """Called about 10 times a second: rates for the screen and the disk check."""
        # The time now.
        t_now = now()
        # The rate counts.
        r = self._rate
        # Once a second, work out the rates.
        if t_now - r["t"] >= 1.0:
            # The seconds since last time.
            dt = t_now - r["t"]
            # The counts now.
            cam, pt, imu = self.cam.count, self.rx.count[fmt.TYPE_POINT], self.rx.count[fmt.TYPE_IMU]
            # New items divided by the seconds: items a second.
            r["cam_hz"], r["pt_hz"], r["imu_hz"] = (cam - r["cam"]) / dt, (pt - r["pt"]) / dt, (imu - r["imu"]) / dt
            # Remember this moment and its counts.
            r["t"], r["cam"], r["pt"], r["imu"] = t_now, cam, pt, imu
        # Every 2 seconds, check the free space.
        if t_now - self._disk_t > 2.0:
            self._disk_t = t_now
            # The free bytes now.
            self.disk_free = free_bytes(self.root)
            # Recording and nearly out of space: stop.
            if self.session is not None and self.disk_free < STOP_DISK:
                # Save what there is, in the background.
                self.stop(wait=False, reason="Drive is full")
        # Check whether any saving has finished.
        self.poll_finishing()

    def stats(self):
        # The recording in progress, if any.
        s = self.session
        # The rates.
        r = self._rate
        # The recordings still being saved.
        fin = [fs for fs, th in self.finishing if th.is_alive()]
        # The numbers for the screen and the phone page.
        d = dict(recording=s is not None, cam_hz=r["cam_hz"], pt_hz=r["pt_hz"], imu_hz=r["imu_hz"], lidar_ok=self.rx.alive(),
                 camera_ok=self.cam.latest is not None, free=self.disk_free, msg=self.msg if now() < self.msg_until else "",
                 lost_pt=self.rx.lost[fmt.TYPE_POINT], lost_imu=self.rx.lost[fmt.TYPE_IMU], size_mismatch=self.cam.size_mismatch,
                 saving=len(fin), saving_phase=(fin[0].phase if fin else ""), saving_left=sum(fs.pending() for fs in fin),
                 safe=self.safe and not fin and s is None, rate=self.rate)
        # While recording, add the recording's numbers too.
        if s is not None:
            d.update(seconds=now() - s.t_start, frames=s.frames_saved, frames_dropped=s.frames_dropped, queue=s.pending(),
                     udp_dropped=s.udp_dropped, mb=(s.bytes + s._udp.bytes) / 1e6, recent_drop=now() - s.last_drop_t < 5.0,
                     failed=s.frames_failed, name=os.path.basename(s.dir), queue_frac=s.fill(), seen=s.frames_seen,
                     throttled=s.fill() >= BACKOFF_AT[0])
        # All the numbers.
        return d

    @staticmethod
    def warnings(st):
        """The warnings for a stats() dict (the screen draws them in orange, the phone page shows them in an amber bar)."""
        # The warning texts.
        warn = []
        # Pictures were lost because the drive could not keep up.
        if st["recording"] and (st["recent_drop"] or st["frames_dropped"]):
            warn.append(f"DRIVE TOO SLOW: {st['frames_dropped']} pictures dropped" + (f", {st['udp_dropped']} packets" if st["udp_dropped"] else ""))
        # The rate has been cut to keep up.
        if st["recording"] and st["throttled"]:
            warn.append("drive is slow: saving fewer pictures a second to keep up")
        # Getting full, but not yet cutting the rate.
        elif st["recording"] and st["queue_frac"] > 0.6:
            warn.append("drive is falling behind")
        # The camera's picture size differs from the calibration's.
        if st["size_mismatch"]:
            warn.append(st["size_mismatch"])
        # Some pictures could not be written.
        if st["recording"] and st["failed"]:
            warn.append(f"{st['failed']} pictures could not be written")
        # Space is low (checked while not recording).
        if not st["recording"] and st["free"] < LOW_DISK:
            warn.append("drive nearly full")
        # The list of warnings.
        return warn

    @staticmethod
    def preview_allowance(st):
        """(pictures a second the phone's preview may have now, why it has none or fewer) for a stats() dict.  The preview is the first thing
        to give way: it is only for lining up the shot, so it never takes anything from the recording or from saving."""
        # No picture: no preview.
        if not st["camera_ok"]:
            return 0.0, "No camera picture"
        # Saving: no preview.
        if st["saving"]:
            return 0.0, "Preview paused while saving"
        # While recording the preview is slower.
        if st["recording"]:
            # How full the room for waiting pictures is.
            fill = st.get("queue_frac", 0.0)
            # Far behind: no preview.
            if fill >= BACKOFF_AT[1]:
                return 0.0, "Preview paused: the drive is falling behind"
            # Falling behind: the slowest preview.
            if fill >= BACKOFF_AT[0]:
                return PREVIEW_HZ_BUSY, "Preview slowed: the drive is falling behind"
            # The usual rate while recording.
            return PREVIEW_HZ_RECORDING, ""
        # Not recording: the full rate.
        return PREVIEW_HZ, ""

    def preview_frame(self):
        """(Pi time, picture) of the camera's newest picture, or None: what the phone's preview is made from.  The screen loop calls this.
        The camera thread hands over a new array for every picture and never changes one afterwards, so reading it here is safe."""
        # The newest picture and its time.
        return self.cam.latest

    def phone_status(self):
        """What the phone page shows (plain numbers and text only).  rd_phone.PhoneLink asks for this from the screen loop, so the web
        thread never touches the live recorder."""
        # The numbers.
        st = self.stats()
        # Which state the phone page shows: recording, saving, safe or ready.
        if st["recording"]:
            state = "recording"
        elif st["saving"]:
            state = "saving"
        elif st["safe"]:
            state = "safe"
        else:
            state = "ready"
        # The reasons it cannot start now.
        problems = []
        # Only checked when not recording.
        if not st["recording"]:
            if not st["lidar_ok"]:
                problems.append("No LiDAR data")
            if not st["camera_ok"]:
                problems.append("No camera picture")
        # How fast the preview may go, and why not if it is held back.
        hz, why = self.preview_allowance(st)
        # The numbers and texts for the page, all plain values.
        out = dict(state=state, can_start=(not st["recording"] and not problems), problems=problems, warnings=self.warnings(st),
                   preview_hz=hz, preview_why=why,
                   rate=round(float(st["rate"]), 2), msg=st["msg"], cam_hz=round(st["cam_hz"], 1), pt_hz=round(st["pt_hz"], 1),
                   imu_hz=round(st["imu_hz"], 1), lidar_ok=bool(st["lidar_ok"]), camera_ok=bool(st["camera_ok"]), lost_pt=int(st["lost_pt"]),
                   lost_imu=int(st["lost_imu"]), free=int(st["free"]), saving_phase=st["saving_phase"], saving_left=int(st["saving_left"]),
                   last=self.last)
        # While recording, add the recording's numbers.
        if st["recording"]:
            out.update(seconds=round(st["seconds"], 1), frames=int(st["frames"]), seen=int(st["seen"]), mb=round(st["mb"], 1),
                       queue=int(st["queue"]), name=st["name"])
        # What the phone page shows.
        return out


# ---------------------------------------------------------------------------------------------------------------------------
# The screen
# ---------------------------------------------------------------------------------------------------------------------------

def shadow_text(img, text, org, scale=0.55, color=TXT):
    """Text with a dark edge (the same text drawn a pixel to each side: in OpenCV 5 a thicker stroke would also be wider)."""
    # The text's starting point.
    x, y = org
    # Draw dark copies of the text, one pixel away in every direction...
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            # ...but not the middle position.
            if dx or dy:
                # One dark copy.
                cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    # The text itself on top, in its colour.
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def fmt_s(x):
    # Whole seconds.
    x = int(x)
    # Seconds as minutes:seconds.
    return f"{x // 60:d}:{x % 60:02d}"


class Screen:
    PANEL_W = 150  # the button panel's width, in pixels
    BTN_H = 62  # a button's height

    def __init__(self, recorder, size=(800, 480), phone=None):
        # The recorder this screen shows and controls.
        self.rec = recorder
        # The screen's width and height.
        self.sw, self.sh = size
        # Set to False to end the loop.
        self.running = True
        # Until when a second tap on QUIT will really quit.
        self.quit_armed = 0.0
        self.phone = phone                  # an rd_phone.PhoneLink, or None: no PHONE button
        self.show_phone = False             # the QR code is on the screen
        # When the recorder's clock last ran.
        self._last_tick = 0.0
        # Each button's name and its rectangle (x, y, width, height).
        self.buttons = {}
        # Place the buttons.
        self.layout()

    def layout(self):
        # The buttons' left edge: 8 pixels in from the panel's edge.
        x = self.sw - self.PANEL_W + 8
        # Their width: the panel less 8 pixels each side.
        w = self.PANEL_W - 16
        # Their height.
        h = self.BTN_H
        # REC / STOP (twice as tall), the pictures rate and the camera button, stacked down the panel.
        self.buttons = {"rec": (x, 10, w, h * 2), "rate": (x, 20 + h * 2, w, h), "cam": (x, 30 + h * 3, w, h)}
        # The PHONE button only exists when there is phone control.
        if self.phone is not None:
            self.buttons["phone"] = (x, 40 + h * 4, w, h)
        # QUIT at the bottom.
        self.buttons["quit"] = (x, self.sh - h - 10, w, h)

    def label(self, key, st):
        if key == "rec":
            # STOP (red) while recording, otherwise REC (green).
            return ("STOP", BTN_RED) if st["recording"] else ("REC", BTN_GREEN)
        if key == "rate":
            # The button shows the rate: ALL PICTURES, or for example 8 PICS/S.
            return ("ALL PICTURES", (150, 90, 30)) if st["rate"] <= 0 else (f"{st['rate']:g} PICS/S", (150, 110, 40))
        if key == "cam":
            return "NEXT CAMERA", BTN_BG
        if key == "phone":
            # Lit up while the QR code is showing.
            return ("PHONE", (200, 130, 30)) if self.show_phone else ("PHONE", BTN_BG)
        # TAP AGAIN while a second tap is awaited, otherwise QUIT.
        return ("TAP AGAIN", (0, 130, 220)) if now() < self.quit_armed else ("QUIT", BTN_BG)

    def hit(self, x, y):
        # Check each button's rectangle.
        for k, (bx, by, bw, bh) in self.buttons.items():
            # The point is inside this one.
            if bx <= x < bx + bw and by <= y < by + bh:
                return k
        # No button was hit.
        return None

    def press(self, key):
        r = self.rec
        # PHONE shows or hides the QR code.
        if key == "phone":
            self.show_phone = not self.show_phone
            return
        self.show_phone = False             # any other button closes the QR code
        # REC / STOP: stop if recording, otherwise start.
        if key == "rec":
            if r.recording:
                r.stop(wait=False)
            else:
                r.start()
        # Go on to the next picture rate.
        elif key == "rate":
            r.next_rate()
        # Go on to the next camera.
        elif key == "cam":
            r.cam.next_camera()
        # Quit.
        elif key == "quit":
            # While recording, the first tap only asks for a second one within 3 seconds.
            if r.recording and now() >= self.quit_armed:
                self.quit_armed = now() + 3.0
                r.flash("Recording - tap QUIT again to stop and quit", 3)
            else:
                # End the loop (a recording still running is saved when the program ends).
                self.running = False

    def on_mouse(self, event, x, y, _flags=0, _param=None):
        # A tap or left click.
        if event == cv2.EVENT_LBUTTONDOWN:
            # Which button it landed on.
            k = self.hit(x, y)
            if k:
                self.press(k)
            elif self.show_phone:           # a tap anywhere else closes the QR code
                self.show_phone = False

    def on_key(self, k):
        # Space or R: REC / STOP.
        if k in (32, ord("r")):
            self.press("rec")
        # M: change the pictures per second.
        elif k == ord("m"):
            self.press("rate")
        # P: show or hide the QR code.
        elif k == ord("p") and self.phone is not None:
            self.press("phone")
        # Q or Esc: quit.
        elif k in (ord("q"), 27):
            self.press("quit")

    def compose(self):
        r = self.rec
        # The numbers to show.
        st = r.stats()
        # A dark grey picture the size of the screen.
        canvas = np.full((self.sh, self.sw, 3), 30, np.uint8)
        # The area left of the panel, for the camera picture.
        vw, vh = self.sw - self.PANEL_W, self.sh
        # The camera's newest picture.
        latest = r.cam.latest
        if latest is not None:
            fr = latest[1]
            # How much to shrink it to fit.
            s = min(vw / fr.shape[1], vh / fr.shape[0])
            # Its size on the screen.
            w, h = int(fr.shape[1] * s), int(fr.shape[0] * s)
            # Shrink it.
            small = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            # Where it goes, to centre it.
            x0, y0 = (vw - w) // 2, (vh - h) // 2
            # Paste it in.
            canvas[y0:y0 + h, x0:x0 + w] = small
        else:
            # No picture yet: say so.
            shadow_text(canvas, "NO CAMERA", (vw // 2 - 60, vh // 2), 0.8, (0, 120, 255))
        # the numbers
        # The first line of text; each later line goes a little lower.
        y = 22
        # The top line says what is happening: recording, saving, safe or ready.
        if st["recording"]:
            shadow_text(canvas, f"REC {fmt_s(st['seconds'])}   {st['name']}", (10, y), 0.6, (80, 80, 255))
        elif st["saving"]:
            # Past the writing: now the drive is being flushed.
            if st["saving_phase"] == "syncing":
                shadow_text(canvas, "WRITING TO THE DRIVE - do not pull it yet", (10, y), 0.6, (0, 160, 255))
            else:
                shadow_text(canvas, f"SAVING ({st['saving_left']} left) - do not pull the drive", (10, y), 0.6, (0, 160, 255))
        elif st["safe"]:
            shadow_text(canvas, "SAFE TO REMOVE THE DRIVE", (10, y), 0.65, (90, 230, 90))
        else:
            shadow_text(canvas, "READY - raw recording, nothing is calculated here", (10, y), 0.55)
        # The next line.
        y += 22
        # The camera's rate (and pictures saved out of seen, while recording); orange when there is no picture.
        shadow_text(canvas, f"camera {st['cam_hz']:4.1f}/s" + (f"   saved {st['frames']} of {st['seen']}" if st["recording"] else ""), (10, y), 0.5,
                    TXT if st["camera_ok"] else (0, 120, 255))
        y += 20
        # The chosen rate in words.
        said = "every one" if st["rate"] <= 0 else f"{st['rate']:g} a second"
        # The rate (with a hint on how to change it when not recording).
        shadow_text(canvas, f"pictures: {said}" + ("" if st["recording"] else "   (PICS/S button or M key)"), (10, y), 0.5)
        y += 20
        # The LiDAR's packet rate and the number lost; orange when none arrive.
        shadow_text(canvas, (f"LiDAR {st['pt_hz']:4.0f}/s   lost {st['lost_pt']}" if st["lidar_ok"] else "NO LIDAR DATA"), (10, y), 0.5,
                    TXT if st["lidar_ok"] else (0, 120, 255))
        y += 20
        # The same for the IMU.
        shadow_text(canvas, f"IMU   {st['imu_hz']:4.0f}/s   lost {st['lost_imu']}", (10, y), 0.5, TXT if st["imu_hz"] > 1 or not st["lidar_ok"] else (0, 120, 255))
        y += 20
        # The free space on the drive...
        line = f"drive free {st['free'] / 1e9:.1f} GB"
        if st["recording"]:
            # ...with the amount written and waiting while recording.
            line += f"   written {st['mb']:.0f} MB   waiting {st['queue']}"
        # Orange when the space is low.
        shadow_text(canvas, line, (10, y), 0.5, TXT if st["free"] > LOW_DISK else (0, 120, 255))
        # A line about phone control.
        if self.phone is not None:
            y += 20
            # Its text, and whether all is well.
            text, ok = self.phone_line()
            shadow_text(canvas, text, (10, y), 0.5, TXT if ok else (0, 120, 255))
        # Each warning on its own line, in orange.
        for w_ in r.warnings(st):
            y += 22
            shadow_text(canvas, w_, (10, y), 0.55, (0, 120, 255))
        # The message goes along the bottom.
        if st["msg"]:
            shadow_text(canvas, st["msg"], (10, self.sh - 14), 0.55, (120, 255, 255))
        # The QR code covers the picture.
        if self.show_phone and self.phone is not None:
            self.draw_phone(canvas, vw)
        # the buttons
        # Draw each button:
        for key, (bx, by, bw, bh) in self.buttons.items():
            # its text and colour,
            text, col = self.label(key, st)
            # filled,
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), col, -1)
            # with a light outline,
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (200, 200, 200), 1)
            # REC / STOP in bigger text,
            scale = 1.0 if key == "rec" else 0.55
            # the text's width, so that it can be centred,
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            # and the text in the middle.
            cv2.putText(canvas, text, (bx + (bw - tw) // 2, by + bh // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, scale, TXT, 1, cv2.LINE_AA)
        # The finished screen picture.
        return canvas

    def service(self):
        """The work between two pictures of the screen: the recorder's clock (about 10 times a second) and the phone's commands."""
        # About ten times a second, run the recorder's clock.
        if now() - self._last_tick > 0.1:
            self._last_tick = now()
            self.rec.tick()
        # Handle the phone's commands.
        if self.phone is not None:
            self.phone.service(self.rec)

    def phone_line(self):
        """(text, ok): the status line about the phone control."""
        # The phone control.
        p = self.phone
        # The phone server did not start: say why.
        if p.port is None:
            return "phone control is off: " + (p.error or "not started"), False
        # The Pi's address on the network.
        addr = p.address()
        # The Pi is on no network.
        if addr is None:
            return "phone: the Pi is on no network (join the phone's hotspot)", False
        # The address, and whether a phone is connected.
        return f"phone {addr}:{p.port}" + ("   connected" if p.connected() else "   (PHONE button: QR code)"), True

    def draw_phone(self, canvas, vw):
        """The QR code over the picture: the phone scans it to open the page.  Where OpenCV cannot make one the address is written out."""
        # The phone control.
        p = self.phone
        # Cover the camera picture with plain dark grey.
        cv2.rectangle(canvas, (0, 0), (vw, self.sh), (30, 30, 30), -1)

        # Writes a line of text centred across the picture area.
        def centre(text, y, scale, color=TXT):
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            shadow_text(canvas, text, (max(4, (vw - tw) // 2), y), scale, color)

        # The heading.
        centre("Scan with your phone", 36, 0.9)
        # The page's address (it carries the key), if there is one.
        url = p.url() if p.port is not None else None
        # No phone control or no network: explain, and stop.
        if url is None:
            centre("Phone control is off" if p.port is None else "The Pi is on no network", 150, 0.8, (0, 160, 255))
            centre(p.error if p.port is None else "Join the phone's hotspot (or the Wi-Fi it is on), then press PHONE again.", 190, 0.5, (200, 200, 200))
            centre("Tap anywhere to close.", self.sh - 24, 0.5, (200, 200, 200))
            return
        # Where the QR code starts.
        y = 52
        # The QR code's squares (None if this OpenCV cannot make one).
        mods = rd_phone.qr_modules(url)
        # There is a code: draw it.
        if mods is not None:
            # The number of squares along one side.
            n = mods.shape[0]
            # The space it may fill, leaving room for the text below.
            avail = max(n, min(self.sh - y - 130, vw - 40))
            # The pixels per square (a whole number).
            scale = max(1, avail // n)
            # Dark squares on white, at that size.
            img = cv2.resize(np.where(mods, 0, 255).astype(np.uint8), (n * scale, n * scale), interpolation=cv2.INTER_NEAREST)
            # Turn it to colour and add a white border.
            img = cv2.copyMakeBorder(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            # Centre it.
            x0 = (vw - img.shape[1]) // 2
            # Paste it in.
            canvas[y:y + img.shape[0], x0:x0 + img.shape[1]] = img
            # Move down below it.
            y += img.shape[0] + 28
            # Write the address under it.
            centre(f"{p.address()}:{p.port}", y, 0.7)
        # No QR code possible.
        else:
            # Write out the address and key to type into the phone's browser.
            centre("This OpenCV cannot draw a QR code. Open this in the phone's browser:", y + 40, 0.5, (200, 200, 200))
            centre(f"{p.address()}:{p.port}", y + 80, 0.8)
            centre("/?k=" + p.key, y + 115, 0.7)
            y += 115
        # Notes at the bottom: the same network, the key's risk and how to close.
        centre("Phone and Pi on the same Wi-Fi or hotspot.", min(y + 26, self.sh - 40), 0.45, (200, 200, 200))
        centre("The code carries the key: whoever sees this screen can control the recorder.", min(y + 46, self.sh - 22), 0.45, (200, 200, 200))
        centre("Tap anywhere to close.", self.sh - 6, 0.45, (200, 200, 200))

    def run(self, windowed=False):
        # The window's name.
        win = "Gimble R&D record"
        # Make the window.
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        # In a window: the screen's size.
        if windowed:
            cv2.resizeWindow(win, self.sw, self.sh)
        # Otherwise fullscreen.
        else:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        # Send taps and clicks to on_mouse.
        cv2.setMouseCallback(win, self.on_mouse)
        # Use waitKeyEx when this OpenCV has it.
        waitkey = getattr(cv2, "waitKeyEx", cv2.waitKey)
        # The main loop.
        while self.running:
            # The recorder's clock and the phone's commands.
            self.service()
            # Draw the screen.
            cv2.imshow(win, self.compose())
            # Wait up to 30 ms for a key and act on it.
            self.on_key(waitkey(30) & 0xFF)
            # The window was closed: stop.
            if windowed and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        # Close the window.
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------------------------------------------------------------

def build_parser():
    # The command-line options; the help text is the description at the top of this file, and each option has its own help.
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
    # Read the command-line options.
    args = build_parser().parse_args(argv)
    # The camera file...
    intr = args.intrinsics or setting_path("camera_intrinsics.json")
    # ...and the alignment file: the ones named, otherwise the usual ones.
    ext = args.extrinsics or setting_path("lidar_camera_extrinsics.json")
    try:
        # Read the calibration for meta.json.
        cal = load_calibration(intr, ext)
    except (OSError, KeyError, ValueError) as e:
        # It cannot be read: say so and stop.
        log(f"Cannot read the camera calibration {intr}: {e}")
        sys.exit(f"Cannot read the camera calibration ({intr}): {e}\nRun Calibrate Camera (on the drive) first.")
    try:
        # Open the LiDAR's port.
        rx = UdpListener(args.local_ip, args.local_port)
    except OSError as e:
        # The port is in use: say so and stop.
        log(f"LiDAR port {args.local_port}: {e}")
        sys.exit(f"The LiDAR port {args.local_port} is in use ({e}). Close Gimble first.")
    # Start listening in the background.
    rx.start()
    # The picture size the camera should give.
    w, h = cal["image_size"]
    # The camera thread, asked for that size.
    cam = CameraThread(open_v4l2(w, h, args.fps), args.camera, size=(w, h))
    # Start reading the camera in the background.
    cam.start()
    # The recorder that joins them together.
    rec = Recorder(rx, cam, os.path.join(ROOT, args.data_dir), cal, args.quality, read_range(), args.fps, rate=args.rate,
                   budget_bytes=args.queue_mb * 1_000_000)
    # Note the start and the calibration note in the log.
    log(f"Started R&D recorder {PROGRAM_VERSION} (Gimble app {version()}). {cal['calibration_note']}")
    # The phone control, if there is one.
    phone = None
    # Start the phone control unless it is switched off (it is not used with --no-screen).
    if rd_phone is not None and not args.no_phone and not args.no_screen:
        try:
            # The phone server, with the saved key and the port.
            phone = rd_phone.PhoneLink(rd_phone.load_key(setting_path(rd_phone.KEY_FILE)), args.phone_port, log=log)
            # Start it; log where it is, or why it is off.
            if phone.start():
                log(f"Phone control: port {phone.port}, address {phone.address() or 'none yet (the Pi is on no network)'}")
            else:
                log(f"Phone control is off: {phone.error}")
        except Exception:       # noqa: BLE001  (the phone page must never stop the recorder from starting)
            import traceback
            log("Phone control is off:\n" + traceback.format_exc())
            # Carry on without the phone.
            phone = None
    try:
        # With no screen: record for a set time.
        if args.no_screen:
            t0 = now()
            # Wait up to 20 seconds for the LiDAR and a camera picture.
            while now() - t0 < 20 and not (rx.alive() and cam.latest is not None):
                time.sleep(0.2)
            # Start the recording, or stop with the reason.
            if not rec.start():
                sys.exit("Not recording: " + (rec.msg or "no LiDAR / camera"))
            t1 = now()
            # Record for that long.
            while now() - t1 < args.seconds:
                # Keep the rates and the drive check going.
                rec.tick()
                time.sleep(0.1)
            # Stop, and wait until everything is saved.
            s = rec.stop(wait=True)
            # Say where it went.
            print(f"Saved {s.frames_saved} pictures and {s.udp_written} packets to {s.dir}")
        # With a screen:
        else:
            # Read the size, such as 800x480.
            sw, sh = (int(v) for v in args.screen.lower().split("x"))
            # Show the screen until it is quit.
            Screen(rec, (sw, sh), phone=phone).run(args.windowed)
    except Exception:       # noqa: BLE001
        import traceback
        # Log the full error, then raise it again.
        log("CRASH:\n" + traceback.format_exc())
        raise
    # Whatever happens, tidy up:
    finally:
        # stop a recording that is still running...
        if rec.recording:
            rec.stop(wait=False)
        # ...wait until everything is saved...
        rec.wait_all()
        # ...and shut down the phone control, the camera and the LiDAR listener.
        if phone is not None:
            phone.stop()
        cam.stop()
        rx.stop()
        log("Stopped.")


if __name__ == "__main__":
    # Run the recorder.
    main()
