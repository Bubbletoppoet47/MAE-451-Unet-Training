"""
calibrate_lens.py - measures the camera's LENS from the four wall squares.  Do this BEFORE the LiDAR alignment (calibrate_lidar_camera.py).

Why
---
The old lens file (camera_intrinsics.json) was measured with a checkerboard held in the middle of the picture, so it is only right
in the middle.  Further out (beyond ~56 degrees off the axis) it bends the wrong way, which is why LiDAR dots went missing or landed
off the objects in the corners of the picture.  This program measures the whole picture, corner to corner, with the squares that
are already on your wall (their positions are in target_layout.json), and writes the lens to settings/camera_lens.json.  Every
program that uses the camera then uses it automatically; without that file everything works as before.

How to use  (the wall squares must not have moved since measure_targets.py)
---------------------------------------------------------------------------
  1. It is step 1 of 'Calibrate Camera' (double-click Calibrate Camera.desktop on the drive); nothing else starts it.
  2. Hold the rig 0.4 - 1.3 m from the wall and move it around so that the squares travel through EVERY part of the picture,
     above all the corners and edges (the red/orange cells of the grid show what is still missing).  Tilt the rig left / right and
     up / down between pictures: 20 - 40 degrees is good.  At least 2 squares must be in view.
  3. Auto-capture takes a picture whenever the squares hold still and show something new.  Or press SPACE.
  4. From 12 pictures it works out the lens after every few new pictures and tells you how good it is, ring by ring from the middle to
     the corners.  60 - 100 pictures spread over the whole grid is a good result.
  5. Save lens  writes settings/camera_lens.json (the old one is kept as .bak) and settings/gimble_calibration.json.
  6. Quit.  Calibrate Camera then goes on to the LiDAR alignment (step 2): its numbers were found with the old lens.

Every picture is kept in calibration_data/lens_<time>/ together with the corners that were found, so the result can be recalculated
without the camera.  From a terminal (calibration programs refuse to start unless GIMBLE_CALIBRATION=launcher is set, which Calibrate Camera does):
   GIMBLE_CALIBRATION=launcher python calibrate_lens.py --solve-only calibration_data/lens_<time>   (add --save to write the files).
Pictures or a video you already have also work:   --images folder     --video file.mp4

Two lens types are fitted and compared on pictures that were held back; the one that is better in the OUTER ring is used.
"""
import argparse  # command-line options
import datetime  # folder names and file times
import glob  # finds the pictures in a folder
import json  # reads and writes the session file
import os  # folders and file names
import sys  # exit messages and the exit code
import threading  # the fit runs in the background
import time  # clocks
from collections import deque  # a short list that forgets its oldest items

import numpy as np  # numpy: arrays

try:
    import cv2  # OpenCV: finds the squares and draws the window
except ImportError:
    # Stop with a clear message when OpenCV is missing.
    sys.exit("This script needs opencv-python:  pip install opencv-python")

import gimble_lens as GL  # the lens models and the lens file
import lens_fit as LF  # fits the lens to the corners that were found
import calibrate_lidar_camera as cc  # finds the squares and reads the wall layout, as the LiDAR alignment does
from lidar_camera_overlay import BG, PAD, PANEL_W, TXT, DIM, Ui, open_camera  # the window's colours and sizes, its button panel and the camera opener

GRID = (8, 6)                 # columns, rows of the coverage map
CELL_TARGET = 6               # corner points wanted in every cell
STEADY_FRAMES = 5             # the squares must hold still for this many frames
STEADY_PX = 0.35              # ... to within this (std of every corner, pixels)
COOLDOWN_S = 0.8  # seconds to wait after a picture is kept
MIN_FIT_VIEWS = 12  # fewest pictures a fit needs
RE_SOLVE_EVERY = 5            # new pictures between automatic fits
MAX_VIEWS = 300  # most pictures that are kept
SESSION_FILE = "lens_session.json"  # the file in each lens_<time> folder that lists the squares and corners of every picture
GOOD_PX, OK_PX = 0.6, 1.2     # worst ring error that is called GOOD / OK


# ---------------------------------------------------------------------------------------------------------------------------
# The part that does not need a screen: what a picture shows, whether it is worth keeping, the pictures kept so far
# ---------------------------------------------------------------------------------------------------------------------------

# Decides which pictures to keep: finds the squares, counts the corner points in each part of the picture, and checks that the rig is holding still.
class LensCapture:
    def __init__(self, layout, size, min_squares=2, detector=None):
        # The squares' real positions on the wall (target_layout.json).
        self.layout = layout
        # The picture's width and height.
        self.size = (int(size[0]), int(size[1]))
        self.min_squares = int(min_squares)
        # The square detector (a test can pass its own).
        self.det = detector if detector is not None else cc.make_detector()
        self.views = []                                   # dict(name, ids, corners [(4,2)], image or None)
        self.grid = np.zeros((GRID[1], GRID[0]), int)     # corner points per cell
        self.recent = deque(maxlen=STEADY_FRAMES)         # (ids tuple, (n,4,2) corners) of the last frames
        self.last_t = 0.0
        self.session_dir = None

    # ---- what one picture shows ----
    def detect(self, frame):
        # Detection works on a grey picture.
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Find the squares in it.
        corners, ids, _ = self.det.detectMarkers(gray)
        # What comes back: the number and four corners of each square found.
        out = dict(ids=[], corners=[])
        # Nothing found.
        if ids is None:
            return out
        # Go through the squares in order of their number.
        for c, i in sorted(zip(corners, ids.ravel()), key=lambda a: int(a[1])):
            # Keep only squares that are on the wall layout.
            if int(i) in self.layout:
                out["ids"].append(int(i))
                # Four corners, as a 4 x 2 array.
                out["corners"].append(c.reshape(4, 2).astype(float))
        return out

    def cell_of(self, pts):
        w, h = self.size
        # The column of the coverage map that each point falls in (kept inside the map)...
        c = np.clip((pts[:, 0] / w * GRID[0]).astype(int), 0, GRID[0] - 1)
        # ...and its row.
        r = np.clip((pts[:, 1] / h * GRID[1]).astype(int), 0, GRID[1] - 1)
        return r, c

    def gain(self, det):
        """How many of this picture's corner points land in cells that still want points."""
        if not det["ids"]:
            return 0
        # All the corner points of this picture.
        pts = np.vstack(det["corners"])
        # Their cells.
        r, c = self.cell_of(pts)
        # How many more points each cell still wants.
        want = np.maximum(CELL_TARGET - self.grid, 0)
        # Count this picture's points in each cell...
        add = np.zeros_like(self.grid)
        # (adding one for every point)
        np.add.at(add, (r, c), 1)
        # ...and count only the points that fill a cell that still wants them.
        return int(np.minimum(add, want).sum())

    def far_from_all(self, det, px=80.0):
        """True when this picture's squares sit somewhere (middle of all corners) no kept picture had them."""
        if not det["ids"]:
            return False
        # The middle of this picture's corners.
        m = np.vstack(det["corners"]).mean(0)
        # True when it is further than px from the middle of every kept picture.
        return all(np.hypot(*(m - np.vstack(v["corners"]).mean(0))) > px for v in self.views)

    def dup(self, det, px=12.0):
        """True when a kept picture shows the same squares in (nearly) the same places: the average corner moved less than px."""
        # This picture's corners, by square number.
        mine = dict(zip(det["ids"], det["corners"]))
        # Compare with each kept picture.
        for v in self.views:
            # The squares that both pictures show.
            common = [k for k in v["ids"] if k in mine]
            if not common:
                continue
            # The average distance the corners have moved.
            d = np.mean([np.hypot(*(mine[k] - v["corners"][v["ids"].index(k)]).T).mean() for k in common])
            if d < px:
                return True
        return False

    def worth(self, det):
        """(True, why) when the picture adds something."""
        # Too few squares in view.
        if len(det["ids"]) < self.min_squares:
            return False, f"{len(det['ids'])} square(s) in view - need {self.min_squares}"
        # Enough pictures already.
        if len(self.views) >= MAX_VIEWS:
            return False, "enough pictures"
        # Too much like one already kept.
        if self.dup(det):
            return False, "same as a picture already kept - move the rig"
        # How many useful corner points it adds.
        g = self.gain(det)
        # Keep it when it adds at least 4 points where the map is thin...
        if g >= 4:
            return True, f"adds {g} corner points where the map is thin"
        # ...or when the squares are somewhere none were before.
        if self.far_from_all(det):
            return True, "a new place for the squares"
        # Otherwise it adds nothing.
        return False, "nothing new here - move the squares to the red / orange cells"

    # ---- holding still ----
    def push(self, det):
        """Remembers this frame.  Returns True when the last STEADY_FRAMES frames show the same squares within STEADY_PX."""
        # No squares: start counting steady frames again.
        if not det["ids"]:
            self.recent.clear()
            return False
        # A different set of squares: start counting again.
        if self.recent and self.recent[-1][0] != tuple(det["ids"]):
            self.recent.clear()
        # Remember this frame.
        self.recent.append((tuple(det["ids"]), np.array(det["corners"])))
        # Not enough frames yet.
        if len(self.recent) < STEADY_FRAMES:
            return False
        # The corners of the last few frames, stacked.
        stack = np.array([r[1] for r in self.recent])
        # Steady when the corners hardly vary from frame to frame (standard deviation).
        return float(stack.std(axis=0).mean()) < STEADY_PX

    def steady_det(self):
        """The squares averaged over the held frames (less noise than one frame)."""
        # The square numbers in the latest frame.
        ids = list(self.recent[-1][0])
        # The corners of the held frames, stacked.
        stack = np.array([r[1] for r in self.recent])
        # Each square's corners averaged over those frames.
        return dict(ids=ids, corners=[c for c in stack.mean(axis=0)])

    # ---- keeping ----
    def add(self, frame, det, name=None):
        # One kept picture: its name, squares, corners and the image.
        v = dict(name=name or f"view_{len(self.views) + 1:03d}", ids=list(det["ids"]),
                 corners=[np.array(c, float) for c in det["corners"]], image=frame)
        # Keep it...
        self.views.append(v)
        # ...add its points to the coverage map...
        self._count(det, +1)
        # ...and note when.
        self.last_t = time.time()
        # Start counting steady frames again.
        self.recent.clear()
        # Save it to disk when there is a session folder.
        if self.session_dir is not None:
            self.write_session()
        return v

    def _count(self, det, sign):
        if det["ids"]:
            # The cell of each corner point...
            r, c = self.cell_of(np.vstack(det["corners"]))
            # ...add one to it (sign +1) or take one away (-1).
            np.add.at(self.grid, (r, c), sign)

    def undo(self):
        if self.views:
            # Take off the last picture...
            v = self.views.pop()
            # ...and take its points off the coverage map.
            self._count(v, -1)
            # Save the shorter list.
            if self.session_dir is not None:
                self.write_session()
            return True
        return False

    def clear(self):
        # Forget every picture and empty the map.
        self.views.clear()
        self.grid[:] = 0
        self.recent.clear()
        # The next picture starts a new folder.
        self.session_dir = None

    def detections(self):
        # The kept pictures in the form the fit wants (without the images).
        return [dict(ids=v["ids"], corners=v["corners"], name=v["name"]) for v in self.views]

    def cells_ok(self):
        # (cells with enough points, number of cells)
        return int((self.grid >= CELL_TARGET).sum()), int(self.grid.size)

    # ---- the session folder ----
    def ensure_session(self, root):
        # Make the folder the first time.
        if self.session_dir is None:
            # Named lens_ followed by the date and time.
            self.session_dir = os.path.join(root, "lens_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
            os.makedirs(self.session_dir, exist_ok=True)
        return self.session_dir

    def write_session(self):
        d = self.session_dir
        # Save each picture's image once...
        for v in self.views:
            p = os.path.join(d, v["name"] + ".jpg")
            # ...unless its file is already there.
            if v.get("image") is not None and not os.path.exists(p):
                # As a JPEG at quality 95.
                cv2.imwrite(p, v["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        # The session file: its format name, the picture size, the time, and each picture's squares and corners.
        data = dict(format="gimble-lens-session-1", size=list(self.size), saved=datetime.datetime.now().isoformat(timespec="seconds"),
                    views=[dict(name=v["name"], ids=v["ids"], corners=[c.tolist() for c in v["corners"]]) for v in self.views])
        # Write to a temporary file...
        tmp = os.path.join(d, SESSION_FILE + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        # ...then swap it in, so a crash never leaves half a file.
        os.replace(tmp, os.path.join(d, SESSION_FILE))


def load_session(path):
    """(size, [det dicts]) from a lens_<time> folder (or its lens_session.json)."""
    # Accept the folder or the json file.
    p = path if path.endswith(".json") else os.path.join(path, SESSION_FILE)
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    # Rebuild each picture's squares, with the corners as arrays.
    dets = [dict(ids=v["ids"], corners=[np.array(c, float) for c in v["corners"]], name=v["name"]) for v in d["views"]]
    return tuple(d["size"]), dets


# ---------------------------------------------------------------------------------------------------------------------------
# The fit, run on a thread so the picture never freezes
# ---------------------------------------------------------------------------------------------------------------------------

# Runs the lens fit in a background thread so the picture does not freeze.
class Solver:
    def __init__(self):
        # The latest fit (None until there is one).
        self.result = None
        # Why the last fit failed.
        self.error = ""
        # True while a fit is running.
        self.busy = False
        # How many pictures the latest fit used.
        self.n_views = 0
        # Its text report.
        self.lines = []
        self._th = None

    def start(self, dets, layout, size):
        # Already working: do nothing.
        if self.busy:
            return False
        # Match each square's corners to its real place on the wall.
        views = LF.views_from_detections(dets, layout)
        # Too few pictures to fit.
        if len(views) < MIN_FIT_VIEWS:
            return False
        self.busy, self.error = True, ""

        # The fit itself, run in the thread.
        def work():
            try:
                # Fit the lens types and compare them.
                self.result = LF.calibrate(views, size)
                self.n_views = len(views)
                # The report to show.
                self.lines = list(self.result["text"])
            except Exception as e:                       # noqa: BLE001 (shown on the screen)
                self.result, self.error = None, str(e)
            finally:
                # Finished, whatever happened.
                self.busy = False

        # Start it in the background.
        self._th = threading.Thread(target=work, daemon=True)
        self._th.start()
        return True

    def join(self):
        if self._th is not None:
            # Wait for it to finish.
            self._th.join()


def quality(result):
    """('GOOD'|'OK'|'POOR', worst ring error px, outer-ring points) from a LF.calibrate result."""
    # The details of the lens type that did best.
    info = result[result["best"]]
    # The error ring by ring: the held-back pictures' rings when there are some, otherwise all the pictures'.
    rings = info.get("holdout_rings") or info["rings"]
    # The error of each ring (rings with no points are left out).
    errs = [r["rms_px"] for r in rings if r["rms_px"] is not None]
    # The worst ring (infinite when there are none).
    worst = max(errs) if errs else float("inf")
    # How many corner points the outer ring had.
    outer = rings[-1]["points"] if rings else 0
    # GOOD up to GOOD_PX, OK up to OK_PX, otherwise POOR.
    q = "GOOD" if worst <= GOOD_PX else "OK" if worst <= OK_PX else "POOR"
    if outer < 40 and q == "GOOD":
        q = "OK"                                          # the corners have hardly been looked at
    return q, worst, outer


def corner_reach(result, size):
    """(angle of the picture's corner, angle the lens was checked to) in degrees, or None."""
    # The lens that was fitted.
    lens = result["lens"]
    w, h = size
    # The picture's four corner pixels.
    corner = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    # Only the fisheye lens has an angle limit to check.
    if lens.model == "fisheye":
        # A copy of the lens...
        l2 = GL.FisheyeLens(lens.K, lens.D, lens.size)
        # ...allowed out as far as its maths still works (theta_mono), so the picture's corners can be traced.
        l2.theta_max = l2.theta_mono
        # The direction each corner looks in (ok = it could be worked out).
        rays, ok = l2.unproject(corner)
        # Some could be: the largest angle off the axis, and the angle the lens was checked to.
        if ok.any():
            # (the corner's angle, the checked angle), in degrees
            return float(np.degrees(np.arccos(rays[ok, 2])).max()), float(lens.valid_theta_deg)
    return None


def fit_summary(result):
    best = result["best"]
    info = result[best]
    rings = info.get("holdout_rings") or info["rings"]
    # The summary saved in camera_lens.json: the lens type, the pictures used, the errors by ring and when it was done.
    return {"model": best, "pictures": info["views_used"], "error_px": round(info["rms_px"], 3),
            "held_back_error_px": round(info.get("holdout_rms_px", float("nan")), 3) if "holdout_rms_px" in info else None,
            "rings_rms_px": [None if r["rms_px"] is None else round(r["rms_px"], 3) for r in rings],
            "rings_points": [r["points"] for r in rings], "max_angle_seen_deg": round(result["max_theta_seen_deg"], 2),
            "corner_pull_px": round(info.get("bias_px", 0.0), 3),
            "compared": {m: {"error_px": round(result[m]["rms_px"], 3),
                             "held_back_error_px": round(result[m]["holdout_rms_px"], 3) if "holdout_rms_px" in result[m] else None}
                         for m in LF.MODELS if m in result and "p" in result[m]},
            "date": datetime.datetime.now().isoformat(timespec="seconds")}


def save_result(result, size, camera_index, lens_path, calib_path, extrinsics_path):
    """Writes camera_lens.json and gimble_calibration.json.  Returns [lines to show]."""
    # The fitted lens.
    lens = result["lens"]
    # Write camera_lens.json (the old file is kept as .bak).
    GL.save_lens(lens_path, lens, camera_index, fit=fit_summary(result))
    # The lines to show the person.
    msgs = [f"Saved {os.path.basename(lens_path)} (old one kept as .bak)"]
    try:
        from lidar_camera_overlay import write_combined_calibration
        # Also write the combined calibration file (the lens plus the LiDAR-camera numbers).
        write_combined_calibration(lens, extrinsics_path, calib_path)
        msgs.append(f"Saved {os.path.basename(calib_path)}")
    except Exception as e:                                # noqa: BLE001
        msgs.append(f"could not write {os.path.basename(calib_path)}: {e}")
    msgs.append("Next is the LiDAR alignment (Calibrate Camera does it): its numbers were found with the old lens.")
    return msgs


# ---------------------------------------------------------------------------------------------------------------------------
# Offline: pictures / a video / a saved session
# ---------------------------------------------------------------------------------------------------------------------------

def dets_from_frames(frames, layout, size, min_squares=2, log=print, keep_dir=None):
    """Runs the capture rules over an iterator of pictures (no steady check: stills are still).  Returns (size, dets, LensCapture)."""
    # The rules for which pictures to keep.
    cap = LensCapture(layout, size, min_squares)
    # How many pictures were looked at.
    n = 0
    for fr in frames:
        n += 1
        # A picture of the wrong size does not fit this lens: skip it.
        if (fr.shape[1], fr.shape[0]) != cap.size:
            log(f"picture {n}: {fr.shape[1]}x{fr.shape[0]} but the lens is for {cap.size[0]}x{cap.size[1]} - skipped")
            continue
        # Find the squares.
        det = cap.detect(fr)
        # Keep it only when it adds something.
        ok, _ = cap.worth(det)
        if ok:
            # Save it to disk too when a folder was given.
            if keep_dir:
                cap.ensure_session(keep_dir)
            # Keep it.
            cap.add(fr, det)
    log(f"{n} pictures looked at, {len(cap.views)} kept")
    # The capture object, holding the kept pictures.
    return cap


def frames_of_images(folder):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    # Every picture in the folder, in name order.
    paths = sorted(p for e in exts for p in glob.glob(os.path.join(folder, e)))
    for p in paths:
        # Read it (None when it is not a picture).
        im = cv2.imread(p)
        if im is not None:
            # Hand it over.
            yield im


def frames_of_video(path, every=10):
    # Open the video.
    cap = cv2.VideoCapture(path)
    i = 0
    while True:
        # The next frame.
        ok, fr = cap.read()
        # The video has ended.
        if not ok:
            break
        # Hand over every Nth frame.
        if i % every == 0:
            yield fr
        i += 1
    # Close the video.
    cap.release()


def solve_and_print(dets, layout, size, save, args):
    # Match each square's corners to its real place on the wall.
    views = LF.views_from_detections(dets, layout)
    print(f"{len(views)} pictures with squares")
    # Too few pictures to fit.
    if len(views) < MIN_FIT_VIEWS:
        print(f"Need at least {MIN_FIT_VIEWS} pictures.")
        return 1
    # Fit the lens types, printing progress.
    res = LF.calibrate(views, size, log=print)
    # Print the report.
    print("\n".join(res["text"]))
    # Rate the result.
    q, worst, outer = quality(res)
    print(f"Quality: {q} (worst ring {worst:.2f} px, {outer} corner points in the outer ring)")
    # How far out the picture reaches, against how far the lens was checked.
    cr = corner_reach(res, size)
    if cr:
        print(f"The picture's corners lie {cr[0]:.0f} deg off the axis; the lens is checked to {cr[1]:.0f} deg.")
    # Write the files only when --save was given.
    if save:
        # The camera number is the one given, or the one in camera_intrinsics.json.
        for m in save_result(res, size, args.camera if args.camera is not None else _camera_index(args),
                             args.lens_out, args.calibration_out, args.extrinsics):
            print(m)
    else:
        print("(Add --save to write camera_lens.json.)")
    # Success.
    return 0


def _camera_index(args):
    try:
        from lidar_camera_overlay import Intrinsics
        # The camera number saved in camera_intrinsics.json.
        return Intrinsics(args.intrinsics).camera_index
    except Exception:                                    # noqa: BLE001
        # It could not be read: use camera 0.
        return 0


# ---------------------------------------------------------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------------------------------------------------------

# The window: shows the camera, keeps pictures and runs the fit.
class LensApp:
    def __init__(self, args, camera=None):
        self.args = args
        from lidar_camera_overlay import Intrinsics
        # The old camera file gives the picture size and the camera number.
        intr = Intrinsics(args.intrinsics)
        self.size = (intr.width, intr.height)
        # The camera number: the one given on the command line, otherwise the saved one.
        self.cam_idx = args.camera if args.camera is not None else intr.camera_index
        # The squares' positions on the wall.
        self.layout = cc.load_layout(args.layout)
        # Decides which pictures to keep.
        self.cap = LensCapture(self.layout, self.size, args.min_squares)
        # Runs the fit.
        self.solver = Solver()
        # How many pictures there were when the last fit started.
        self.solved_at = 0
        # Auto-capture starts on.
        self.auto = True
        # The coverage map starts on.
        self.show_map = True
        # How much bigger than the camera's picture the window is.
        self.scale = args.scale
        if getattr(args, "screen", None):                  # started from the start screen: fit the window to the screen
            try:
                # The screen's width and height.
                sw, sh = (int(v) for v in args.screen.lower().split("x"))
                # The largest scale that fits the screen (the panel's width is taken off), between 0.5 and 2.5.
                self.scale = max(0.5, min((sw - PANEL_W) / self.size[0], sh / self.size[1], 2.5))
            except ValueError:
                pass
        # Set to False to end the loop.
        self.running = True
        # The message shown on the picture, and when it goes away.
        self.msg, self.msg_until = "", 0.0
        # Why auto-capture is not taking a picture right now.
        self.why = ""
        # Where the mouse is.
        self.mouse = (0, 0)
        # Not used.
        self.held = None
        # The squares in the latest frame.
        self.det = dict(ids=[], corners=[])
        # Use the camera that was given, or open one.
        self.camera = camera if camera is not None else self._open(self.cam_idx)
        # None opened: stop with a message.
        if self.camera is None:
            sys.exit("No camera could be opened (0 to 15 were tried). Is the USB camera plugged in, and is another program using it?")
        # The button panel, starting at the right edge of the picture.
        self.ui = Ui(int(self.size[0] * self.scale))
        # Add the buttons.
        self._build_ui()

    def _open(self, idx):
        """The camera number saved in camera_intrinsics.json first; it was found on another computer, so it may not be this one's (a Pi's camera
        is often /dev/video0 where the file says 1), so when it does not open the others are tried, 0 to 15, the way Record data finds its camera."""
        for i in [idx] + [j for j in range(16) if j != idx]:
            # Try to open camera i at the lens's picture size.
            cap = open_camera(i, self.size[0], self.size[1])
            if cap is not None:
                # Say so when it is not the saved one.
                if i != idx:
                    print(f"Camera {idx} did not open: using /dev/video{i}")
                # Remember the one that worked.
                self.cam_idx = i
                return cap
        return None

    def flash(self, text, secs=3.0):
        # Show the text on the picture until secs have passed.
        self.msg, self.msg_until = text, time.time() + secs

    # ---- actions ----
    def capture(self, force=True):
        # Use the squares averaged over the steady frames when there are some, otherwise the latest frame.
        det = self.cap.steady_det() if len(self.cap.recent) >= 2 else self.det
        # No squares: nothing to keep.
        if not det["ids"]:
            return self.flash("No squares in view")
        # Pressed by hand with too few squares: keep it, but say so.
        if len(det["ids"]) < self.cap.min_squares and force:
            self.flash(f"Only {len(det['ids'])} square(s) - kept anyway, but 2+ is better")
        # Make the session folder if it is not there yet.
        self.cap.ensure_session(self.args.data_dir)
        # Keep this picture (a copy of the frame) with its squares.
        v = self.cap.add(self.frame.copy(), det)
        self.flash(f"Picture {len(self.cap.views)} kept ({len(v['ids'])} squares)", 1.5)
        # Fit again if enough new pictures have come in.
        self.maybe_solve()

    def undo(self):
        # Take off the last picture.
        if self.cap.undo():
            self.flash(f"Removed the last picture ({len(self.cap.views)} left)")

    def clear(self):
        # Forget every picture...
        self.cap.clear()
        # ...and the old result and its text.
        self.solver.result = None
        self.solver.lines = []
        self.flash("Cleared all pictures")

    def maybe_solve(self, force=False):
        n = len(self.cap.views)
        # Too few pictures to fit.
        if n < MIN_FIT_VIEWS:
            return
        # Fit when asked to, or after RE_SOLVE_EVERY new pictures.
        if force or n - self.solved_at >= RE_SOLVE_EVERY:
            # Start the fit in the background (it does nothing while one is running).
            if self.solver.start(self.cap.detections(), self.layout, self.size):
                # Remember how many pictures it started with.
                self.solved_at = n

    def save(self):
        # The latest fit.
        r = self.solver.result
        # No result yet: start one and tell the person.
        if r is None:
            self.maybe_solve(True)
            return self.flash(f"Need {MIN_FIT_VIEWS}+ pictures and a result first" if len(self.cap.views) < MIN_FIT_VIEWS
                              else "Working out the lens - press Save again in a moment", 4)
        if self.solver.n_views != len(self.cap.views) and not self.solver.busy:
            self.maybe_solve(True)                         # pictures came after this result: save it only if still wanted
        # Rate the result, for the message.
        q, worst, _ = quality(r)
        # Write the files and print what happened.
        for m in save_result(r, self.size, self.cam_idx, self.args.lens_out, self.args.calibration_out, self.args.extrinsics):
            print(m)
        self.flash(f"Lens saved ({q}, worst ring {worst:.2f} px). Quit to go on to the LiDAR alignment.", 8)

    # ---- UI ----
    def _build_ui(self):
        # The buttons and tick boxes of the side panel, from top to bottom.
        u = self.ui
        u.header("Capture")
        u.buttons([("Capture (SPACE)", self.capture, False)])
        u.buttons([("Undo last", self.undo, False), ("Clear all", self.clear, False)])
        # Tick boxes for auto-capture and the coverage map.
        u.check("Auto-capture", lambda: self.auto, lambda v: setattr(self, "auto", v))
        u.check("Show coverage map", lambda: self.show_map, lambda v: setattr(self, "show_map", v))
        # A - / + control for the fewest squares a picture needs (1 to 4).
        u.stepper("Min squares", lambda: f"{self.cap.min_squares}",
                  lambda: setattr(self.cap, "min_squares", max(1, self.cap.min_squares - 1)),
                  lambda: setattr(self.cap, "min_squares", min(4, self.cap.min_squares + 1)))
        # Fit now, Save and Quit.
        u.buttons([("Work out lens", lambda: self.maybe_solve(True), False)])
        u.buttons([("Save lens", self.save, False)])
        u.buttons([("Quit", lambda: setattr(self, "running", False), False)])
        # Where the text under the buttons starts.
        self.text_y = u.y + 6

    def on_mouse(self, event, x, y, flags, _):
        # Remember where the mouse is.
        self.mouse = (x, y)
        # A left click...
        if event == cv2.EVENT_LBUTTONDOWN:
            # ...on a button or tick box?
            hit = self.ui.hit(x, y)
            # Not a typeable number: run what the button does.
            if hit and hit[2] is None:
                hit[0]()

    def key(self, k):
        # No key was pressed.
        if k in (255, 0, -1):
            return
        # The key as a letter.
        c = chr(k) if 0 < k < 128 else ""
        # Esc or Q: quit.
        if k == 27 or c == "q":
            self.running = False
        # Space: keep this picture.
        elif k == 32:
            self.capture()
        # U: undo the last picture.
        elif c == "u":
            self.undo()
        # A: auto-capture on or off.
        elif c == "a":
            self.auto = not self.auto
        # M: the coverage map on or off.
        elif c == "m":
            self.show_map = not self.show_map
        # S: save the lens.
        elif c == "s":
            self.save()

    # ---- per frame ----
    def process(self, frame):
        # Keep the newest frame (a button press may keep it).
        self.frame = frame
        # Find the squares.
        self.det = self.cap.detect(frame)
        # Have they held still for the last few frames?
        steady = self.cap.push(self.det)
        now = time.time()
        # Auto-capture: work out why not, or keep the picture.
        if self.auto:
            if not self.det["ids"]:
                self.why = "no squares in view"
            elif len(self.det["ids"]) < self.cap.min_squares:
                self.why = f"{len(self.det['ids'])} square(s) - need {self.cap.min_squares}"
            elif not steady:
                self.why = "hold still ..."
            # Too soon after the last picture.
            elif now - self.cap.last_t < COOLDOWN_S:
                self.why = "wait ..."
            else:
                # Judge the averaged squares: do they add something?
                ok, why = self.cap.worth(self.cap.steady_det())
                self.why = why
                if ok:
                    # Keep it.
                    self.capture(force=False)
        else:
            self.why = "auto-capture is off: press SPACE"

    def render(self, frame):
        sc = self.scale
        # Enlarge the camera's picture to the window's size.
        img = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
        # The coverage map: tint each cell that still needs corner points.
        if self.show_map:
            # Draw the tints on a copy...
            ov = img.copy()
            # The width and height of a cell.
            cw, ch = w / GRID[0], h / GRID[1]
            for r in range(GRID[1]):
                for c in range(GRID[0]):
                    # The corner points in this cell so far.
                    n = self.cap.grid[r, c]
                    # Full: no tint.
                    if n >= CELL_TARGET:
                        continue
                    # Red when empty, orange when partly filled.
                    col = (0, 0, 255) if n == 0 else (0, 140, 255)
                    cv2.rectangle(ov, (int(c * cw), int(r * ch)), (int((c + 1) * cw), int((r + 1) * ch)), col, -1)
            # ...and blend it in lightly (22 %).
            img = cv2.addWeighted(ov, 0.22, img, 0.78, 0)
            # Grey lines between the cells: columns...
            for c in range(1, GRID[0]):
                cv2.line(img, (int(c * cw), 0), (int(c * cw), h), (90, 90, 90), 1)
            # ...and rows.
            for r in range(1, GRID[1]):
                cv2.line(img, (0, int(r * ch)), (w, int(r * ch)), (90, 90, 90), 1)
        # Outline each square that was found in green, with its number.
        for i, c in zip(self.det["ids"], self.det["corners"]):
            # Its corners at the window's scale.
            p = (c * sc).astype(np.int32)
            cv2.polylines(img, [p], True, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(img, str(i), tuple(p[0] + [4, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        # The text on the picture: how many squares, and why auto-capture is or is not keeping one.
        lines = [(f"{len(self.det['ids'])} square(s) | {self.why}", (255, 255, 255))]
        # Add the message while it lasts.
        if time.time() < self.msg_until:
            lines.append((self.msg, (0, 255, 255)))
        # Draw each line twice, black and thick first and then in colour, so it reads on any background.
        for i, (t_, c_) in enumerate(lines):
            cv2.putText(img, t_, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t_, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c_, 1, cv2.LINE_AA)
        return img

    def panel_text(self):
        # The lines of the side panel, each with its colour.
        L = []
        n = len(self.cap.views)
        ok, tot = self.cap.cells_ok()
        L.append((f"Pictures: {n}   (12+ to fit, 60-100 is good)", TXT))
        L.append((f"Map cells with enough corners: {ok}/{tot}", TXT))
        L.append(("Red/orange cells: move the squares there.", DIM))
        L.append(("Tilt the rig between pictures.", DIM))
        L.append(("", TXT))
        # The fit.
        s = self.solver
        # A fit is running.
        if s.busy:
            L.append(("Working out the lens ...", (0, 200, 255)))
        # The last fit failed.
        if s.error:
            L.append((f"Fit failed: {s.error}", (0, 0, 255)))
        # Show the latest fit.
        if s.result is not None:
            r = s.result
            # Rate it.
            q, worst, outer = quality(r)
            # A colour for each rating.
            col = {"GOOD": (120, 220, 120), "OK": (0, 200, 255), "POOR": (0, 140, 255)}[q]
            L.append((f"Result ({s.n_views} pictures)", (120, 220, 120)))
            # The fit's report, wrapped to the panel's width.
            for t_ in s.lines:
                for chunk in _wrap(t_, 46):
                    L.append((chunk, TXT))
            L.append((f"Quality: {q}  (worst ring {worst:.2f} px)", col))
            # The angle of the picture's corners, and the angle the lens was checked to.
            cr = corner_reach(r, self.size)
            if cr:
                # Shown in orange when the lens was not checked as far as the corners.
                L.append((f"corners at {cr[0]:.0f} deg, lens checked to {cr[1]:.0f}", TXT if cr[1] >= cr[0] - 1 else (0, 140, 255)))
                if cr[1] < cr[0] - 1:
                    L.append(("-> capture with squares in the corners", (0, 140, 255)))
        else:
            L.append((f"The result appears after {MIN_FIT_VIEWS} pictures.", DIM))
        return L

    def compose(self, img):
        # The height: enough for the picture and the panel's text.
        H = max(img.shape[0], self.text_y + 22 * 24)
        # A blank canvas: the picture plus the side panel.
        canvas = np.full((H, img.shape[1] + PANEL_W, 3), BG, np.uint8)
        # Put the picture on the left.
        canvas[:img.shape[0], :img.shape[1]] = img
        # The panel starts where the picture ends.
        self.ui.x0 = img.shape[1]
        # Draw the buttons.
        self.ui.draw(canvas, self.mouse)
        # The text goes under the buttons, 17 pixels a line.
        y = self.text_y + 14
        x = img.shape[1] + PAD
        for t_, col in self.panel_text():
            cv2.putText(canvas, t_, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            y += 17
        return canvas

    def run(self, max_frames=None):
        win = "Lens calibration"
        # Open the window.
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        # Send mouse clicks to on_mouse.
        cv2.setMouseCallback(win, self.on_mouse)
        # A black frame to show until the camera gives one.
        self.frame = np.zeros((self.size[1], self.size[0], 3), np.uint8)
        # How many frames have been shown.
        n = 0
        try:
            # The main loop: read a frame, process it, draw it and check the keys.
            while self.running:
                # The next frame from the camera.
                ok, fr = self.camera.read()
                if ok:
                    # The camera's picture is not the size the lens is for: warn and do not use it.
                    if (fr.shape[1], fr.shape[0]) != self.size:
                        self.flash(f"Camera gives {fr.shape[1]}x{fr.shape[0]}, the lens is for {self.size[0]}x{self.size[1]}!", 6)
                    else:
                        # Look for squares and maybe keep the picture.
                        self.process(fr)
                # Draw the picture and the panel.
                cv2.imshow(win, self.compose(self.render(self.frame)))
                # Check for a key (waits 1 ms).
                self.key(cv2.waitKey(1) & 0xFF)
                # The window was closed: stop.
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                n += 1
                # Stop after max_frames, when a number was given.
                if max_frames is not None and n >= max_frames:
                    break
        finally:
            # Wait for a running fit...
            self.solver.join()
            # ...let go of the camera...
            if self.camera is not None:
                self.camera.release()
            # ...and close the window.
            cv2.destroyAllWindows()


def _wrap(text, n):
    # Splits text into lines of about n letters, with the later lines indented by 3 spaces.
    out, line = [], ""
    # Add the words one at a time.
    for word in text.split(" "):
        # Adding this word would make the line too long: finish the line...
        if len(line) + len(word) + 1 > n and line:
            out.append(line)
            # ...and start an indented one.
            line = "   " + word
        else:
            # Otherwise add the word to the line.
            line = (line + " " + word).strip() if line else word
    # Keep the last line too.
    if line:
        out.append(line)
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------------------

def build_parser():
    # Where the settings and calibration folders are.
    import gimble_paths as gpaths
    # The command-line options; the help text is the description at the top of this file.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Files: the wall layout, the old lens file, the LiDAR-camera numbers, and where to write the new lens and the combined calibration.
    ap.add_argument("--layout", default=gpaths.setting("target_layout.json"))
    ap.add_argument("--intrinsics", default=gpaths.setting("camera_intrinsics.json"))
    ap.add_argument("--extrinsics", default=gpaths.setting("lidar_camera_extrinsics.json"))
    ap.add_argument("--lens-out", default=gpaths.setting(GL.LENS_FILE))
    ap.add_argument("--calibration-out", default=gpaths.setting(GL.CALIB_FILE))
    ap.add_argument("--data-dir", default=gpaths.CALIBRATION)
    # The camera number and the window's size.
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--screen", default=None, help="WxH of the screen (the start screen passes it): the window is fitted to it")
    ap.add_argument("--windowed", action="store_true", help="(accepted for the start screen; this window is always a normal window)")
    ap.add_argument("--min-squares", type=int, default=2)
    # Options to recalculate without the camera: from a saved folder, a folder of pictures or a video.
    ap.add_argument("--save", action="store_true", help="With --solve-only / --images / --video: also write the files")
    ap.add_argument("--solve-only", metavar="LENS_SESSION_DIR", help="Recalculate from a saved lens_<time> folder (no camera)")
    ap.add_argument("--images", metavar="FOLDER", help="Use the pictures in a folder instead of the camera")
    ap.add_argument("--video", metavar="FILE", help="Use a video instead of the camera")
    ap.add_argument("--every", type=int, default=10, help="With --video: look at every Nth frame")
    ap.add_argument("--size", default=None, help="With --images/--video: picture size WxH (default: the one in camera_intrinsics.json)")
    return ap


def main(argv=None):
    # Read the options.
    args = build_parser().parse_args(argv)
    # The squares' positions on the wall.
    layout = cc.load_layout(args.layout)
    # Recalculate from a saved session (no camera).
    if args.solve_only:
        # Its picture size and the squares it found.
        size, dets = load_session(args.solve_only)
        return solve_and_print(dets, layout, size, args.save, args)
    # Use pictures or a video instead of the camera.
    if args.images or args.video:
        # The picture size was given as WxH...
        if args.size:
            size = tuple(int(v) for v in args.size.lower().split("x"))
        else:
            from lidar_camera_overlay import Intrinsics
            # ...otherwise it is the one in camera_intrinsics.json.
            i = Intrinsics(args.intrinsics)
            size = (i.width, i.height)
        # The pictures to look at.
        frames = frames_of_images(args.images) if args.images else frames_of_video(args.video, args.every)
        # Keep the useful ones (saved to disk only with --save).
        cap = dets_from_frames(frames, layout, size, args.min_squares, keep_dir=args.data_dir if args.save else None)
        return solve_and_print(cap.detections(), layout, size, args.save, args)
    # Otherwise open the live window.
    LensApp(args).run()
    return 0


if __name__ == "__main__":
    import gimble_paths
    # Refuse to start unless Calibrate Camera launched it.
    gimble_paths.require_calibration_launcher("calibrate_lens.py")
    # Run, and pass the result on as the exit code.
    sys.exit(main())
