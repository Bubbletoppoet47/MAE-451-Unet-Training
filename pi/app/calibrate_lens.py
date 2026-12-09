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
import argparse
import datetime
import glob
import json
import os
import sys
import threading
import time
from collections import deque

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("This script needs opencv-python:  pip install opencv-python")

import gimble_lens as GL
import lens_fit as LF
import calibrate_lidar_camera as cc
from lidar_camera_overlay import BG, PAD, PANEL_W, TXT, DIM, Ui, open_camera

GRID = (8, 6)                 # columns, rows of the coverage map
CELL_TARGET = 6               # corner points wanted in every cell
STEADY_FRAMES = 5             # the squares must hold still for this many frames
STEADY_PX = 0.35              # ... to within this (std of every corner, pixels)
COOLDOWN_S = 0.8
MIN_FIT_VIEWS = 12
RE_SOLVE_EVERY = 5            # new pictures between automatic fits
MAX_VIEWS = 300
SESSION_FILE = "lens_session.json"
GOOD_PX, OK_PX = 0.6, 1.2     # worst ring error that is called GOOD / OK


# ---------------------------------------------------------------------------------------------------------------------------
# The part that does not need a screen: what a picture shows, whether it is worth keeping, the pictures kept so far
# ---------------------------------------------------------------------------------------------------------------------------

class LensCapture:
    def __init__(self, layout, size, min_squares=2, detector=None):
        self.layout = layout
        self.size = (int(size[0]), int(size[1]))
        self.min_squares = int(min_squares)
        self.det = detector if detector is not None else cc.make_detector()
        self.views = []                                   # dict(name, ids, corners [(4,2)], image or None)
        self.grid = np.zeros((GRID[1], GRID[0]), int)     # corner points per cell
        self.recent = deque(maxlen=STEADY_FRAMES)         # (ids tuple, (n,4,2) corners) of the last frames
        self.last_t = 0.0
        self.session_dir = None

    # ---- what one picture shows ----
    def detect(self, frame):
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        out = dict(ids=[], corners=[])
        if ids is None:
            return out
        for c, i in sorted(zip(corners, ids.ravel()), key=lambda a: int(a[1])):
            if int(i) in self.layout:
                out["ids"].append(int(i))
                out["corners"].append(c.reshape(4, 2).astype(float))
        return out

    def cell_of(self, pts):
        w, h = self.size
        c = np.clip((pts[:, 0] / w * GRID[0]).astype(int), 0, GRID[0] - 1)
        r = np.clip((pts[:, 1] / h * GRID[1]).astype(int), 0, GRID[1] - 1)
        return r, c

    def gain(self, det):
        """How many of this picture's corner points land in cells that still want points."""
        if not det["ids"]:
            return 0
        pts = np.vstack(det["corners"])
        r, c = self.cell_of(pts)
        want = np.maximum(CELL_TARGET - self.grid, 0)
        add = np.zeros_like(self.grid)
        np.add.at(add, (r, c), 1)
        return int(np.minimum(add, want).sum())

    def far_from_all(self, det, px=80.0):
        """True when this picture's squares sit somewhere (middle of all corners) no kept picture had them."""
        if not det["ids"]:
            return False
        m = np.vstack(det["corners"]).mean(0)
        return all(np.hypot(*(m - np.vstack(v["corners"]).mean(0))) > px for v in self.views)

    def dup(self, det, px=12.0):
        """True when a kept picture shows the same squares in (nearly) the same places: the average corner moved less than px."""
        mine = dict(zip(det["ids"], det["corners"]))
        for v in self.views:
            common = [k for k in v["ids"] if k in mine]
            if not common:
                continue
            d = np.mean([np.hypot(*(mine[k] - v["corners"][v["ids"].index(k)]).T).mean() for k in common])
            if d < px:
                return True
        return False

    def worth(self, det):
        """(True, why) when the picture adds something."""
        if len(det["ids"]) < self.min_squares:
            return False, f"{len(det['ids'])} square(s) in view - need {self.min_squares}"
        if len(self.views) >= MAX_VIEWS:
            return False, "enough pictures"
        if self.dup(det):
            return False, "same as a picture already kept - move the rig"
        g = self.gain(det)
        if g >= 4:
            return True, f"adds {g} corner points where the map is thin"
        if self.far_from_all(det):
            return True, "a new place for the squares"
        return False, "nothing new here - move the squares to the red / orange cells"

    # ---- holding still ----
    def push(self, det):
        """Remembers this frame.  Returns True when the last STEADY_FRAMES frames show the same squares within STEADY_PX."""
        if not det["ids"]:
            self.recent.clear()
            return False
        if self.recent and self.recent[-1][0] != tuple(det["ids"]):
            self.recent.clear()
        self.recent.append((tuple(det["ids"]), np.array(det["corners"])))
        if len(self.recent) < STEADY_FRAMES:
            return False
        stack = np.array([r[1] for r in self.recent])
        return float(stack.std(axis=0).mean()) < STEADY_PX

    def steady_det(self):
        """The squares averaged over the held frames (less noise than one frame)."""
        ids = list(self.recent[-1][0])
        stack = np.array([r[1] for r in self.recent])
        return dict(ids=ids, corners=[c for c in stack.mean(axis=0)])

    # ---- keeping ----
    def add(self, frame, det, name=None):
        v = dict(name=name or f"view_{len(self.views) + 1:03d}", ids=list(det["ids"]),
                 corners=[np.array(c, float) for c in det["corners"]], image=frame)
        self.views.append(v)
        self._count(det, +1)
        self.last_t = time.time()
        self.recent.clear()
        if self.session_dir is not None:
            self.write_session()
        return v

    def _count(self, det, sign):
        if det["ids"]:
            r, c = self.cell_of(np.vstack(det["corners"]))
            np.add.at(self.grid, (r, c), sign)

    def undo(self):
        if self.views:
            v = self.views.pop()
            self._count(v, -1)
            if self.session_dir is not None:
                self.write_session()
            return True
        return False

    def clear(self):
        self.views.clear()
        self.grid[:] = 0
        self.recent.clear()
        self.session_dir = None

    def detections(self):
        return [dict(ids=v["ids"], corners=v["corners"], name=v["name"]) for v in self.views]

    def cells_ok(self):
        return int((self.grid >= CELL_TARGET).sum()), int(self.grid.size)

    # ---- the session folder ----
    def ensure_session(self, root):
        if self.session_dir is None:
            self.session_dir = os.path.join(root, "lens_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
            os.makedirs(self.session_dir, exist_ok=True)
        return self.session_dir

    def write_session(self):
        d = self.session_dir
        for v in self.views:
            p = os.path.join(d, v["name"] + ".jpg")
            if v.get("image") is not None and not os.path.exists(p):
                cv2.imwrite(p, v["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        data = dict(format="gimble-lens-session-1", size=list(self.size), saved=datetime.datetime.now().isoformat(timespec="seconds"),
                    views=[dict(name=v["name"], ids=v["ids"], corners=[c.tolist() for c in v["corners"]]) for v in self.views])
        tmp = os.path.join(d, SESSION_FILE + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, os.path.join(d, SESSION_FILE))


def load_session(path):
    """(size, [det dicts]) from a lens_<time> folder (or its lens_session.json)."""
    p = path if path.endswith(".json") else os.path.join(path, SESSION_FILE)
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    dets = [dict(ids=v["ids"], corners=[np.array(c, float) for c in v["corners"]], name=v["name"]) for v in d["views"]]
    return tuple(d["size"]), dets


# ---------------------------------------------------------------------------------------------------------------------------
# The fit, run on a thread so the picture never freezes
# ---------------------------------------------------------------------------------------------------------------------------

class Solver:
    def __init__(self):
        self.result = None
        self.error = ""
        self.busy = False
        self.n_views = 0
        self.lines = []
        self._th = None

    def start(self, dets, layout, size):
        if self.busy:
            return False
        views = LF.views_from_detections(dets, layout)
        if len(views) < MIN_FIT_VIEWS:
            return False
        self.busy, self.error = True, ""

        def work():
            try:
                self.result = LF.calibrate(views, size)
                self.n_views = len(views)
                self.lines = list(self.result["text"])
            except Exception as e:                       # noqa: BLE001 (shown on the screen)
                self.result, self.error = None, str(e)
            finally:
                self.busy = False

        self._th = threading.Thread(target=work, daemon=True)
        self._th.start()
        return True

    def join(self):
        if self._th is not None:
            self._th.join()


def quality(result):
    """('GOOD'|'OK'|'POOR', worst ring error px, outer-ring points) from a LF.calibrate result."""
    info = result[result["best"]]
    rings = info.get("holdout_rings") or info["rings"]
    errs = [r["rms_px"] for r in rings if r["rms_px"] is not None]
    worst = max(errs) if errs else float("inf")
    outer = rings[-1]["points"] if rings else 0
    q = "GOOD" if worst <= GOOD_PX else "OK" if worst <= OK_PX else "POOR"
    if outer < 40 and q == "GOOD":
        q = "OK"                                          # the corners have hardly been looked at
    return q, worst, outer


def corner_reach(result, size):
    """(angle of the picture's corner, angle the lens was checked to) in degrees, or None."""
    lens = result["lens"]
    w, h = size
    corner = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    if lens.model == "fisheye":
        l2 = GL.FisheyeLens(lens.K, lens.D, lens.size)
        l2.theta_max = l2.theta_mono
        rays, ok = l2.unproject(corner)
        if ok.any():
            return float(np.degrees(np.arccos(rays[ok, 2])).max()), float(lens.valid_theta_deg)
    return None


def fit_summary(result):
    best = result["best"]
    info = result[best]
    rings = info.get("holdout_rings") or info["rings"]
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
    lens = result["lens"]
    GL.save_lens(lens_path, lens, camera_index, fit=fit_summary(result))
    msgs = [f"Saved {os.path.basename(lens_path)} (old one kept as .bak)"]
    try:
        from lidar_camera_overlay import write_combined_calibration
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
    cap = LensCapture(layout, size, min_squares)
    n = 0
    for fr in frames:
        n += 1
        if (fr.shape[1], fr.shape[0]) != cap.size:
            log(f"picture {n}: {fr.shape[1]}x{fr.shape[0]} but the lens is for {cap.size[0]}x{cap.size[1]} - skipped")
            continue
        det = cap.detect(fr)
        ok, _ = cap.worth(det)
        if ok:
            if keep_dir:
                cap.ensure_session(keep_dir)
            cap.add(fr, det)
    log(f"{n} pictures looked at, {len(cap.views)} kept")
    return cap


def frames_of_images(folder):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    paths = sorted(p for e in exts for p in glob.glob(os.path.join(folder, e)))
    for p in paths:
        im = cv2.imread(p)
        if im is not None:
            yield im


def frames_of_video(path, every=10):
    cap = cv2.VideoCapture(path)
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield fr
        i += 1
    cap.release()


def solve_and_print(dets, layout, size, save, args):
    views = LF.views_from_detections(dets, layout)
    print(f"{len(views)} pictures with squares")
    if len(views) < MIN_FIT_VIEWS:
        print(f"Need at least {MIN_FIT_VIEWS} pictures.")
        return 1
    res = LF.calibrate(views, size, log=print)
    print("\n".join(res["text"]))
    q, worst, outer = quality(res)
    print(f"Quality: {q} (worst ring {worst:.2f} px, {outer} corner points in the outer ring)")
    cr = corner_reach(res, size)
    if cr:
        print(f"The picture's corners lie {cr[0]:.0f} deg off the axis; the lens is checked to {cr[1]:.0f} deg.")
    if save:
        for m in save_result(res, size, args.camera if args.camera is not None else _camera_index(args),
                             args.lens_out, args.calibration_out, args.extrinsics):
            print(m)
    else:
        print("(Add --save to write camera_lens.json.)")
    return 0


def _camera_index(args):
    try:
        from lidar_camera_overlay import Intrinsics
        return Intrinsics(args.intrinsics).camera_index
    except Exception:                                    # noqa: BLE001
        return 0


# ---------------------------------------------------------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------------------------------------------------------

class LensApp:
    def __init__(self, args, camera=None):
        self.args = args
        from lidar_camera_overlay import Intrinsics
        intr = Intrinsics(args.intrinsics)
        self.size = (intr.width, intr.height)
        self.cam_idx = args.camera if args.camera is not None else intr.camera_index
        self.layout = cc.load_layout(args.layout)
        self.cap = LensCapture(self.layout, self.size, args.min_squares)
        self.solver = Solver()
        self.solved_at = 0
        self.auto = True
        self.show_map = True
        self.scale = args.scale
        if getattr(args, "screen", None):                  # started from the start screen: fit the window to the screen
            try:
                sw, sh = (int(v) for v in args.screen.lower().split("x"))
                self.scale = max(0.5, min((sw - PANEL_W) / self.size[0], sh / self.size[1], 2.5))
            except ValueError:
                pass
        self.running = True
        self.msg, self.msg_until = "", 0.0
        self.why = ""
        self.mouse = (0, 0)
        self.held = None
        self.det = dict(ids=[], corners=[])
        self.camera = camera if camera is not None else self._open(self.cam_idx)
        if self.camera is None:
            sys.exit("No camera could be opened (0 to 15 were tried). Is the USB camera plugged in, and is another program using it?")
        self.ui = Ui(int(self.size[0] * self.scale))
        self._build_ui()

    def _open(self, idx):
        """The camera number saved in camera_intrinsics.json first; it was found on another computer, so it may not be this one's (a Pi's camera
        is often /dev/video0 where the file says 1), so when it does not open the others are tried, 0 to 15, the way Record data finds its camera."""
        for i in [idx] + [j for j in range(16) if j != idx]:
            cap = open_camera(i, self.size[0], self.size[1])
            if cap is not None:
                if i != idx:
                    print(f"Camera {idx} did not open: using /dev/video{i}")
                self.cam_idx = i
                return cap
        return None

    def flash(self, text, secs=3.0):
        self.msg, self.msg_until = text, time.time() + secs

    # ---- actions ----
    def capture(self, force=True):
        det = self.cap.steady_det() if len(self.cap.recent) >= 2 else self.det
        if not det["ids"]:
            return self.flash("No squares in view")
        if len(det["ids"]) < self.cap.min_squares and force:
            self.flash(f"Only {len(det['ids'])} square(s) - kept anyway, but 2+ is better")
        self.cap.ensure_session(self.args.data_dir)
        v = self.cap.add(self.frame.copy(), det)
        self.flash(f"Picture {len(self.cap.views)} kept ({len(v['ids'])} squares)", 1.5)
        self.maybe_solve()

    def undo(self):
        if self.cap.undo():
            self.flash(f"Removed the last picture ({len(self.cap.views)} left)")

    def clear(self):
        self.cap.clear()
        self.solver.result = None
        self.solver.lines = []
        self.flash("Cleared all pictures")

    def maybe_solve(self, force=False):
        n = len(self.cap.views)
        if n < MIN_FIT_VIEWS:
            return
        if force or n - self.solved_at >= RE_SOLVE_EVERY:
            if self.solver.start(self.cap.detections(), self.layout, self.size):
                self.solved_at = n

    def save(self):
        r = self.solver.result
        if r is None:
            self.maybe_solve(True)
            return self.flash(f"Need {MIN_FIT_VIEWS}+ pictures and a result first" if len(self.cap.views) < MIN_FIT_VIEWS
                              else "Working out the lens - press Save again in a moment", 4)
        if self.solver.n_views != len(self.cap.views) and not self.solver.busy:
            self.maybe_solve(True)                         # pictures came after this result: save it only if still wanted
        q, worst, _ = quality(r)
        for m in save_result(r, self.size, self.cam_idx, self.args.lens_out, self.args.calibration_out, self.args.extrinsics):
            print(m)
        self.flash(f"Lens saved ({q}, worst ring {worst:.2f} px). Quit to go on to the LiDAR alignment.", 8)

    # ---- UI ----
    def _build_ui(self):
        u = self.ui
        u.header("Capture")
        u.buttons([("Capture (SPACE)", self.capture, False)])
        u.buttons([("Undo last", self.undo, False), ("Clear all", self.clear, False)])
        u.check("Auto-capture", lambda: self.auto, lambda v: setattr(self, "auto", v))
        u.check("Show coverage map", lambda: self.show_map, lambda v: setattr(self, "show_map", v))
        u.stepper("Min squares", lambda: f"{self.cap.min_squares}",
                  lambda: setattr(self.cap, "min_squares", max(1, self.cap.min_squares - 1)),
                  lambda: setattr(self.cap, "min_squares", min(4, self.cap.min_squares + 1)))
        u.buttons([("Work out lens", lambda: self.maybe_solve(True), False)])
        u.buttons([("Save lens", self.save, False)])
        u.buttons([("Quit", lambda: setattr(self, "running", False), False)])
        self.text_y = u.y + 6

    def on_mouse(self, event, x, y, flags, _):
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            hit = self.ui.hit(x, y)
            if hit and hit[2] is None:
                hit[0]()

    def key(self, k):
        if k in (255, 0, -1):
            return
        c = chr(k) if 0 < k < 128 else ""
        if k == 27 or c == "q":
            self.running = False
        elif k == 32:
            self.capture()
        elif c == "u":
            self.undo()
        elif c == "a":
            self.auto = not self.auto
        elif c == "m":
            self.show_map = not self.show_map
        elif c == "s":
            self.save()

    # ---- per frame ----
    def process(self, frame):
        self.frame = frame
        self.det = self.cap.detect(frame)
        steady = self.cap.push(self.det)
        now = time.time()
        if self.auto:
            if not self.det["ids"]:
                self.why = "no squares in view"
            elif len(self.det["ids"]) < self.cap.min_squares:
                self.why = f"{len(self.det['ids'])} square(s) - need {self.cap.min_squares}"
            elif not steady:
                self.why = "hold still ..."
            elif now - self.cap.last_t < COOLDOWN_S:
                self.why = "wait ..."
            else:
                ok, why = self.cap.worth(self.cap.steady_det())
                self.why = why
                if ok:
                    self.capture(force=False)
        else:
            self.why = "auto-capture is off: press SPACE"

    def render(self, frame):
        sc = self.scale
        img = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
        if self.show_map:
            ov = img.copy()
            cw, ch = w / GRID[0], h / GRID[1]
            for r in range(GRID[1]):
                for c in range(GRID[0]):
                    n = self.cap.grid[r, c]
                    if n >= CELL_TARGET:
                        continue
                    col = (0, 0, 255) if n == 0 else (0, 140, 255)
                    cv2.rectangle(ov, (int(c * cw), int(r * ch)), (int((c + 1) * cw), int((r + 1) * ch)), col, -1)
            img = cv2.addWeighted(ov, 0.22, img, 0.78, 0)
            for c in range(1, GRID[0]):
                cv2.line(img, (int(c * cw), 0), (int(c * cw), h), (90, 90, 90), 1)
            for r in range(1, GRID[1]):
                cv2.line(img, (0, int(r * ch)), (w, int(r * ch)), (90, 90, 90), 1)
        for i, c in zip(self.det["ids"], self.det["corners"]):
            p = (c * sc).astype(np.int32)
            cv2.polylines(img, [p], True, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(img, str(i), tuple(p[0] + [4, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        lines = [(f"{len(self.det['ids'])} square(s) | {self.why}", (255, 255, 255))]
        if time.time() < self.msg_until:
            lines.append((self.msg, (0, 255, 255)))
        for i, (t_, c_) in enumerate(lines):
            cv2.putText(img, t_, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t_, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c_, 1, cv2.LINE_AA)
        return img

    def panel_text(self):
        L = []
        n = len(self.cap.views)
        ok, tot = self.cap.cells_ok()
        L.append((f"Pictures: {n}   (12+ to fit, 60-100 is good)", TXT))
        L.append((f"Map cells with enough corners: {ok}/{tot}", TXT))
        L.append(("Red/orange cells: move the squares there.", DIM))
        L.append(("Tilt the rig between pictures.", DIM))
        L.append(("", TXT))
        s = self.solver
        if s.busy:
            L.append(("Working out the lens ...", (0, 200, 255)))
        if s.error:
            L.append((f"Fit failed: {s.error}", (0, 0, 255)))
        if s.result is not None:
            r = s.result
            q, worst, outer = quality(r)
            col = {"GOOD": (120, 220, 120), "OK": (0, 200, 255), "POOR": (0, 140, 255)}[q]
            L.append((f"Result ({s.n_views} pictures)", (120, 220, 120)))
            for t_ in s.lines:
                for chunk in _wrap(t_, 46):
                    L.append((chunk, TXT))
            L.append((f"Quality: {q}  (worst ring {worst:.2f} px)", col))
            cr = corner_reach(r, self.size)
            if cr:
                L.append((f"corners at {cr[0]:.0f} deg, lens checked to {cr[1]:.0f}", TXT if cr[1] >= cr[0] - 1 else (0, 140, 255)))
                if cr[1] < cr[0] - 1:
                    L.append(("-> capture with squares in the corners", (0, 140, 255)))
        else:
            L.append((f"The result appears after {MIN_FIT_VIEWS} pictures.", DIM))
        return L

    def compose(self, img):
        H = max(img.shape[0], self.text_y + 22 * 24)
        canvas = np.full((H, img.shape[1] + PANEL_W, 3), BG, np.uint8)
        canvas[:img.shape[0], :img.shape[1]] = img
        self.ui.x0 = img.shape[1]
        self.ui.draw(canvas, self.mouse)
        y = self.text_y + 14
        x = img.shape[1] + PAD
        for t_, col in self.panel_text():
            cv2.putText(canvas, t_, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            y += 17
        return canvas

    def run(self, max_frames=None):
        win = "Lens calibration"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)
        self.frame = np.zeros((self.size[1], self.size[0], 3), np.uint8)
        n = 0
        try:
            while self.running:
                ok, fr = self.camera.read()
                if ok:
                    if (fr.shape[1], fr.shape[0]) != self.size:
                        self.flash(f"Camera gives {fr.shape[1]}x{fr.shape[0]}, the lens is for {self.size[0]}x{self.size[1]}!", 6)
                    else:
                        self.process(fr)
                cv2.imshow(win, self.compose(self.render(self.frame)))
                self.key(cv2.waitKey(1) & 0xFF)
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                n += 1
                if max_frames is not None and n >= max_frames:
                    break
        finally:
            self.solver.join()
            if self.camera is not None:
                self.camera.release()
            cv2.destroyAllWindows()


def _wrap(text, n):
    out, line = [], ""
    for word in text.split(" "):
        if len(line) + len(word) + 1 > n and line:
            out.append(line)
            line = "   " + word
        else:
            line = (line + " " + word).strip() if line else word
    if line:
        out.append(line)
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------------------

def build_parser():
    import gimble_paths as gpaths
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default=gpaths.setting("target_layout.json"))
    ap.add_argument("--intrinsics", default=gpaths.setting("camera_intrinsics.json"))
    ap.add_argument("--extrinsics", default=gpaths.setting("lidar_camera_extrinsics.json"))
    ap.add_argument("--lens-out", default=gpaths.setting(GL.LENS_FILE))
    ap.add_argument("--calibration-out", default=gpaths.setting(GL.CALIB_FILE))
    ap.add_argument("--data-dir", default=gpaths.CALIBRATION)
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--screen", default=None, help="WxH of the screen (the start screen passes it): the window is fitted to it")
    ap.add_argument("--windowed", action="store_true", help="(accepted for the start screen; this window is always a normal window)")
    ap.add_argument("--min-squares", type=int, default=2)
    ap.add_argument("--save", action="store_true", help="With --solve-only / --images / --video: also write the files")
    ap.add_argument("--solve-only", metavar="LENS_SESSION_DIR", help="Recalculate from a saved lens_<time> folder (no camera)")
    ap.add_argument("--images", metavar="FOLDER", help="Use the pictures in a folder instead of the camera")
    ap.add_argument("--video", metavar="FILE", help="Use a video instead of the camera")
    ap.add_argument("--every", type=int, default=10, help="With --video: look at every Nth frame")
    ap.add_argument("--size", default=None, help="With --images/--video: picture size WxH (default: the one in camera_intrinsics.json)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    layout = cc.load_layout(args.layout)
    if args.solve_only:
        size, dets = load_session(args.solve_only)
        return solve_and_print(dets, layout, size, args.save, args)
    if args.images or args.video:
        if args.size:
            size = tuple(int(v) for v in args.size.lower().split("x"))
        else:
            from lidar_camera_overlay import Intrinsics
            i = Intrinsics(args.intrinsics)
            size = (i.width, i.height)
        frames = frames_of_images(args.images) if args.images else frames_of_video(args.video, args.every)
        cap = dets_from_frames(frames, layout, size, args.min_squares, keep_dir=args.data_dir if args.save else None)
        return solve_and_print(cap.detections(), layout, size, args.save, args)
    LensApp(args).run()
    return 0


if __name__ == "__main__":
    import gimble_paths
    gimble_paths.require_calibration_launcher("calibrate_lens.py")
    sys.exit(main())
