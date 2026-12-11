"""
lidar_camera_overlay.py

Live camera view with the Unitree L2's points drawn on top of it, colored by
distance. Uses the real lens model from camera_intrinsics.json (focal length,
optical center AND distortion coefficients, via cv2.projectPoints), plus the
LiDAR-to-camera mounting offset.

How the projection works
------------------------
Every LiDAR point p_l is moved into the camera's own frame
(x = right, y = down, z = forward, the OpenCV convention):

    p_c = R_adj @ ( M @ p_l  -  c )

  M      3x3 axis map: which LiDAR axis is the camera's right / down / forward.
         Starts from --forward-axis / --right-axis (the L2's +z is forward on
         your rig, per lidar_live_viewer.py) and you can cycle through all 24
         possible mountings live with the 'n' key if the first guess is wrong.
  c      where the camera sits relative to the LiDAR, in camera-aligned axes.
         Starts from your measured separation (--baseline-in 3.76, camera on
         the --camera-side of the LiDAR) and is nudged live.
  R_adj  a small yaw/pitch/roll correction for the mounting not being
         perfectly square. This is the one you'll actually tune.

Then p_c is projected to pixels with the calibrated camera matrix + distortion.

First-run procedure (takes a minute)
------------------------------------
  1. Point the rig at something with clear edges a few meters away (a door
     frame, a table edge, a box on the floor).
  2. If the dots are mirrored, upside-down, or sideways, press 'n' until they
     sit roughly on the right things (that fixes the axis map).
  3. Nudge with j/l (yaw), i/k (pitch), u/o (roll) until the dots hug the
     object edges at BOTH near and far range. If near things are still off
     sideways while far things line up, tune a/d (sideways offset).
  4. Press 'p' to save. Next run loads lidar_camera_extrinsics.json automatically.

Controls
--------
Everything is on the panel to the right of the video: click the buttons and
checkboxes (hold a < > ^ v button to repeat), or CLICK ANY NUMBER (yaw, pitch,
roll, shifts, camera #, ...) and type a value: Enter applies, Tab applies and
jumps to the next number, Esc cancels. Keyboard shortcuts still work
(click the video window first):

    n / N     next / previous axis mounting       c / C   next / previous camera
    j / l     dots left / right (yaw)             i / k   dots up / down (pitch)
    u / o     roll ccw / cw                       a / d   dots left / right (offset)
    w / s     dots up / down (offset)             r / f   depth offset +/-
    , / .     smaller / larger rotation step      [ / ]   LiDAR window shorter / longer
    - / =     color scale far end                 g       toggle dots
    p         save alignment                      SPACE   snapshot PNG
    v         start / stop recording              0       reset fine adjustments
    b         reload saved calibration
    q / Esc   quit

Notes
-----
* The camera and LiDAR are ~9.5 cm apart, so at very short range (< 1 m) the
  LiDAR sees slightly around objects the camera can't. Alignment is best judged
  at 2-5 m.
* Camera and LiDAR are not hardware-synchronized. Keep the rig steady or move
  slowly; the window key ([ ]) trades density against smear.
* The intrinsics were calibrated at 640x480. If the camera opens at another
  size, the matrix is rescaled, but for best accuracy leave it at 640x480.

Usage:
    python lidar_camera_overlay.py
    python lidar_camera_overlay.py --camera 0 --camera-side left
    python lidar_camera_overlay.py --scale 2 --record overlay.mp4
    python lidar_camera_overlay.py --selftest
"""
import argparse  # command-line options
import itertools  # makes the 24 axis mappings
import json  # reads and writes the settings files
import os  # file paths
import sys  # exit messages and the operating system's name
import time  # clocks

import numpy as np  # numpy: arrays

try:
    import cv2  # OpenCV: the camera, the drawing and the window
except ImportError:
    # Stop with a clear message when OpenCV is missing.
    sys.exit("This script needs opencv-python:  pip install opencv-python")

import gimble_lens as GL  # the lens models

IN_TO_M = 0.0254  # metres in an inch
HERE = os.path.dirname(os.path.abspath(__file__))  # the folder this file is in
# The six axis directions, by name, as (x, y, z) arrows.
AXIS_VECS = {
    "+x": (1, 0, 0), "-x": (-1, 0, 0),
    "+y": (0, 1, 0), "-y": (0, -1, 0),
    "+z": (0, 0, 1), "-z": (0, 0, -1),
}


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def proper_rotations_24():
    """All axis-aligned rotations (signed permutation matrices with det +1)."""
    mats = []
    # Every way of ordering the three axes...
    for perm in itertools.permutations(range(3)):
        # ...and every choice of signs.
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            # Put one +1 or -1 in each row.
            for i, (p, s) in enumerate(zip(perm, signs)):
                M[i, p] = s
            # Keep only true rotations, not mirror images (24 of the 48).
            if np.linalg.det(M) > 0:
                mats.append(M)
    return mats


def axis_map(forward, right):
    """Rows = camera x (right), y (down), z (forward) expressed in LiDAR axes."""
    # The forward direction...
    f = np.array(AXIS_VECS[forward], float)
    # ...and the right direction, as arrows.
    r = np.array(AXIS_VECS[right], float)
    # They must be different axes.
    if abs(f @ r) > 0.5:
        raise SystemExit("--forward-axis and --right-axis must be different axes")
    d = np.cross(f, r)  # down = forward x right  (right x down = forward)
    # The rows are right, down and forward.
    return np.vstack([r, d, f])


def rot_adj(yaw_deg, pitch_deg, roll_deg):
    # The three angles, in radians.
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    # A turn about the vertical axis (yaw)...
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    # ...about the sideways axis (pitch)...
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    # ...and about the forward axis (roll).
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    # Yaw is applied first, then pitch, then roll.
    return Rz @ Rx @ Ry


# Where the camera is relative to the LiDAR: an axis mapping M, the camera's position c, and three small correction angles.
class Extrinsics:
    def __init__(self, M, cam_pos):
        # The axis mapping.
        self.M = np.array(M, float)
        self.c = np.array(cam_pos, float)      # camera position, camera-aligned axes (m)
        self.ang = np.zeros(3)                 # yaw, pitch, roll (deg)

    def to_camera(self, pts_lidar):
        # The small correction rotation.
        R = rot_adj(*self.ang)
        # Map the points onto the camera's axes, take off the camera's position, then apply the correction.
        return (pts_lidar @ self.M.T - self.c) @ R.T

    def to_json(self):
        # What is saved in the alignment file.
        return {"axis_map_rows_are_camera_xyz_in_lidar_axes": self.M.tolist(),
                "camera_position_m": self.c.tolist(),
                "yaw_pitch_roll_deg": self.ang.tolist()}

    @staticmethod
    def from_json(d):
        # Make it from the saved mapping and position...
        e = Extrinsics(d["axis_map_rows_are_camera_xyz_in_lidar_axes"], d["camera_position_m"])
        # ...and set the saved angles.
        e.ang = np.array(d["yaw_pitch_roll_deg"], float)
        return e


class Intrinsics:
    """The camera's lens.  camera_intrinsics.json is the old model (pinhole + radial/tangential, measured in the middle of the picture).
    When camera_lens.json (from calibrate_lens.py) lies next to it and fits the picture size, THAT lens is used instead:

        .K, .dist     what every program passes on to project():  K the camera matrix, dist either the old coefficient array or
                      a gimble_lens lens object (project() knows both)
        .lens         the lens object, always (an old-model RadtanLens when there is no camera_lens.json)
        .legacy_K, .legacy_dist   always the old file's numbers (recordings keep them for programs that only know the old model)
    """

    def __init__(self, path, use_lens=True):
        with open(path) as f:
            d = json.load(f)
        # The picture size that the camera file is for.
        self.width = d["resolution"]["width"]
        self.height = d["resolution"]["height"]
        # The camera matrix...
        self.K = np.array(d["camera_matrix"], float)
        # ...and the distortion numbers.
        self.dist = np.array(d["distortion_coefficients"], float)
        # The camera number saved in the file (0 if there is none).
        self.camera_index = d.get("camera_index", 0)
        # Keep a copy of these old numbers.
        self.legacy_K, self.legacy_dist = self.K.copy(), self.dist.copy()
        # The old model, as a lens object.
        self.lens = GL.RadtanLens(self.K, self.dist, (self.width, self.height))
        self.lens_info = None                      # the camera_lens.json content when it is in use
        # Where a camera_lens.json would be: next to this file.
        self.lens_file = os.path.join(os.path.dirname(os.path.abspath(path)), GL.LENS_FILE)
        # A new lens file is there, and it is wanted.
        if use_lens and os.path.exists(self.lens_file):
            # Read it.
            lens, info = GL.load_lens(self.lens_file)
            # Use it only when it is for this picture size.
            if lens is not None and lens.size == (self.width, self.height):
                self.lens, self.lens_info = lens, info
                # The camera matrix comes from the new lens, and dist becomes the lens object.
                self.K, self.dist = lens.K.copy(), lens
                # The new file may name the camera too.
                self.camera_index = info.get("camera_index", self.camera_index)

    @property
    def model(self):
        # The lens model's name, or "legacy" while the old numbers are in use.
        return self.lens.model if self.lens_info is not None else "legacy"

    def scaled_to(self, w, h):
        # Already the right size.
        if (w, h) == (self.width, self.height):
            return self.K, self.dist
        # A new lens knows how to scale itself.
        if self.lens_info is not None:
            l2 = self.lens.scaled_to(w, h)
            return l2.K.copy(), l2
        # The old numbers: scale by how much larger or smaller the picture is...
        sx, sy = w / self.width, h / self.height
        K = self.K.copy()
        # ...the first row of the matrix by the width ratio...
        K[0, :] *= sx
        # ...and the second by the height ratio.
        K[1, :] *= sy
        # The distortion numbers do not change.
        return K, self.dist


def extrinsics_Rt(ext):
    """(R, t) with p_cam = R @ p_lidar + t from an Extrinsics object."""
    Radj = rot_adj(*ext.ang)
    # The rotation, and the shift that goes with it.
    return Radj @ ext.M, -Radj @ ext.c


def calibration_from_settings(lens, extrinsics_path):
    """dict(R, t, note, ext_json) for lens + the saved LiDAR alignment (default axes when there is none).  The note says so when the
    alignment was found with another lens (calibrate_lidar_camera.py writes the lens it used into the file)."""
    # The default alignment: this axis mapping, with the camera 9.55 cm to the side.
    ext = Extrinsics(np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1.0]]), [0.0955, 0.0, 0.0])
    # The note to show, and the file's contents (none yet).
    note, ext_json = "NOT CALIBRATED - using default axes", None
    # Use the saved alignment when there is one.
    if extrinsics_path and os.path.exists(extrinsics_path):
        try:
            with open(extrinsics_path) as f:
                d = json.load(f)
            # The saved alignment.
            ext, ext_json = Extrinsics.from_json(d), d
            # The block that records how it was made, if any.
            c = d.get("calibration")
            # The note: the date and number of views, or "saved by hand".
            note = f"Calibrated {c['saved'][:10]}, {c['views']} views" if c else "Alignment saved by hand"
            # The lens the alignment was found with.
            lid = (c or {}).get("lens_id") if c else None
            # The lens is different now: say so.
            if lid and lens is not None and lid != GL.lens_id(lens):
                note += " - made with another lens: run Calibrate Camera again"
        except (OSError, KeyError, ValueError, TypeError):
            pass
    # As a rotation and a shift.
    R, t = extrinsics_Rt(ext)
    return dict(R=R, t=t, note=note, ext_json=ext_json)


def write_combined_calibration(lens, extrinsics_path, out_path):
    """Writes gimble_calibration.json: the lens + the LiDAR alignment as they are now (what OpenPara's Trainer takes)."""
    cal = calibration_from_settings(lens, extrinsics_path)
    # Write them together in one file.
    return GL.write_calibration_file(out_path, lens, cal["R"], cal["t"], cal["note"])


def project(pts_cam, K, dist, w, h, zmin=0.15):
    """pts_cam: (N,3) in camera frame. Returns (u, v, depth) for points that land in the image.
    dist is the old coefficient array (then K and dist are used as always) or a gimble_lens lens object (then the lens does it all)."""
    # A lens object: it does everything itself.
    if hasattr(dist, "project_pixels"):
        return dist.project_pixels(pts_cam, w, h, zmin)
    # The depth in front of the camera.
    z = pts_cam[:, 2]
    # The sideways and downward distances.
    x, y = pts_cam[:, 0], pts_cam[:, 1]
    ok = (z > zmin) & ((x * x + y * y) < 4.0 * z * z)   # in front, within ~63 deg of the axis
    # Keep only the points that pass.
    p = pts_cam[ok]
    # None do: return empty lists.
    if len(p) == 0:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    # OpenCV projects them with the camera matrix and the distortion.
    uv, _ = cv2.projectPoints(p.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    # As a list of (u, v) pixels.
    uv = uv.reshape(-1, 2)
    # Which of them land inside the picture.
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    # Keep those, with their depths.
    uv, depth = uv[inside], p[inside, 2]
    return uv[:, 0], uv[:, 1], depth


def draw_dots(img, u, v, depth, near, far, radius):
    if len(u) == 0:
        return 0
    order = np.argsort(-depth)                 # far first so near points end up on top
    u, v, depth = u[order], v[order], depth[order]
    # Where each depth sits between near and far, from 0 to 1.
    t = np.clip((depth - near) / max(far - near, 1e-6), 0, 1)
    # A colour for each: near is red and far is blue (turbo colour map).
    colors = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)
    colors = colors.reshape(-1, 3)
    h, w = img.shape[:2]
    # Each dot's pixel position.
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    # Paint a round dot of the given radius:
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            # keep the offsets that lie inside the circle...
            if dx * dx + dy * dy <= radius * radius:
                # ...clipped so they stay inside the picture.
                img[np.clip(vi + dy, 0, h - 1), np.clip(ui + dx, 0, w - 1)] = colors
    # The number of dots drawn.
    return len(u)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------


def open_camera(index, width, height):
    # The camera backends to try: DirectShow on Windows, V4L2 elsewhere, then any.
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_V4L2, cv2.CAP_ANY]
    for be in backends:
        # Try to open the camera.
        cap = cv2.VideoCapture(index, be)
        if cap.isOpened():
            # Ask for this picture size.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            # Check that a frame really arrives.
            ok, _ = cap.read()
            # It does: use this camera.
            if ok:
                return cap
            # No picture: let go and try the next backend.
            cap.release()
    # None of them worked.
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _captures_dir():
    """Where this tool's own pictures and videos go: overlay_captures/ on the drive (not between the programs)."""
    import gimble_paths as gpaths
    d = os.path.join(gpaths.ROOT, "overlay_captures")
    os.makedirs(d, exist_ok=True)
    return d


def selftest():
    """Projects known camera-frame points, sends them through the inverse of the
    LiDAR->camera transform and back, and checks they hit the same pixels."""
    import gimble_paths as gpaths
    # Use the real camera file when it exists...
    intr = Intrinsics(gpaths.setting("camera_intrinsics.json")) \
        if os.path.exists(gpaths.setting("camera_intrinsics.json")) else None
    # ...otherwise some typical numbers.
    if intr is None:
        K = np.array([[240, 0, 296], [0, 240, 216.5], [0, 0, 1.0]])
        dist = np.array([-0.0176, 0.018, 0.0002, 0.0006, -0.016])
    else:
        K, dist = intr.K, intr.dist
    # All 24 axis mappings.
    rots = proper_rotations_24()
    # There are exactly 24, and each is a true rotation.
    assert len(rots) == 24 and all(abs(np.linalg.det(r) - 1) < 1e-9 for r in rots)
    M = axis_map("+z", "-x")
    # This mapping flips x and y and keeps z.
    assert np.allclose(M, np.diag([-1, -1, 1]))
    # A test alignment...
    ext = Extrinsics(M, [0.0955, 0.0, 0.0])
    # ...with small correction angles.
    ext.ang = np.array([1.5, -0.8, 0.4])
    rng = np.random.default_rng(0)
    # 500 random points in front of the camera.
    pc = np.column_stack([rng.uniform(-3, 3, 500), rng.uniform(-2, 2, 500), rng.uniform(1, 12, 500)])
    # build lidar points that the transform maps onto pc
    R = rot_adj(*ext.ang)
    pl = ((pc @ R) + ext.c) @ np.linalg.inv(M).T
    # Send them through the transform.
    back = ext.to_camera(pl)
    # They must come back to where they began.
    assert np.allclose(back, pc, atol=1e-9), "transform round-trip failed"
    # Project them after the round trip...
    u, v, d = project(back, K, dist, 640, 480)
    # ...and project the originals.
    u2, v2, d2 = project(pc, K, dist, 640, 480)
    # The pixels must match, and plenty of points land in the picture.
    assert np.allclose(u, u2) and len(u) > 50
    # a point straight ahead of the camera lands near the principal point
    uu, vv, _ = project(np.array([[0, 0, 5.0]]), K, dist, 640, 480)
    assert abs(uu[0] - K[0, 2]) < 1e-6 and abs(vv[0] - K[1, 2]) < 1e-6
    # baseline sanity: a point straight ahead of the LiDAR, camera 9.55 cm to its right,
    # must appear LEFT of the image center
    e2 = Extrinsics(M, [0.0955, 0, 0])
    uu, _, _ = project(e2.to_camera(np.array([[0, 0, 5.0]])), K, dist, 640, 480)
    assert uu[0] < K[0, 2] - 3
    # key semantics: positive yaw moves dots right, positive pitch up, positive roll clockwise
    e3 = Extrinsics(M, [0, 0, 0]); e3.ang = np.array([2.0, 0, 0])
    uu, _, _ = project(e3.to_camera(np.array([[0, 0, 5.0]])), K, dist, 640, 480)
    assert uu[0] > K[0, 2]
    e3.ang = np.array([0, 2.0, 0])
    _, vv, _ = project(e3.to_camera(np.array([[0, 0, 5.0]])), K, dist, 640, 480)
    assert vv[0] < K[1, 2]
    # drawing
    # A black picture.
    img = np.zeros((480, 640, 3), np.uint8)
    # Draw the dots from the first projection.
    n = draw_dots(img, u, v, d, 1, 12, 2)
    # Every dot was counted and something was drawn.
    assert n == len(u) and img.any()
    print("selftest passed: transform round-trip, baseline direction, key directions, drawing OK")


# ---------------------------------------------------------------------------
# On-screen controls
# ---------------------------------------------------------------------------

PANEL_W = 300  # the side panel's width, in pixels
ROW_H = 26  # the height of a panel row
PAD = 8  # the gap around the panel's items
BG = (38, 38, 38)  # the panel's background colour (blue, green, red)
BTN = (75, 75, 75)  # a button's colour
BTN_HOVER = (110, 110, 110)  # a button's colour with the mouse over it
ON = (60, 160, 60)  # the colour of a switched-on tick box
TXT = (235, 235, 235)  # the text colour
DIM = (160, 160, 160)  # the colour of less important text
HEAD = (255, 200, 90)  # the colour of headings


def _in(rect, x, y):
    x0, y0, x1, y1 = rect
    # True when the point (x, y) is inside the rectangle.
    return x0 <= x < x1 and y0 <= y < y1


class Ui:
    """Tiny immediate-mode widget set drawn straight into the OpenCV canvas."""

    def __init__(self, x0):
        # Where the panel starts (its left edge).
        self.x0 = x0
        # Where the next row goes.
        self.y = PAD
        # Every item added, in order.
        self.items = []
        self.edit = None      # stepper item currently being typed into
        self.buf = ""  # the text being typed
        self.fresh = False    # first keypress replaces the old value

    def _row(self, gap=0):
        # The next row's rectangle (left, top, right, bottom).
        r = (self.x0 + PAD, self.y, self.x0 + PANEL_W - PAD, self.y + ROW_H - 4)
        # Move down for the next one.
        self.y += ROW_H + gap
        return r

    def note(self, text):
        r = self._row()
        # Add a line of small text.
        self.items.append(dict(t="note", rect=r, text=text))

    def header(self, text):
        # A little extra space above a heading.
        self.y += 4
        r = self._row()
        # Add the heading.
        self.items.append(dict(t="head", rect=r, text=text))

    def buttons(self, specs):
        """specs: list of (label, fn, repeat). Equal-width buttons in one row."""
        r = self._row()
        n = len(specs)
        # The width of each button, with 6 pixels between them.
        w = (r[2] - r[0] - 6 * (n - 1)) / n
        for i, (label, fn, rep) in enumerate(specs):
            # Its left edge.
            x0 = int(r[0] + i * (w + 6))
            # Add the button: its rectangle, label, what it does and whether it repeats when held.
            self.items.append(dict(t="btn", rect=(x0, r[1], int(x0 + w), r[3]), label=label,
                                   fn=fn, repeat=rep))

    def check(self, label, get, setter):
        r = self._row()
        # Add a tick box: its label, how to read it and how to change it.
        self.items.append(dict(t="chk", rect=r, label=label, get=get, set=setter))

    def stepper(self, label, val, dec, inc, repeat=False, dec_label="-", inc_label="+",
                raw=None, setv=None):
        r = self._row()
        # The width of each small button and of the number box.
        bw, vw = 30, 90
        # The right-hand button's rectangle...
        irect = (r[2] - bw, r[1], r[2], r[3])
        # ...and the left-hand one's.
        drect = (r[2] - bw - vw - bw, r[1], r[2] - bw - vw, r[3])
        # Add the control: its label, the text for its value, what each button does and the typing hooks.
        self.items.append(dict(t="step", rect=r, label=label, val=val, dec=dec, inc=inc,
                               drect=drect, irect=irect, repeat=repeat, dl=dec_label, il=inc_label,
                               raw=raw, setv=setv,
                               vrect=(drect[2], r[1], irect[0], r[3])))

    def hit(self, x, y):
        """Returns (fn, repeat, value_item) - value_item is set when the click was on a
        typeable number, so the caller can tell that apart from a button."""
        # Look through the items for the one under the click.
        for it in self.items:
            if it["t"] == "btn" and _in(it["rect"], x, y):
                return it["fn"], it["repeat"], None
            # A tick box: clicking flips it.
            if it["t"] == "chk" and _in(it["rect"], x, y):
                return (lambda it=it: it["set"](not it["get"]())), False, None
            # A - / + control: the left button, the right button or the number box.
            if it["t"] == "step":
                if _in(it["drect"], x, y):
                    return it["dec"], it["repeat"], None
                if _in(it["irect"], x, y):
                    return it["inc"], it["repeat"], None
                # The number box, when it can be typed into.
                if it["setv"] is not None and _in(it["vrect"], x, y):
                    return (lambda: None), False, it
        # Nothing was under the click.
        return None

    def draw(self, canvas, mouse):
        # The mouse position (to light up the item under it).
        mx, my = mouse
        # The font.
        f = cv2.FONT_HERSHEY_SIMPLEX

        # Draws one button: a filled rectangle with its label in the middle.
        def box(rect, label, active=False):
            x0, y0, x1, y1 = rect
            # Green when on, lighter when the mouse is over it, otherwise plain.
            col = ON if active else (BTN_HOVER if _in(rect, mx, my) else BTN)
            # Fill it, then draw a dark outline.
            cv2.rectangle(canvas, (x0, y0), (x1, y1), col, -1)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (20, 20, 20), 1)
            # The label's size, so that it can be centred.
            (tw, th), _ = cv2.getTextSize(label, f, 0.45, 1)
            # Draw the label in the middle.
            cv2.putText(canvas, label, (x0 + (x1 - x0 - tw) // 2, y0 + (y1 - y0 + th) // 2),
                        f, 0.45, TXT, 1, cv2.LINE_AA)

        # Draw each item according to its kind.
        for it in self.items:
            x0, y0, x1, y1 = it["rect"]
            # A note: small dim text.
            if it["t"] == "note":
                cv2.putText(canvas, it["text"], (x0, y1 - 6), f, 0.4, DIM, 1, cv2.LINE_AA)
            # A heading: coloured text with a line under it.
            elif it["t"] == "head":
                cv2.putText(canvas, it["text"], (x0, y1 - 4), f, 0.5, HEAD, 1, cv2.LINE_AA)
                cv2.line(canvas, (x0, y1), (x1, y1), (90, 90, 90), 1)
            # A button.
            elif it["t"] == "btn":
                box(it["rect"], it["label"])
            # A tick box: a small square (green when on, with a tick) and then its label.
            elif it["t"] == "chk":
                on = it["get"]()
                # The square's rectangle.
                cb = (x0, y0 + 2, x0 + 18, y0 + 20)
                cv2.rectangle(canvas, (cb[0], cb[1]), (cb[2], cb[3]),
                              ON if on else BTN_HOVER if _in(it["rect"], mx, my) else BTN, -1)
                cv2.rectangle(canvas, (cb[0], cb[1]), (cb[2], cb[3]), (200, 200, 200), 1)
                if on:
                    # The tick, drawn as two lines.
                    cv2.line(canvas, (cb[0] + 3, cb[1] + 9), (cb[0] + 7, cb[1] + 14), (255, 255, 255), 2)
                    cv2.line(canvas, (cb[0] + 7, cb[1] + 14), (cb[0] + 15, cb[1] + 4), (255, 255, 255), 2)
                cv2.putText(canvas, it["label"], (x0 + 26, y1 - 5), f, 0.48, TXT, 1, cv2.LINE_AA)
            # A - / + control: its label, the two buttons and the number between them.
            elif it["t"] == "step":
                cv2.putText(canvas, it["label"], (x0, y1 - 5), f, 0.48, TXT, 1, cv2.LINE_AA)
                box(it["drect"], it["dl"])
                box(it["irect"], it["il"])
                # The number box's left and right edges.
                vx0, vx1 = it["drect"][2], it["irect"][0]
                # Whether the person is typing in it.
                editing = self.edit is it
                # A number that can be typed into gets a box, lit up while it is being edited.
                if it["setv"] is not None:
                    vr = it["vrect"]
                    cv2.rectangle(canvas, (vr[0] + 2, vr[1]), (vr[2] - 2, vr[3]),
                                  (25, 25, 25) if editing else (48, 48, 48), -1)
                    cv2.rectangle(canvas, (vr[0] + 2, vr[1]), (vr[2] - 2, vr[3]),
                                  (0, 220, 255) if editing else (BTN_HOVER if _in(vr, mx, my) else (70, 70, 70)), 1)
                # While typing it shows the typed text and a bar as the cursor; otherwise the value.
                txt = (self.buf + "|") if editing else it["val"]()
                # Its width, so that it can be centred.
                (tw, _), _ = cv2.getTextSize(txt, f, 0.45, 1)
                # Draw it: highlighted while editing, dim when it cannot be typed into.
                cv2.putText(canvas, txt, (vx0 + (vx1 - vx0 - tw) // 2, y1 - 5), f, 0.45,
                            (0, 220, 255) if editing else TXT if it["setv"] is not None else DIM, 1, cv2.LINE_AA)


# The overlay window: the camera picture with the LiDAR dots drawn on it, and the controls to line them up.
class App:
    def __init__(self, args, hardware=True):
        self.args = args
        # The camera file (and the new lens, if there is one).
        self.intr = Intrinsics(args.intrinsics)
        # The camera number the file was made for.
        self.calib_idx = self.intr.camera_index
        # The camera to open.
        self.cam_idx = args.camera if args.camera is not None else self.calib_idx
        # All 24 possible axis mappings.
        self.rots = proper_rotations_24()
        # +1 when the camera is on the right of the LiDAR, -1 when it is on the left.
        sx = 1.0 if args.camera_side == "right" else -1.0
        # The camera's starting position from the options: sideways, down and forward, in metres.
        default_c = [sx * args.baseline_in * IN_TO_M, args.down_in * IN_TO_M, args.forward_in * IN_TO_M]
        # The starting alignment.
        self.ext = Extrinsics(axis_map(args.forward_axis, args.right_axis), default_c)
        # The note shown on screen about where the alignment came from.
        self.calib_note = "Alignment: defaults (no saved calibration)"
        # Load the saved alignment unless --fresh was given.
        if not args.fresh:
            self.load_calibration()
        # The camera's position before any fine shifts (the shifts are measured from it).
        self.base_c = self.ext.c.copy()
        # Which of the 24 mappings is in use.
        self.axis_idx = next((i for i, r in enumerate(self.rots) if np.allclose(r, self.ext.M)), 0)
        # view state
        # Draw the dots.
        self.show_dots = True
        # Show the status text.
        self.show_hud = True
        # Show the colour bar.
        self.show_legend = True
        # Show a crosshair at the picture's centre.
        self.show_cross = False
        # How many degrees one press of an angle button turns.
        self.step = 0.25
        # The distances that get the near and far ends of the colour scale.
        self.near, self.far = args.near, args.far
        # The dots' radius, in pixels.
        self.dot = args.dot_size
        # How many seconds of LiDAR points are shown at once.
        self.window_s = args.window
        # Set to False to end the loop.
        self.running = True
        # A request to step to another camera...
        self.pending_cam = 0
        # ...or to one whose number was typed.
        self.pending_cam_abs = None
        # The message shown on the picture, and when it goes away.
        self.msg, self.msg_until = "", 0.0
        # The video being recorded as (file, writer), or None.
        self.recording = None
        # Whether a snapshot has been asked for.
        self.snapshot_req = False
        # A button being held down, and when it repeats next.
        self.held = None
        # Where the mouse is.
        self.mouse = (0, 0)
        # The camera.
        self.cap = None
        # The LiDAR receiver.
        self.receiver = None
        # The picture size.
        self.w, self.h = self.intr.width, self.intr.height
        # The camera matrix, and the lens or distortion numbers.
        self.K, self.dist = self.intr.K, self.intr.dist
        # How many frames in a row the camera failed to give.
        self.cam_fail = 0
        # How much bigger than the camera's picture the window is.
        self.scale = args.scale
        # The button panel, to the right of the picture.
        self.ui = Ui(int(self.w * self.scale))
        # Add the controls.
        self._build_ui()
        # Open the camera and the LiDAR (not done when hardware is False).
        if hardware:
            self.cap = self._open(self.cam_idx)
            if self.cap is None:
                # Stop with a message when the camera will not open.
                sys.exit(f"Couldn't open camera index {self.cam_idx}. Use the Camera < > buttons "
                         f"or pass --camera N.")
            try:
                # The LiDAR receiver (an older file name is tried if this one is missing).
                from lidar_receiver import LidarReceiver
            except ImportError:
                from lidar_live_viewer import LidarReceiver
            # Listen for the LiDAR's packets.
            self.receiver = LidarReceiver(args.local_ip, args.local_port, self.window_s)
            self.receiver.start()
            # Start recording at once when a file was named.
            if args.record:
                self.toggle_record(args.record)

    # -- camera --
    def _open(self, idx):
        # Open the camera at the picture size from the camera file.
        cap = open_camera(idx, self.intr.width, self.intr.height)
        if cap is None:
            return None
        # Read a test frame.
        ok, fr = cap.read()
        if not ok:
            cap.release()
            return None
        # The picture size that the camera really gives.
        self.h, self.w = fr.shape[:2]
        # Scale the camera numbers to that size.
        self.K, self.dist = self.intr.scaled_to(self.w, self.h)
        self.cam_fail = 0
        return cap

    def _do_switch(self, delta):
        # Cameras 0 to 9 are tried.
        n = 10
        for k in range(1, n):
            # Step through the cameras in that direction, wrapping round.
            idx = (self.cam_idx + delta * k) % n
            # Try to open it.
            cap = self._open_probe(idx)
            if cap is not None:
                if self.cap is not None:
                    # Let go of the old camera first.
                    self.cap.release()
                # Use the new one.
                self.cap, self.cam_idx = cap, idx
                self.flash(f"Camera {idx} ({self.w}x{self.h})")
                return
        # None of the others opened.
        self.flash("No other camera found")

    def _do_switch_to(self, idx):
        # Already on that camera.
        if idx == self.cam_idx:
            self.flash(f"Already on camera {idx}")
            return
        # Try to open it.
        cap = self._open(idx)
        if cap is None:
            self.flash(f"Couldn't open camera {idx}")
            return
        if self.cap is not None:
            # Let go of the old camera.
            self.cap.release()
        # Use the new one.
        self.cap, self.cam_idx = cap, idx
        self.flash(f"Camera {idx} ({self.w}x{self.h})")

    def _open_probe(self, idx):
        # The camera already in use cannot be opened twice: skip it.
        if idx == self.cam_idx and self.cap is not None:
            return None
        return self._open(idx)

    # -- actions --
    def flash(self, text, secs=2.5):
        # Show the text on the picture until secs have passed.
        self.msg, self.msg_until = text, time.time() + secs

    def ang(self, i, s):
        # Turn angle i (0 yaw, 1 pitch, 2 roll) one step in direction s.
        self.ext.ang[i] += s * self.step

    def off(self, i, s):
        # Move the camera's position by 2 mm.
        self.ext.c[i] += s * 0.002

    def cycle_axes(self, d):
        # The next or previous of the 24 mappings, wrapping round.
        self.axis_idx = (self.axis_idx + d) % 24
        # Use it.
        self.ext.M = self.rots[self.axis_idx]

    def bump(self, name, d, lo, hi):
        # Change the setting called name by d, kept between lo and hi.
        setattr(self, name, float(np.clip(getattr(self, name) + d, lo, hi)))

    def reset(self):
        # Take the fine turns back to zero...
        self.ext.ang[:] = 0
        # ...and the camera's position back to where it started.
        self.ext.c = self.base_c.copy()
        self.flash("Fine adjustments reset")

    def load_calibration(self, announce=False):
        """Load lidar_camera_extrinsics.json (from calibrate_lidar_camera.py or a manual 'Save align')."""
        path = self.args.extrinsics
        # There is no saved file.
        if not os.path.exists(path):
            if announce:
                self.flash("No saved calibration found")
            return False
        try:
            with open(path) as f:
                d = json.load(f)
            # Read the saved alignment.
            self.ext = Extrinsics.from_json(d)
        # Unreadable: warn and keep what there was.
        except (OSError, KeyError, ValueError) as e:
            print(f"[warn] couldn't read {path}: {e}")
            if announce:
                self.flash("Couldn't read saved calibration")
            return False
        # The new starting position for the fine shifts.
        self.base_c = self.ext.c.copy()
        # Which of the 24 mappings it is.
        self.axis_idx = next((i for i, r in enumerate(self.rots) if np.allclose(r, self.ext.M)), 0)
        # The block that says how it was made, if any.
        c = d.get("calibration")
        # Made automatically: show the date, the number of views and the uncertainties.
        if c:
            # The largest uncertainty in angle and in shift.
            sr, st = max(c.get("sigma_rot_deg", [0])), max(c.get("sigma_t_mm", [0]))
            self.calib_note = (f"Calibrated {c.get('saved', '')[:10]}: {c.get('views', '?')} views, "
                               f"+/-{sr:.1f} deg, +/-{st:.0f} mm")
        else:
            self.calib_note = "Alignment: saved by hand (no auto-calibration)"
        print(f"Loaded extrinsics from {path}  [{self.calib_note}]")
        if announce:
            self.flash("Reloaded saved calibration")
        return True

    def save(self):
        # A manual save replaces the note.
        self.calib_note = "Alignment: saved by hand (no auto-calibration)"
        with open(self.args.extrinsics, "w") as f:
            # Write the alignment.
            json.dump(self.ext.to_json(), f, indent=2)
        self.flash(f"Saved {os.path.basename(self.args.extrinsics)}")
        print(f"Saved extrinsics to {self.args.extrinsics}")

    def toggle_record(self, path=None):
        # Recording: stop it...
        if self.recording is not None:
            # Stop the recording.
            self.recording.release()
            self.recording = None
            self.flash("Recording stopped")
        # ...otherwise start recording.
        else:
            # To the named file, or to a new time-stamped one in the captures folder.
            path = path if isinstance(path, str) else os.path.join(
                _captures_dir(), time.strftime("overlay_%Y%m%d_%H%M%S.mp4"))
            # The video writer is made later, when the first frame arrives.
            self.recording = (path, None)
            self.flash(f"Recording to {os.path.basename(path)}")

    # typed-value setters
    def set_ang(self, i, v):
        # Set the angle to the typed value, between -180 and 180 degrees.
        self.ext.ang[i] = float(np.clip(v, -180.0, 180.0))

    def set_shift_mm(self, i, mm):
        self.ext.c[i] = self.base_c[i] - mm / 1000.0     # positive = dots move right / up

    def set_depth_mm(self, mm):
        # The depth shift, in mm from the starting position.
        self.ext.c[2] = self.base_c[2] + mm / 1000.0

    def set_axis(self, v):
        # A typed mapping number (1 to 24) becomes the index 0 to 23.
        self.axis_idx = int(np.clip(round(v), 1, 24)) - 1
        self.ext.M = self.rots[self.axis_idx]

    def set_clamped(self, name, lo, hi):
        # Makes a setter that keeps a typed value between lo and hi (each can be a function).
        return lambda v: setattr(self, name, float(np.clip(v, lo() if callable(lo) else lo,
                                                            hi() if callable(hi) else hi)))

    # -- typing into number fields --
    def start_edit(self, it):
        # Already editing this one.
        if self.ui.edit is it:
            return
        # Finish the other edit first.
        if self.ui.edit is not None:
            self.commit_edit()
        # The current value.
        v = it["raw"]()
        self.ui.edit = it
        # The text to edit: the value without trailing zeros.
        self.ui.buf = (f"{v:.3f}".rstrip("0").rstrip(".") or "0")
        # The first key typed replaces it.
        self.ui.fresh = True

    def commit_edit(self):
        it, buf = self.ui.edit, self.ui.buf
        self.ui.edit = None
        if it is None:
            return False
        try:
            # Read the typed text as a number.
            v = float(buf)
        except ValueError:
            self.flash(f"Not a number: '{buf}'")
            return False
        # Apply it.
        it["setv"](v)
        return True

    def edit_key(self, k):
        ui = self.ui
        if k == 27:                                   # Esc
            ui.edit = None
        elif k in (13, 10):                           # Enter
            self.commit_edit()
        elif k == 9:                                  # Tab -> apply, jump to next field
            # The number being edited.
            cur = ui.edit
            # Apply it.
            self.commit_edit()
            # All the numbers that can be typed into.
            fields = [i for i in ui.items if i["t"] == "step" and i["setv"] is not None]
            # Start editing the next one, wrapping round to the first.
            if cur in fields:
                self.start_edit(fields[(fields.index(cur) + 1) % len(fields)])
        elif k == 8:                                  # Backspace
            ui.buf = "" if ui.fresh else ui.buf[:-1]
            ui.fresh = False
        # A digit, point or sign: add it.
        elif 0 < k < 128 and chr(k) in "0123456789.-+":
            # The first key replaces the old value.
            if ui.fresh:
                ui.buf, ui.fresh = "", False
            ui.buf += chr(k)

    def set_attr(self, name):
        # Makes a setter for the setting called name.
        return lambda v: setattr(self, name, v)

    # -- panel --
    def _build_ui(self):
        u = self.ui
        # The panel, top to bottom: the camera...
        u.header("Camera")
        u.note("Click a number to type it (Enter / Tab / Esc)")
        u.stepper("Camera", lambda: f"#{self.cam_idx}",
                  lambda: setattr(self, "pending_cam", -1), lambda: setattr(self, "pending_cam", 1),
                  dec_label="<", inc_label=">", raw=lambda: self.cam_idx,
                  setv=lambda v: setattr(self, "pending_cam_abs", max(0, int(round(v)))))
        # ...the display switches...
        u.header("Display")
        u.check("LiDAR dots", lambda: self.show_dots, self.set_attr("show_dots"))
        u.check("Status text", lambda: self.show_hud, self.set_attr("show_hud"))
        u.check("Color legend", lambda: self.show_legend, self.set_attr("show_legend"))
        u.check("Center crosshair", lambda: self.show_cross, self.set_attr("show_cross"))
        u.check("Record video", lambda: self.recording is not None, lambda v: self.toggle_record())
        # ...Snapshot, Save align and Reset buttons...
        u.buttons([("Snapshot", lambda: setattr(self, "snapshot_req", True), False),
                   ("Save align", self.save, False),
                   ("Reset", self.reset, False)])
        # ...and one to reload the saved alignment.
        u.buttons([("Reload calibration", lambda: self.load_calibration(True), False)])
        # The alignment controls: the axis mapping, yaw, pitch and roll, the step size and the shifts.
        u.header("Alignment (buttons move the dots)")
        # Which of the 24 axis mappings is used.
        u.stepper("Axes", lambda: f"{self.axis_idx + 1}/24",
                  lambda: self.cycle_axes(-1), lambda: self.cycle_axes(1), dec_label="<", inc_label=">",
                  raw=lambda: self.axis_idx + 1, setv=self.set_axis)
        # Turn the dots left or right (yaw).
        u.stepper("Yaw", lambda: f"{self.ext.ang[0]:+.2f}", lambda: self.ang(0, -1),
                  lambda: self.ang(0, 1), True, "<", ">",
                  raw=lambda: self.ext.ang[0], setv=lambda v: self.set_ang(0, v))
        # Turn them down or up (pitch).
        u.stepper("Pitch", lambda: f"{self.ext.ang[1]:+.2f}", lambda: self.ang(1, -1),
                  lambda: self.ang(1, 1), True, "v", "^",
                  raw=lambda: self.ext.ang[1], setv=lambda v: self.set_ang(1, v))
        # Roll them anticlockwise or clockwise.
        u.stepper("Roll", lambda: f"{self.ext.ang[2]:+.2f}", lambda: self.ang(2, -1),
                  lambda: self.ang(2, 1), True, "cc", "cw",
                  raw=lambda: self.ext.ang[2], setv=lambda v: self.set_ang(2, v))
        # How many degrees each press turns (halved or doubled, between 0.05 and 2).
        u.stepper("Step", lambda: f"{self.step:.2f} deg",
                  lambda: setattr(self, "step", max(0.05, self.step / 2)),
                  lambda: setattr(self, "step", min(2.0, self.step * 2)),
                  raw=lambda: self.step, setv=self.set_clamped("step", 0.01, 10.0))
        # Shift the dots sideways, in mm.
        u.stepper("Shift L/R", lambda: f"{-self.ext.c[0]*1000 + self.base_c[0]*1000:+.0f} mm",
                  lambda: self.off(0, 1), lambda: self.off(0, -1), True, "<", ">",
                  raw=lambda: (self.base_c[0] - self.ext.c[0]) * 1000, setv=lambda v: self.set_shift_mm(0, v))
        # Shift them up or down, in mm.
        u.stepper("Shift U/D", lambda: f"{-self.ext.c[1]*1000 + self.base_c[1]*1000:+.0f} mm",
                  lambda: self.off(1, -1), lambda: self.off(1, 1), True, "v", "^",
                  raw=lambda: (self.base_c[1] - self.ext.c[1]) * 1000, setv=lambda v: self.set_shift_mm(1, v))
        # Move the camera's forward position, in mm.
        u.stepper("Depth", lambda: f"{self.ext.c[2]*1000 - self.base_c[2]*1000:+.0f} mm",
                  lambda: self.off(2, -1), lambda: self.off(2, 1), True,
                  raw=lambda: (self.ext.c[2] - self.base_c[2]) * 1000, setv=self.set_depth_mm)
        # How the LiDAR points are shown: how many seconds of points, the colour scale and the dot size.
        u.header("LiDAR display")
        # Seconds of LiDAR points shown at once (0.05 to 3).
        u.stepper("Window", lambda: f"{self.window_s:.2f} s",
                  lambda: self.bump("window_s", -0.05, 0.05, 3.0), lambda: self.bump("window_s", 0.05, 0.05, 3.0),
                  True, raw=lambda: self.window_s, setv=self.set_clamped("window_s", 0.05, 3.0))
        # The near and far ends of the colour scale, in metres.
        u.stepper("Near", lambda: f"{self.near:.1f} m",
                  lambda: self.bump("near", -0.5, 0.0, self.far - 0.5),
                  lambda: self.bump("near", 0.5, 0.0, self.far - 0.5), True,
                  raw=lambda: self.near, setv=self.set_clamped("near", 0.0, lambda: self.far - 0.1))
        u.stepper("Far", lambda: f"{self.far:.1f} m",
                  lambda: self.bump("far", -0.5, self.near + 0.5, 60.0),
                  lambda: self.bump("far", 0.5, self.near + 0.5, 60.0), True,
                  raw=lambda: self.far, setv=self.set_clamped("far", lambda: self.near + 0.1, 200.0))
        # The dots' radius in pixels (1 to 6).
        u.stepper("Dot size", lambda: f"{self.dot}px",
                  lambda: setattr(self, "dot", max(1, self.dot - 1)),
                  lambda: setattr(self, "dot", min(6, self.dot + 1)),
                  raw=lambda: self.dot, setv=lambda v: setattr(self, "dot", int(np.clip(round(v), 1, 6))))
        # Quit.
        u.buttons([("Quit", lambda: setattr(self, "running", False), False)])
        # The panel's height.
        self.panel_h = u.y + PAD

    def on_mouse(self, event, x, y, flags, _):
        # Remember where the mouse is.
        self.mouse = (x, y)
        # A left click.
        if event == cv2.EVENT_LBUTTONDOWN:
            # Which button or number it landed on.
            hit = self.ui.hit(x, y)
            # A typeable number, if that is what was clicked.
            item = hit[2] if hit else None
            if self.ui.edit is not None and item is not self.ui.edit:
                self.commit_edit()            # clicking elsewhere applies what was typed
            # A number: start typing in it.
            if item is not None:
                self.start_edit(item)
            # A button: run it...
            elif hit:
                fn, rep, _ = hit
                fn()
                # ...and keep running it while it is held (after 0.4 s).
                if rep:
                    self.held = (fn, time.time() + 0.4)
        # The button was released: stop repeating.
        elif event == cv2.EVENT_LBUTTONUP:
            self.held = None

    def compose(self, img):
        """Video image (already scaled) + panel -> full canvas."""
        # Tall enough for the picture and the panel.
        H = max(img.shape[0], self.panel_h)
        # A blank canvas: the picture plus the panel.
        canvas = np.full((H, img.shape[1] + PANEL_W, 3), BG, np.uint8)
        # The picture goes on the left.
        canvas[:img.shape[0], :img.shape[1]] = img
        # The panel starts where the picture ends.
        self.ui.x0 = img.shape[1]
        # Draw the panel.
        self.ui.draw(canvas, self.mouse)
        return canvas

    # -- frame --
    def render_video(self, frame, pts):
        sc = self.scale
        # Enlarge the frame to the window's size (or copy it).
        img = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR) if sc != 1.0 \
            else frame.copy()
        # The number of dots drawn.
        n = 0
        # Draw the LiDAR dots.
        if self.show_dots and pts is not None and len(pts):
            # Move the points into the camera's frame and project them into the picture.
            u, v, d = project(self.ext.to_camera(pts[:, :3]), self.K, self.dist, self.w, self.h)
            # Draw them at the window's scale, coloured by depth.
            n = draw_dots(img, u * sc, v * sc, d, self.near, self.far, self.dot)
        # A crosshair at the picture's centre point.
        if self.show_cross:
            # The principal point (the lens's centre) at the window's scale.
            cx, cy = int(self.K[0, 2] * sc), int(self.K[1, 2] * sc)
            cv2.line(img, (cx - 14, cy), (cx + 14, cy), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(img, (cx, cy - 14), (cx, cy + 14), (255, 255, 255), 1, cv2.LINE_AA)
        # The colour bar.
        if self.show_legend:
            self._legend(img)
        # The picture, and how many dots were drawn.
        return img, n

    def _legend(self, img):
        h, w = img.shape[:2]
        # The colour bar's position and size, near the right edge.
        bx, by, bw, bh = w - 30, 60, 14, min(220, h - 120)
        # The colour scale, as a strip.
        ramp = cv2.applyColorMap(np.linspace(255, 0, bh).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)
        # Paste it onto the picture.
        img[by:by + bh, bx:bx + bw] = ramp.reshape(bh, 1, 3)
        # An outline round it.
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (255, 255, 255), 1)
        # The near and far distances, written beside the strip.
        for txt, yy in ((f"{self.near:.1f}m", by + 10), (f"{self.far:.0f}m", by + bh)):
            # Black thick text first, then white on top, so that it reads on any background.
            cv2.putText(img, txt, (bx - 44, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (bx - 44, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    def hud_lines(self, fps, n, pkt_rate):
        # The status text: the camera, the picture rate, the number of dots and the LiDAR packet rate; then the angles; then the note about the alignment.
        lines = [f"cam #{self.cam_idx} {self.w}x{self.h} | {fps:4.1f} fps | {n} dots | LiDAR {pkt_rate:.0f} pkt/s",
                 f"yaw {self.ext.ang[0]:+.2f} pitch {self.ext.ang[1]:+.2f} roll {self.ext.ang[2]:+.2f} deg",
                 self.calib_note]
        # Warn when this is not the camera the camera file is for.
        if self.cam_idx != self.calib_idx:
            lines.append(f"! intrinsics were calibrated for camera #{self.calib_idx}")
        # No LiDAR packets are arriving.
        if pkt_rate < 1:
            lines.append("NO LIDAR DATA - powered / streaming to this PC?")
        # Add the message while it lasts.
        if time.time() < self.msg_until:
            lines.append(self.msg)
        return lines

    def run(self):
        win = "LiDAR on camera"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        # Send clicks to on_mouse.
        cv2.setMouseCallback(win, self.on_mouse)
        # For the picture rate: when this second began, the frames in it, and the last rate.
        t_fps, n_fps, fps = time.time(), 0, 0.0
        # The same for the LiDAR packet rate.
        last_pkts, last_t, pkt_rate = 0, time.time(), 0.0
        # A black frame until the camera gives one.
        frame = np.zeros((self.h, self.w, 3), np.uint8)
        print("Running. Use the panel on the right of the window (keyboard shortcuts in the file header).")
        try:
            # The main loop.
            while self.running:
                # The next camera frame.
                ok, fr = self.cap.read()
                if ok:
                    frame, self.cam_fail = fr, 0
                else:
                    # Count the failure, and show a black frame.
                    self.cam_fail += 1
                    frame = np.zeros((self.h, self.w, 3), np.uint8)
                # Tell the LiDAR how many seconds of points to keep.
                self.receiver.window_seconds = self.window_s
                # The latest points.
                pts = self.receiver.snapshot()
                # Draw the frame with the dots on it.
                img, n = self.render_video(frame, pts)
                # The camera has stopped giving frames: say so.
                if self.cam_fail > 5:
                    cv2.putText(img, "Camera not delivering frames - try Camera < >", (10, img.shape[0] // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                # Say that a camera switch is waiting.
                if self.pending_cam or self.pending_cam_abs is not None:
                    cv2.putText(img, "Switching camera...", (10, img.shape[0] // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

                now = time.time()
                n_fps += 1
                # Once a second, work out the picture rate...
                if now - t_fps >= 1.0:
                    fps, n_fps, t_fps = n_fps / (now - t_fps), 0, now
                # ...and the LiDAR packet rate.
                if now - last_t >= 1.0:
                    pkt_rate = (self.receiver.packets_received - last_pkts) / (now - last_t)
                    last_pkts, last_t = self.receiver.packets_received, now

                clean = img.copy()   # what gets recorded / snapshotted: video + dots, no text
                # Draw the status text, black first and then white.
                if self.show_hud:
                    for i, line in enumerate(self.hud_lines(fps, n, pkt_rate)):
                        cv2.putText(img, line, (8, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (0, 0, 0), 3, cv2.LINE_AA)
                        cv2.putText(img, line, (8, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (255, 255, 255), 1, cv2.LINE_AA)
                # With the text off, a message is still shown.
                elif now < self.msg_until:
                    cv2.putText(img, self.msg, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (255, 255, 255), 1, cv2.LINE_AA)
                # Recording: add this frame to the video.
                if self.recording is not None:
                    path, wr = self.recording
                    # Make the video writer on the first frame (mp4 at 20 frames a second).
                    if wr is None:
                        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                             (clean.shape[1], clean.shape[0]))
                        self.recording = (path, wr)
                    # Write the clean frame.
                    wr.write(clean)
                    # A red dot shows that recording is on.
                    cv2.circle(img, (img.shape[1] - 20, 20), 7, (0, 0, 255), -1)
                # A snapshot was asked for: save the clean picture as a PNG.
                if self.snapshot_req:
                    self.snapshot_req = False
                    p = os.path.join(_captures_dir(), time.strftime("overlay_%Y%m%d_%H%M%S.png"))
                    cv2.imwrite(p, clean)
                    self.flash(f"Saved {os.path.basename(p)}")

                # Draw the picture and the panel.
                cv2.imshow(win, self.compose(img))
                # Check for a key (waits 1 ms).
                k = cv2.waitKey(1) & 0xFF
                # A held button repeats every 0.07 s.
                if self.held and time.time() >= self.held[1]:
                    self.held[0]()
                    self.held = (self.held[0], time.time() + 0.07)
                # Handle the key.
                self.key(k)
                # The window was closed: stop.
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                # Switch camera when asked...
                if self.pending_cam:
                    d, self.pending_cam = self.pending_cam, 0
                    self._do_switch(d)
                # ...or to a camera number that was typed.
                if self.pending_cam_abs is not None:
                    i, self.pending_cam_abs = self.pending_cam_abs, None
                    self._do_switch_to(i)
        finally:
            # Stop the LiDAR receiver...
            self.receiver.stop()
            # ...let go of the camera...
            self.cap.release()
            # ...finish the video file...
            if self.recording is not None and self.recording[1] is not None:
                self.recording[1].release()
            # ...and close the window.
            cv2.destroyAllWindows()

    def key(self, k):
        # No key was pressed.
        if k in (255, 0):
            return
        # Typing in a number: send the key there.
        if self.ui.edit is not None:
            self.edit_key(k)
            return
        # The key as a letter.
        c = chr(k) if 0 < k < 128 else ""
        # Esc or Q: quit.
        if k == 27 or c == "q":
            self.running = False
        elif c == "j": self.ang(0, -1)  # dots left (yaw)
        elif c == "l": self.ang(0, 1)  # dots right (yaw)
        elif c == "i": self.ang(1, 1)  # dots up (pitch)
        elif c == "k": self.ang(1, -1)  # dots down (pitch)
        elif c == "u": self.ang(2, -1)  # roll anticlockwise
        elif c == "o": self.ang(2, 1)  # roll clockwise
        elif c == "a": self.off(0, 1)  # dots left (shift)
        elif c == "d": self.off(0, -1)  # dots right (shift)
        elif c == "w": self.off(1, 1)  # dots up (shift)
        elif c == "s": self.off(1, -1)  # dots down (shift)
        elif c == "r": self.off(2, 1)  # depth shift +
        elif c == "f": self.off(2, -1)  # depth shift -
        elif c == "n": self.cycle_axes(1)  # next axis mounting
        elif c == "N": self.cycle_axes(-1)  # previous axis mounting
        elif c == "c": self.pending_cam = 1  # next camera
        elif c == "C": self.pending_cam = -1  # previous camera
        elif c == ",": self.step = max(0.05, self.step / 2)  # smaller turn step
        elif c == ".": self.step = min(2.0, self.step * 2)  # larger turn step
        elif c == "[": self.bump("window_s", -0.05, 0.05, 3.0)  # LiDAR window shorter
        elif c == "]": self.bump("window_s", 0.05, 0.05, 3.0)  # LiDAR window longer
        elif c == "-": self.bump("far", -0.5, self.near + 0.5, 60.0)  # colour scale's far end nearer
        elif c == "=": self.bump("far", 0.5, self.near + 0.5, 60.0)  # colour scale's far end further
        elif c == "g": self.show_dots = not self.show_dots  # dots on or off
        elif c == "v": self.toggle_record()  # start or stop recording
        elif c == "0": self.reset()  # reset the fine adjustments
        elif c == "p": self.save()  # save the alignment
        elif c == "b": self.load_calibration(True)  # reload the saved alignment
        elif k == 32: self.snapshot_req = True  # take a snapshot


def build_parser():
    # The command-line options; the help text is the description at the top of this file.
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    import gimble_paths as gpaths
    # Files: the camera file and the saved alignment.
    ap.add_argument("--intrinsics", default=gpaths.setting("camera_intrinsics.json"))
    ap.add_argument("--extrinsics", default=gpaths.setting("lidar_camera_extrinsics.json"))
    # Start without the saved alignment.
    ap.add_argument("--fresh", action="store_true", help="Ignore any saved extrinsics file")
    # The camera to start on.
    ap.add_argument("--camera", type=int, default=None,
                    help="Camera index to start on (default: the one used in camera_intrinsics.json)")
    # Where the camera sits relative to the LiDAR to start with: sideways, which side, down and forward.
    ap.add_argument("--baseline-in", type=float, default=3.76,
                    help="Horizontal LiDAR-to-camera separation in inches")
    ap.add_argument("--camera-side", choices=["right", "left"], default="right",
                    help="Which side of the LiDAR the camera is on, looking from behind the rig")
    ap.add_argument("--down-in", type=float, default=0.0,
                    help="Camera height BELOW the LiDAR's center, inches (negative = above)")
    ap.add_argument("--forward-in", type=float, default=0.0,
                    help="Camera distance IN FRONT of the LiDAR's center, inches (negative = behind)")
    # Which LiDAR axes point forward and to the right.
    ap.add_argument("--forward-axis", choices=list(AXIS_VECS), default="+z")
    ap.add_argument("--right-axis", choices=list(AXIS_VECS), default="-x")
    # Where the LiDAR sends its packets.
    ap.add_argument("--local-ip", default="0.0.0.0")
    ap.add_argument("--local-port", type=int, default=6201)
    # How the dots look: seconds of points, the colour scale, the dot size and the window's scale.
    ap.add_argument("--window", type=float, default=0.5, help="Seconds of LiDAR scan to accumulate")
    ap.add_argument("--near", type=float, default=0.5)
    ap.add_argument("--far", type=float, default=8.0)
    ap.add_argument("--dot-size", type=int, default=2, help="Dot radius in pixels")
    ap.add_argument("--scale", type=float, default=1.5, help="Video upscale factor")
    # Record a video from the start.
    ap.add_argument("--record", default=None, help="Start recording to this file immediately")
    # Run the built-in check.
    ap.add_argument("--selftest", action="store_true")
    return ap


def main():
    args = build_parser().parse_args()
    # Run the built-in check and stop.
    if args.selftest:
        selftest()
        return
    # Open the live window.
    App(args).run()


if __name__ == "__main__":
    import gimble_paths
    # Refuse to start unless Calibrate Camera launched it.
    gimble_paths.require_calibration_launcher("lidar_camera_overlay.py")
    # Run it.
    main()
