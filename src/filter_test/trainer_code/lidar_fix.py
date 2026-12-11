"""lidar_fix.py - hand corrections of the LiDAR dots of a picture, kept apart from the project's own files, and the corrected data as a dataset (no Qt here, numpy and Pillow only).

Why: a LiDAR dot can land on the wrong thing (a dot meant for the tree falls on the sky behind its edge).  The network learns from those dots and is scored at them, so a wrong dot teaches
it, and punishes it, for something the picture does not show.  A person looking at the picture can see which thing a dot belongs to.

What is corrected: WHERE a dot is in the picture (it is moved, stretched or bent with its group) and WHETHER it is there (it is deleted).  The distance a dot carries is never changed: it is what
the LiDAR measured, and by eye a position is far easier to judge than a distance.

Where it is kept: `<project>/lidar_fixes/` (FixStore): one small file per picture with the dots that moved (their old and new pixel) and the dots that were deleted, and index.json.  The
project's own depth images and the Annotator's folder are never written to.  A run applies them to ITS OWN COPY of the frames, training and held-out alike (RunFixes, called from
TrainingProject.freeze_lidar after the calibration and before the SLAM dots).  They are made on the dots as the run sees them, so a record says which lens the dots were drawn with
(`calibration`) and is used only with the same one.

The corrected data as a dataset (export_dataset / import_dataset): whole recordings, the depth images with the corrections in them, written the way a Gimble recording is (index.csv, images/,
depth/, meta.json) so the Annotator's own import takes them.  Each recording is wholly training or wholly held out, said in its meta.json (DATASET_KEY), and the Trainer takes that side as
the recording's side (TrainingProject.lidar_pins), so what was held out stays held out in every later run, whatever the share.
"""
import csv  # writes index.csv
import hashlib  # a short digest for odd picture ids
import json  # reads and writes the fix files
import math  # cos, sin and pi for the drag maths
import os  # file paths
import re  # checks names against patterns
import shutil  # copies pictures, removes a half-made folder
import threading  # locks, because many threads use the store
import time  # time stamps

import numpy as np  # numpy: arrays

FORMAT = "openpara-lidar-fixes"  # name written in the index so the file can be recognised
DATASET_FORMAT = "openpara-lidar-dataset"  # name written in a dataset's files so they can be recognised
DATASET_KEY = "openpara_lidar_dataset"            # in a recording's meta.json: {"format", "side", "version", "source", "edited": [sample numbers], "calibration": id the dots are drawn with}
ERRORS_FILE = "frame_errors.json"                  # in a run's folder: how far off the network was, picture by picture
ERRORS_FORMAT = "openpara-lidar-frame-errors"  # name written in frame_errors.json so the file can be recognised
MAX_UNDO = 200  # the most undo steps kept
MIN_DOTS = 20                                      # a picture with fewer dots is not ranked (its median would say nothing)
STATES = ("fixed", "fine")                         # fixed = dots were changed; fine = looked at and left as it is
_NAME_SUFFIX = re.compile(r"^(?P<base>.*?)(?:_fix(?P<n>\d+)(?:_(?P<side>train|val))?)?$")  # splits a name into base, optional _fix<N> and optional _train or _val


# ---------------------------------------------------------------- dots of one picture, while they are corrected
def points_in_polygon(x, y, poly):
    """Which of the points (x, y arrays) lie inside the polygon `poly` (list of (x, y), at least 3): the even-odd rule, all at once."""
    # The points as arrays of decimals.
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    # Nothing is inside to start with.
    inside = np.zeros(len(x), bool)
    # The corners as pairs of decimals.
    p = [(float(a), float(b)) for a, b in poly]
    # Fewer than 3 corners, or no points: nothing is inside.
    if len(p) < 3 or not len(x):
        return inside
    # j is the corner before i, so the first edge runs from the last corner to the first.
    j = len(p) - 1
    # Each edge of the polygon, from corner j to corner i.
    for i in range(len(p)):
        xi, yi = p[i]
        xj, yj = p[j]
        # A horizontal edge cannot be crossed by a ray going sideways.
        if yi != yj:
            # True for the points where a ray going right from the point crosses this edge.
            cross = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
            # Each crossing flips inside and outside (the even-odd rule).
            inside ^= cross
        # On to the next edge.
        j = i
    return inside


class EditState:
    """The dots of one picture while a person corrects them.  `depth_mm` = the picture's depth image as the run sees it ((H, W) uint16 millimetres, 0 = no dot).
    Dots are kept at float positions while they are dragged and are put on whole pixels (edits()) when the picture is confirmed.  Every change is one step of the history (undo / redo).
    A drag is begin() ... preview_*() any number of times ... commit() (or cancel()): the preview is always worked out from where the dots were at begin(), so it does not drift."""

    def __init__(self, depth_mm):
        d = np.asarray(depth_mm)
        # The picture's height and width.
        self.H, self.W = int(d.shape[0]), int(d.shape[1])
        # The row and column of every dot.
        v, u = np.nonzero(d)
        # Each dot's original column...
        self.u0 = u.astype(np.int32)
        # ...and row, kept as they were.
        self.v0 = v.astype(np.int32)
        # Each dot's distance in millimetres (it is never changed).
        self.z = d[v, u].astype(np.uint16)
        # The dots' current column and row as decimals, so a drag can put them between pixels.
        self.x = self.u0.astype(np.float64)
        self.y = self.v0.astype(np.float64)
        # Which dots still exist (a deleted dot is False).
        self.alive = np.ones(len(u), bool)
        # Which dots are selected.
        self.sel = np.zeros(len(u), bool)
        # The history, for undo and redo.
        self.undo_stack, self.redo_stack = [], []
        # The state when the current drag began (None when there is no drag).
        self._base = None
        self.stale = 0                                   # corrections that named a dot this picture no longer has (load_edits)

    # ---- what there is
    @property
    def n(self):
        # How many dots the picture started with.
        return int(len(self.z))

    def n_alive(self):
        # How many dots are left.
        return int(self.alive.sum())

    def n_selected(self):
        # How many live dots are selected.
        return int((self.sel & self.alive).sum())

    def _snap(self):
        # A copy of the positions and of which dots are alive, for the history.
        return (self.x.copy(), self.y.copy(), self.alive.copy())

    def _restore(self, snap):
        # Put copies of the saved positions back.
        self.x, self.y, self.alive = snap[0].copy(), snap[1].copy(), snap[2].copy()
        # A deleted dot cannot stay selected.
        self.sel &= self.alive

    def _same_as(self, snap):
        # True when the dots are where the snapshot has them.
        return bool(np.array_equal(snap[2], self.alive) and np.allclose(snap[0], self.x) and np.allclose(snap[1], self.y))

    def changed(self):
        """True when any dot has been moved (to another pixel) or deleted."""
        # What would be saved.
        e = self.edits()
        # True when any dot moved or was deleted.
        return bool(e["moves"] or e["dels"])

    # ---- selection (it is not part of the history)
    def select_none(self):
        # Deselect every dot.
        self.sel[:] = False

    def select_all(self):
        # Select every live dot.
        self.sel[:] = self.alive

    def _select(self, hit, mode):
        # Only live dots can be selected.
        hit = hit & self.alive
        if mode == "add":
            # = hit|Add them to the selection.
            self.sel |= hit
        elif mode == "remove":
            # Take them out of the selection.
            self.sel &= ~hit
        else:
            # Replace the selection with them.
            self.sel = hit.copy()
        # How many are selected now.
        return self.n_selected()

    def select_rect(self, x0, y0, x1, y1, mode="replace"):
        """Selects the dots in the rectangle (picture pixels, any two opposite corners).  mode: "replace", "add" or "remove"."""
        # The rectangle's left and right sides, whichever corner came first...
        xa, xb = sorted((float(x0), float(x1)))
        # ...and its top and bottom.
        ya, yb = sorted((float(y0), float(y1)))
        # The dots inside the rectangle.
        return self._select((self.x >= xa) & (self.x <= xb) & (self.y >= ya) & (self.y <= yb), mode)

    def select_polygon(self, poly, mode="replace"):
        # Select the dots inside the polygon.
        return self._select(points_in_polygon(self.x, self.y, poly), mode)

    def nearest(self, x, y, max_px=6.0):
        """The index of the live dot nearest to (x, y) within max_px, or -1."""
        # No dots are left.
        if not self.alive.any():
            return -1
        # The squared pixel distance to each live dot (a deleted dot is infinitely far).
        d = np.where(self.alive, (self.x - x) ** 2 + (self.y - y) ** 2, np.inf)
        # The nearest one.
        k = int(np.argmin(d))
        # Only when it is within max_px.
        return k if d[k] <= max_px * max_px else -1

    def select_dot(self, x, y, mode="replace", max_px=6.0):
        # The nearest live dot to the click.
        k = self.nearest(x, y, max_px)
        # Nothing hit yet.
        hit = np.zeros(self.n, bool)
        # A dot was close enough.
        if k >= 0:
            hit[k] = True
        return self._select(hit, mode)

    def bounds(self):
        """(x0, y0, x1, y1) of the selected dots, or None."""
        # The selected live dots.
        m = self.sel & self.alive
        # Nothing is selected.
        if not m.any():
            return None
        # The left, top, right and bottom of those dots.
        return float(self.x[m].min()), float(self.y[m].min()), float(self.x[m].max()), float(self.y[m].max())

    # ---- a drag
    def begin(self):
        # Remember where the dots are now; the drag is always worked out from this.
        self._base = self._snap()

    def cancel(self):
        # A drag was begun.
        if self._base is not None:
            # Put the dots back where they were.
            self._restore(self._base)
        # The drag is over.
        self._base = None

    def commit(self):
        """Ends the drag.  -> True when something changed (and is now one step of the history)."""
        # Take the starting state and end the drag.
        base, self._base = self._base, None
        # No drag, or nothing moved: it is not a step of the history.
        if base is None or self._same_as(base):
            return False
        # Keep the starting state so the drag can be undone.
        self.undo_stack.append(base)
        # Forget the oldest steps beyond MAX_UNDO.
        del self.undo_stack[:-MAX_UNDO]
        # A new change ends any redo.
        self.redo_stack.clear()
        return True

    def _need_base(self):
        # No drag has begun.
        if self._base is None:
            raise RuntimeError("begin() the drag first")
        # The state the drag began from.
        return self._base

    def preview_move(self, dx, dy):
        # The positions when the drag began.
        bx, by, _ = self._need_base()
        # The selected live dots.
        m = self.sel & self.alive
        # Start again from the drag's start, so the preview does not drift.
        self.x, self.y = bx.copy(), by.copy()
        # Shift the selected dots across...
        self.x[m] += float(dx)
        # ...and down.
        self.y[m] += float(dy)

    def preview_scale(self, sx, sy, cx, cy):
        """The selected dots stretched by sx across and sy down about the point (cx, cy)."""
        # The positions when the drag began.
        bx, by, _ = self._need_base()
        # The selected live dots.
        m = self.sel & self.alive
        # Start again from the drag's start.
        self.x, self.y = bx.copy(), by.copy()
        # Stretch across, about the centre point.
        self.x[m] = cx + (bx[m] - cx) * float(sx)
        # Stretch down the same way.
        self.y[m] = cy + (by[m] - cy) * float(sy)

    def preview_rotate(self, angle, cx, cy):
        """The selected dots turned by `angle` (radians, clockwise on the screen: y points down) about (cx, cy)."""
        # The positions when the drag began.
        bx, by, _ = self._need_base()
        # The selected live dots.
        m = self.sel & self.alive
        # The cosine and sine of the turn.
        c, s = math.cos(angle), math.sin(angle)
        # Start again from the drag's start.
        self.x, self.y = bx.copy(), by.copy()
        # The turned column...
        self.x[m] = cx + (bx[m] - cx) * c - (by[m] - cy) * s
        # ...and the turned row, about the point (cx, cy).
        self.y[m] = cy + (bx[m] - cx) * s + (by[m] - cy) * c

    def bend_weights(self, cx, cy, radius, base=None):
        """How much of a drag each dot follows: 1 under the pointer, 0 at `radius` and beyond, a smooth cosine between (only the selected dots when some are selected, else every live dot)."""
        # The positions the drag began with (or the ones given).
        bx, by, _ = base or self._need_base()
        # Each dot's distance from the pointer.
        d = np.hypot(bx - cx, by - cy)
        # A smooth fall from 1 at the pointer to 0 at the radius (half a cosine wave).
        w = 0.5 * (1.0 + np.cos(np.pi * np.minimum(d / max(1e-6, float(radius)), 1.0)))
        # Nothing at or beyond the radius.
        w[d >= radius] = 0.0
        # Only the selected dots when some are selected, else every live dot.
        m = (self.sel & self.alive) if (self.sel & self.alive).any() else self.alive
        # Dots that do not take part get 0.
        return np.where(m, w, 0.0)

    def preview_bend(self, cx, cy, dx, dy, radius):
        """Pulls the dots around (cx, cy), where the drag began, by (dx, dy): the nearer a dot is to that point the more of the pull it follows."""
        # The positions when the drag began.
        bx, by, _ = self._need_base()
        # How much of the pull each dot follows.
        w = self.bend_weights(cx, cy, radius)
        # Move each dot by its share of the pull across...
        self.x = bx + w * float(dx)
        # ...and down.
        self.y = by + w * float(dy)

    # ---- whole steps
    def move(self, dx, dy):
        # A whole step is a drag done in one go: begin, preview, commit.
        self.begin()
        # Make the move.
        self.preview_move(dx, dy)
        # Close it as one step of the history (True if something changed).
        return self.commit()

    def scale(self, sx, sy, cx, cy):
        self.begin()
        # Make the stretch.
        self.preview_scale(sx, sy, cx, cy)
        return self.commit()

    def rotate(self, angle, cx, cy):
        self.begin()
        # Make the turn.
        self.preview_rotate(angle, cx, cy)
        return self.commit()

    def bend(self, cx, cy, dx, dy, radius):
        self.begin()
        # Make the bend.
        self.preview_bend(cx, cy, dx, dy, radius)
        return self.commit()

    def delete(self):
        """Deletes the selected dots.  -> how many."""
        # The selected live dots.
        m = self.sel & self.alive
        # How many there are.
        k = int(m.sum())
        # None are selected.
        if not k:
            return 0
        # Make it one step of the history.
        self.begin()
        # Mark them deleted.
        self.alive = self.alive & ~m
        # They are no longer selected.
        self.sel &= self.alive
        self.commit()
        return k

    def reset(self):
        """Every dot back where the LiDAR put it (one step of the history, so it can be undone)."""
        self.begin()
        # Back to the original pixels...
        self.x, self.y = self.u0.astype(np.float64), self.v0.astype(np.float64)
        # ...and bring back every deleted dot.
        self.alive = np.ones(self.n, bool)
        return self.commit()

    def undo(self):
        # Nothing to undo.
        if not self.undo_stack:
            return False
        # Keep the present state so it can be redone.
        self.redo_stack.append(self._snap())
        # Go back to the last saved state.
        self._restore(self.undo_stack.pop())
        return True

    def redo(self):
        # Nothing to redo.
        if not self.redo_stack:
            return False
        # Keep the present state so it can be undone.
        self.undo_stack.append(self._snap())
        # Go forward to the state that was undone.
        self._restore(self.redo_stack.pop())
        return True

    # ---- to and from the saved form
    def _pixels(self):
        """The whole pixel each live dot is on now, and whether it is inside the picture."""
        # Each dot's column, rounded to a whole pixel...
        u1 = np.rint(self.x).astype(np.int64)
        # ...and its row.
        v1 = np.rint(self.y).astype(np.int64)
        # Whether that pixel is inside the picture.
        inside = (u1 >= 0) & (u1 < self.W) & (v1 >= 0) & (v1 < self.H)
        return u1, v1, inside

    def edits(self):
        """What was done, as saved: {"moves": [[u0, v0, u1, v1], ...] (dots now on another pixel), "dels": [[u, v], ...] (dots deleted, or moved off the picture)}.  Sorted by the dots' old pixel,
        so the same corrections always give the same file."""
        # The whole pixel each dot is on now.
        u1, v1, inside = self._pixels()
        # Sort by original row, then column, so the same corrections always give the same file.
        order = np.lexsort((self.u0, self.v0))
        # Everything in that order.
        u0, v0, u1, v1 = self.u0[order], self.v0[order], u1[order], v1[order]
        # The dots that were deleted or moved off the picture.
        gone = ~(self.alive[order] & inside[order])
        # The dots now on a different pixel.
        moved = ~gone & ((u1 != u0) | (v1 != v0))
        # Moves as [old column, old row, new column, new row]; deletions as [column, row].
        return {"moves": np.column_stack([u0[moved], v0[moved], u1[moved], v1[moved]]).astype(int).tolist() if moved.any() else [],
                "dels": np.column_stack([u0[gone], v0[gone]]).astype(int).tolist() if gone.any() else []}

    def lost_to_overlap(self):
        """How many dots end on a pixel another dot also ends on (only one of them can stay: apply_edits keeps the later one)."""
        # The whole pixel each dot is on now.
        u1, v1, inside = self._pixels()
        # The live dots that are inside the picture.
        m = self.alive & inside
        # One number per pixel, so dots on the same pixel share a number.
        key = v1[m] * (self.W + 1) + u1[m]
        # Dots minus different pixels: the dots that cannot stay.
        return int(len(key) - len(np.unique(key)))

    def load_edits(self, edits):
        """Puts saved corrections back on the dots (as one step that can be undone).  -> how many named a dot the picture does not have (kept in self.stale)."""
        # Make the loading one step of the history.
        self.begin()
        # Look a dot up by its original pixel.
        index = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(self.u0, self.v0))}
        # Corrections that name a dot this picture does not have.
        stale = 0
        # Each saved move.
        for u0, v0, u1, v1 in edits.get("moves") or []:
            # The dot that was on the old pixel.
            k = index.get((int(u0), int(v0)))
            # There is no such dot any more.
            if k is None:
                stale += 1
                continue
            # Put it on the new pixel.
            self.x[k], self.y[k] = float(u1), float(v1)
        # Each saved deletion.
        for u, v in edits.get("dels") or []:
            k = index.get((int(u), int(v)))
            if k is None:
                stale += 1
                continue
            # Delete the dot.
            self.alive[k] = False
        # Deleted dots are not selected.
        self.sel &= self.alive
        # Kept for the window to show.
        self.stale = stale
        # Close the step.
        self.commit()
        return stale

    def depth(self):
        """The corrected depth image ((H, W) uint16)."""
        # The original dots with the corrections made.
        return apply_edits(self.to_depth_original(), self.edits())[0]

    def to_depth_original(self):
        # An empty depth image...
        d = np.zeros((self.H, self.W), np.uint16)
        # ...with every dot back on its original pixel.
        d[self.v0, self.u0] = self.z
        return d


def apply_edits(depth_mm, edits):
    """The depth image with the corrections made: a moved dot leaves its pixel and appears on the new one, a deleted dot leaves.  A dot that lands on a pixel another dot holds replaces it (and,
    of two that land on one pixel, the later one in the list stays).  A correction that names a pixel with no dot (the depth image has changed since) is left out and counted.
    -> (new array, {"moved", "deleted", "stale"})"""
    d = np.asarray(depth_mm)
    # A copy to change; the input is left alone.
    out = d.astype(np.uint16, copy=True)
    # The picture's height and width.
    H, W = out.shape
    # Counts for the report.
    moved, deleted, stale = 0, 0, 0
    # Moved dots, to be put on their new pixels once every old pixel is cleared.
    put = []
    # Each move.
    for u0, v0, u1, v1 in edits.get("moves") or []:
        # The old pixel is outside the picture or holds no dot: the correction is stale.
        if not (0 <= u0 < W and 0 <= v0 < H) or d[v0, u0] == 0:
            stale += 1
            continue
        # Remember the dot's distance and its new pixel.
        put.append((int(u1), int(v1), d[v0, u0]))
        # Clear the old pixel.
        out[v0, u0] = 0
    # Each deletion.
    for u, v in edits.get("dels") or []:
        # The same check: no dot there means a stale correction.
        if not (0 <= u < W and 0 <= v < H) or d[v, u] == 0:
            stale += 1
            continue
        # Remove the dot.
        out[v, u] = 0
        deleted += 1
    # Now put the moved dots on their new pixels (a later dot replaces an earlier one on the same pixel).
    for u1, v1, z in put:
        # The new pixel is inside the picture.
        if 0 <= u1 < W and 0 <= v1 < H:
            # Place the dot with its own distance.
            out[v1, u1] = z
            moved += 1
        else:
            # Moved off the picture: it counts as deleted.
            deleted += 1
    return out, {"moved": moved, "deleted": deleted, "stale": stale}


def write_depth_png(path, depth_mm):
    """A (H, W) uint16 depth image as a 16-bit PNG, written whole and then put in place (so a link to another file is replaced, never written through)."""
    # Pillow writes the PNG.
    from PIL import Image
    # Write to a side file first.
    tmp = path + ".part"
    # Save it as a 16-bit PNG.
    Image.fromarray(np.ascontiguousarray(depth_mm, np.uint16)).save(tmp, format="PNG", compress_level=3)
    # Swap it into place in one step, so a link at `path` is replaced and never written through.
    os.replace(tmp, path)


# ---------------------------------------------------------------- the corrections of a project
def _safe(name):
    """A file name for a picture id: the id itself when it is plain, else a short digest."""
    s = str(name)
    # The id itself when it is short and made of plain characters, else "id_" and a short digest.
    return s if re.fullmatch(r"[A-Za-z0-9_.\-]{1,120}", s) and not s.startswith(".") else "id_" + hashlib.sha1(s.encode("utf-8")).hexdigest()[:20]


def _write_json(path, obj):
    # Write to a side file first...
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        # Compact JSON, with no spaces.
        json.dump(obj, f, separators=(",", ":"))
    # ...then swap it into place, so a half-written file is never seen.
    os.replace(tmp, path)


class FixStore:
    """The corrections of a project, in `<project>/lidar_fixes`.  A record is {"id", "state": "fixed" | "fine", "session", "index", "side", "calibration", "time", "moves", "dels"}; the index
    (index.json) holds the same without the dots, so the list of what was done is read without opening every file.  Safe to read from many threads; written by one at a time."""

    def __init__(self, root):
        # The corrections folder as text.
        self.root = os.fspath(root)
        # One file per picture goes here.
        self.dir = os.path.join(self.root, "frames")
        # The list of what was done.
        self.index_path = os.path.join(self.root, "index.json")
        # Only one thread writes at a time.
        self.lock = threading.Lock()
        # The index as last read.
        self._index = None
        # The index file's size and time when it was read.
        self._stamp = None

    # ---- the index
    def _load(self):
        try:
            # The index file's size and modified time.
            st = os.stat(self.index_path)
            # Used to tell whether the file has changed.
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            # There is no index file yet.
            stamp = None
        # Not changed since the last read: use what is held.
        if self._index is not None and stamp == self._stamp:
            return self._index
        # An empty index to start with.
        idx = {"format": FORMAT, "frames": {}, "exports": 0}
        # There is a file: read it.
        if stamp is not None:
            try:
                with open(self.index_path, encoding="utf-8") as f:
                    d = json.load(f)
                # Only a file of the right shape is used.
                if isinstance(d, dict) and isinstance(d.get("frames"), dict):
                    idx = {"format": FORMAT, "frames": d["frames"], "exports": int(d.get("exports") or 0)}
            except (OSError, ValueError):
                # Unreadable: keep the empty index.
                pass
        # Remember the index with its stamp.
        self._index, self._stamp = idx, stamp
        return idx

    def _save(self):
        # Make the folder if it is not there.
        os.makedirs(self.root, exist_ok=True)
        # Write the index.
        _write_json(self.index_path, self._index)
        # Note the new size and time, so our own write is not mistaken for a change.
        st = os.stat(self.index_path)
        self._stamp = (st.st_mtime_ns, st.st_size)

    def index(self):
        """{picture id: {"state", "session", "index", "side", "calibration", "time", "moves": n, "dels": n}}"""
        # One thread at a time.
        with self.lock:
            # A copy of the picture entries.
            return dict(self._load()["frames"])

    def exports(self):
        with self.lock:
            # How many exports have been made.
            return int(self._load()["exports"])

    def next_version(self):
        """The number the next export gets (and counts it)."""
        with self.lock:
            idx = self._load()
            # Count this export.
            idx["exports"] = int(idx["exports"]) + 1
            # Save the new count.
            self._save()
            # The number this export gets.
            return idx["exports"]

    # ---- one picture
    def get(self, frame_id):
        """The saved record of a picture (with its dots), or None."""
        # The picture's own file.
        p = os.path.join(self.dir, _safe(frame_id) + ".json")
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            # Only a record that really is for this picture.
            return d if isinstance(d, dict) and d.get("id") == frame_id else None
        except (OSError, ValueError):
            # Missing or unreadable: no record.
            return None

    def state_of(self, frame_id):
        # The picture's entry in the index.
        rec = self.index().get(frame_id)
        # Its state, or None when there is no entry.
        return rec.get("state") if rec else None

    def put(self, frame_id, state, edits=None, session="", index=0, side="", calibration="", width=0, height=0):
        """Saves the record of a picture: state "fixed" with its corrections (`edits` = EditState.edits()), or "fine" (looked at, left as it is)."""
        # Only "fixed" or "fine" are allowed.
        if state not in STATES:
            raise ValueError("state must be 'fixed' or 'fine'")
        # No edits given means none.
        edits = edits or {}
        # The moves and deletions as plain lists.
        moves, dels = list(edits.get("moves") or []), list(edits.get("dels") or [])
        # Fixed with nothing changed is really "fine".
        if state == "fixed" and not moves and not dels:
            state = "fine"
        # A picture left as it is keeps no dots.
        if state == "fine":
            moves, dels = [], []
        # The record: the picture, its recording, side and lens, the time, and the dots.
        rec = {"id": frame_id, "state": state, "session": str(session), "index": int(index), "side": str(side), "calibration": str(calibration or ""), "time": round(time.time(), 1),
               "width": int(width), "height": int(height), "moves": moves, "dels": dels}
        # Only one thread writes at a time.
        with self.lock:
            # Make the frames folder if it is not there.
            os.makedirs(self.dir, exist_ok=True)
            # Write the picture's own file.
            _write_json(os.path.join(self.dir, _safe(frame_id) + ".json"), rec)
            idx = self._load()
            # The index keeps the same without the dots: only how many moved and how many were deleted.
            idx["frames"][frame_id] = {k: rec[k] for k in ("state", "session", "index", "side", "calibration", "time")} | {"moves": len(moves), "dels": len(dels)}
            # Save the index.
            self._save()
        return rec

    def remove(self, frame_id):
        """Forgets the corrections of a picture (it is as the LiDAR recorded it again).  -> True when there were some."""
        with self.lock:
            idx = self._load()
            # Take it out of the index, and note whether it was there.
            had = idx["frames"].pop(frame_id, None) is not None
            try:
                # Delete its file.
                os.remove(os.path.join(self.dir, _safe(frame_id) + ".json"))
            except OSError:
                # Already gone: that is fine.
                pass
            # Only rewrite the index if it changed.
            if had:
                self._save()
            return had

    def counts(self):
        """{"fixed": n, "fine": n, "train": n, "val": n} of the records (train / val = the side the picture was on when it was confirmed)."""
        # Start every count at 0.
        out = {"fixed": 0, "fine": 0, "train": 0, "val": 0}
        # Each record in the index.
        for r in self.index().values():
            # Count it under its state...
            out[r.get("state", "fine")] = out.get(r.get("state", "fine"), 0) + 1
            # ...and under its side, if it has one.
            if r.get("side") in ("train", "val"):
                out[r["side"]] += 1
        return out


class RunFixes:
    """What a run needs to put the corrections on its frames: add() for one frame (from many threads), report() for frames.json.  `key_of(frame)` = the lens the frame's dots are drawn with in the
    run (a record is used only when it was made with the same one)."""

    def __init__(self, store, key_of):
        # The store of corrections, and the function that says which lens a frame's dots are drawn with.
        self.store, self.key_of = store, key_of
        # A copy of the index, read once.
        self.index = store.index()
        # Many threads add frames; this protects the counts.
        self.lock = threading.Lock()
        # The counts for the report.
        self.stats = {"pictures": 0, "changed": 0, "moved": 0, "deleted": 0, "stale": 0, "other_lens": 0, "errors": 0, "train": 0, "val": 0}

    def wants(self, frame):
        # The frame's entry, if it has one.
        r = self.index.get(frame.id)
        # True only when it was corrected (not just looked at).
        return bool(r and r.get("state") == "fixed")

    def add(self, f, dest, side=""):
        """Makes the corrections of picture `f` in the depth image `dest` (the run's file, as the run has it: after the calibration).  A new file is written over `dest`, which may be a link to the
        project's own depth image: the link is replaced and never written through.  -> True when the file changed."""
        # The frame's entry in the index.
        rec_i = self.index.get(f.id)
        # It was not corrected: nothing to do.
        if not rec_i or rec_i.get("state") != "fixed":
            return False
        try:
            # Its full record, with the dots.
            rec = self.store.get(f.id)
            # The record's file is missing.
            if rec is None:
                return False
            # It was made with another lens than this run uses: leave the frame as it is.
            if str(rec.get("calibration") or "") != str(self.key_of(f) or ""):
                with self.lock:
                    # Count it.
                    self.stats["other_lens"] += 1
                return False
            # Pillow reads the PNG.
            from PIL import Image
            # Read the run's own depth image.
            with Image.open(dest) as im:
                depth = np.array(im).astype(np.uint16)
            # Make the corrections.
            out, st = apply_edits(depth, rec)
            # Write the result over the run's file (a link there is replaced, not written through).
            write_depth_png(dest, out)
            # Update the counts safely.
            with self.lock:
                self.stats["pictures"] += 1
                self.stats["changed"] += 1
                self.stats["moved"] += st["moved"]
                self.stats["deleted"] += st["deleted"]
                self.stats["stale"] += st["stale"]
                # Count it for its side too.
                if side in ("train", "val"):
                    self.stats[side] += 1
            return True
        except Exception:                                 # a picture that cannot be read or written stays as it is
            with self.lock:
                # Count the failure.
                self.stats["errors"] += 1
            return False

    def report(self):
        # A copy of the counts.
        s = dict(self.stats)
        # The counts under the names frames.json keeps.
        return {"pictures": s["pictures"], "moved_dots": s["moved"], "deleted_dots": s["deleted"], "training_pictures": s["train"], "held_out_pictures": s["val"],
                "left_out_other_lens": s["other_lens"], "stale": s["stale"], "errors": s["errors"], "in_the_store": len(self.index)}

    def text(self):
        """A line for the run's log."""
        # The report as one line.
        return report_text(self.report())


def report_text(r):
    """The line for a run's log from RunFixes.report() (what frames.json keeps under "fixes"); empty when there is nothing to say."""
    # Nothing was corrected or left out: nothing to say.
    if not r or not (r.get("pictures") or r.get("left_out_other_lens")):
        return ""
    # The main sentence: how many pictures, and how many dots were moved and deleted.
    bits = [f"dot corrections: {r['pictures']:,} pictures ({r['training_pictures']:,} training, {r['held_out_pictures']:,} held out), {r['moved_dots']:,} dots moved, {r['deleted_dots']:,} deleted"]
    # Add the pictures left as recorded because of another calibration.
    if r.get("left_out_other_lens"):
        bits.append(f"{r['left_out_other_lens']:,} pictures were corrected with another calibration and are used as recorded")
    # Add the corrections that no longer fit.
    if r.get("stale"):
        bits.append(f"{r['stale']:,} corrections named a dot that is no longer there")
    # The parts as one line.
    return "; ".join(bits)


def plan_text(store, plan_frames=None):
    """A line for the Data page: what the store holds (empty when it holds nothing)."""
    # How many records of each kind.
    c = store.counts()
    # The store is empty.
    if not (c["fixed"] or c["fine"]):
        return ""
    # A sentence for the Data page.
    return (f"Dot corrections: {c['fixed']:,} pictures corrected and {c['fine']:,} looked at and left as they are ({c['train']:,} of them on the training side, {c['val']:,} held out).")


# ---------------------------------------------------------------- which pictures were furthest off
def frame_errors(collected, rows, sides, range_m, dmin=0.1):
    """Picture by picture, how far off a network was: `collected` = lidar_net.collect_dots output for `rows` (dicts with "id", "session", "index"), `sides` = a side ("train" | "val") for each
    row.  -> [{"id", "session", "index", "side", "dots", "median_rel"}] for the pictures with at least MIN_DOTS dots (the relative error |answer - dot| / dot at each dot, the median of them)."""
    out = []
    # No dots were collected.
    if not collected or not len(collected.get("true", ())):
        return out
    # The labelled distance of every dot...
    true = np.asarray(collected["true"], np.float64)
    # ...the network's answer at it...
    pred = np.asarray(collected["pred"], np.float64)
    # ...and which picture (a row number) it belongs to.
    frame = np.asarray(collected["frame"])
    # Keep dots with real numbers and a positive labelled distance.
    good = np.isfinite(true) & np.isfinite(pred) & (true > 0)
    # Hold the labelled distances between dmin and the range...
    tc = np.clip(true, dmin, range_m)
    # ...and the answers the same way.
    pc = np.clip(pred, dmin, range_m)
    # The relative error at each dot.
    rel = np.abs(pc - tc) / tc
    # Sort the dots by picture, keeping their order within a picture.
    order = np.argsort(frame, kind="stable")
    frame_sorted = frame[order]
    # Where one picture's dots end and the next one's begin.
    cuts = np.flatnonzero(np.diff(frame_sorted)) + 1
    # One group of dots per picture.
    for seg in np.split(order, cuts):
        if not len(seg):
            continue
        # Keep only the dots that count.
        seg = seg[good[seg]]
        # Too few dots to rank this picture.
        if len(seg) < MIN_DOTS:
            continue
        # The picture's row number.
        k = int(frame[seg[0]])
        # Its row (id, recording, number).
        r = rows[k]
        # Its id, side, dot count and median relative error.
        out.append({"id": r["id"], "session": r.get("session", ""), "index": int(r.get("index", 0)), "side": sides[k], "dots": int(len(seg)), "median_rel": float(np.median(rel[seg]))})
    return out


def write_errors(run_dir, rows, best_epoch=None, range_m=None):
    """frame_errors.json of a run: the rows of frame_errors(), worst first."""
    # The worst first.
    rows = sorted(rows, key=lambda r: -r["median_rel"])
    # Write the file: the format name, the best epoch, the range, the time and the rows.
    _write_json(os.path.join(run_dir, ERRORS_FILE), {"format": ERRORS_FORMAT, "best_epoch": best_epoch, "range_m": range_m, "time": round(time.time(), 1), "frames": rows})
    # Where it was written.
    return os.path.join(run_dir, ERRORS_FILE)


def read_errors(path):
    """The rows of a run's frame_errors.json, worst first ([] when there is no usable file)."""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        # Only a file of the right kind.
        if isinstance(d, dict) and d.get("format") == ERRORS_FORMAT:
            # Its rows, worst first (anything that is not a row with an id is dropped).
            return sorted((r for r in d.get("frames", []) if isinstance(r, dict) and "id" in r), key=lambda r: -float(r.get("median_rel", 0.0)))
    except (OSError, ValueError):
        # Unreadable: fall through to an empty list.
        pass
    return []


def error_runs(runs_dir):
    """The runs of a project folder that kept frame_errors.json, newest first: [{"run", "path", "time", "pictures", "best_epoch"}]."""
    out = []
    try:
        # The run folders, sorted by name, last first.
        names = sorted(os.listdir(runs_dir), reverse=True)
    except OSError:
        return out
    # Each run folder.
    for n in names:
        # Where its errors file would be.
        p = os.path.join(runs_dir, n, ERRORS_FILE)
        # This run has none.
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            # Unreadable: skip the run.
            continue
        # A file of the right kind: list the run.
        if isinstance(d, dict) and d.get("format") == ERRORS_FORMAT:
            out.append({"run": n, "path": p, "time": d.get("time"), "pictures": len(d.get("frames") or []), "best_epoch": d.get("best_epoch")})
    return out


# ---------------------------------------------------------------- the corrected data as a dataset
def split_name(session):
    """(base name, version, side) of a recording name the dataset export made, e.g. 'walk3_fix2_val' -> ('walk3', 2, 'val'); a plain name -> (name, 0, None)."""
    # Split the name into base, version number and side.
    m = _NAME_SUFFIX.match(str(session))
    # The base name.
    base = m.group("base") if m else str(session)
    # The base, the version (0 if none) and the side (None if none).
    return (base or str(session), int(m.group("n") or 0) if m else 0, m.group("side") if m else None)


def dataset_names(sides_of_session, version):
    """The names the recordings of an export get.  `sides_of_session` = {session: set of sides its pictures are on}.  A recording on one side is `<base>_fix<N>`; one on both sides (a single
    recording whose last part is held out) is two recordings, `<base>_fix<N>_train` and `<base>_fix<N>_val`.  -> {(session, side): name}"""
    out = {}
    # Each recording, with the sides its pictures are on.
    for s, sides in sides_of_session.items():
        # Its name without any earlier _fix suffix.
        base = split_name(s)[0]
        # Pictures on both sides: two recordings, one for each side.
        if len(sides) > 1:
            for side in sorted(sides):
                out[(s, side)] = f"{base}_fix{int(version)}_{side}"
        else:
            # Pictures on one side only: one recording.
            out[(s, next(iter(sides)))] = f"{base}_fix{int(version)}"
    return out


def side_from_meta(meta):
    """The side ("train" | "val") a recording's meta.json says it is on, or None."""
    # The dataset block of meta.json, if it has one.
    d = (meta or {}).get(DATASET_KEY)
    # Its side.
    side = d.get("side") if isinstance(d, dict) else None
    # Only "train" or "val" count.
    return side if side in ("train", "val") else None


def meta_for_export(source_meta, side, version, source, edited, calibration_block=None, calibration_id=""):
    """The meta.json of an exported recording: the source's own, with the calibration block of the lens the exported dots are drawn with (when the run brought them to one) and DATASET_KEY."""
    # A deep copy of the source's meta.json, so the original is not changed.
    meta = json.loads(json.dumps(source_meta or {}))
    # The dots were brought to a calibration.
    if calibration_block:
        # Record that calibration.
        meta["calibration"] = calibration_block
        # Remove the older form of the same information.
        for k in ("camera_matrix", "distortion", "R_camera_from_lidar", "t_camera_from_lidar_m"):
            meta.pop(k, None)                              # (the older form is replaced by the block: it would say the old lens)
    # The dataset block: format, side, version, source, the edited sample numbers, the lens and the time.
    meta[DATASET_KEY] = {"format": DATASET_FORMAT, "side": side, "version": int(version), "source": str(source), "edited": sorted(int(i) for i in edited),
                         "calibration": str(calibration_id or ""), "made": time.strftime("%Y-%m-%d %H:%M")}
    return meta


def export_dataset(dest, recordings, progress=None, stop=None, name="", version=0):
    """Writes the corrected recordings into the folder `dest` (made new: it must not hold files already).  `recordings` = [{"name", "side", "meta": dict, "frames": [{"index", "image": path of the
    picture, "depth": () -> (H, W) uint16 (the corrected depth image), "time_unix", "sharpness", "edited": bool}]}].  One folder per recording, written as a Gimble recording is (index.csv, images/,
    depth/, meta.json), and dataset.json that says what is in it.  `stop()` true ends it (what was written is removed).  -> the summary dict (also dataset.json)."""
    # Refuse a folder that already holds files.
    if os.path.isdir(dest) and os.listdir(dest):
        raise ValueError(f"{dest} is not empty: choose a new folder")
    # Make the folder.
    os.makedirs(dest, exist_ok=True)
    # How many pictures there are in all.
    total = sum(len(r["frames"]) for r in recordings)
    # How many are written so far.
    done = 0
    # What dataset.json will say; the recordings are added as they are written.
    summary = {"format": DATASET_FORMAT, "name": name or os.path.basename(os.path.normpath(dest)), "version": int(version), "made": time.strftime("%Y-%m-%d %H:%M"), "recordings": []}
    try:
        # One folder per recording.
        for rec in recordings:
            # The recording's folder.
            folder = os.path.join(dest, rec["name"])
            # Its pictures folder...
            os.makedirs(os.path.join(folder, "images"), exist_ok=True)
            # ...and its depth folder.
            os.makedirs(os.path.join(folder, "depth"), exist_ok=True)
            # The index.csv rows, and counts of edited pictures and of dots.
            rows, edited, dots = [], 0, 0
            # Each picture, in the order of its number.
            for fr in sorted(rec["frames"], key=lambda f: f["index"]):
                # Stopped from outside.
                if stop and stop():
                    # Jump out; the handler below removes what was written.
                    raise InterruptedError("stopped")
                # The picture's number.
                idx = int(fr["index"])
                # Its file name without the ending: the number with six digits.
                stem = f"{idx:06d}"
                # Where its picture goes in the recording's folder.
                img = os.path.join("images", stem + ".jpg")
                # Where its depth image goes.
                dep = os.path.join("depth", stem + ".png")
                # Link or copy the picture.
                _copy_picture(fr["image"], os.path.join(folder, img))
                # Work out the corrected depth image.
                d = fr["depth"]()
                # Write it.
                write_depth_png(os.path.join(folder, dep), d)
                # How many dots it has.
                n = int(np.count_nonzero(d))
                dots += n
                # Count the picture if it was edited.
                edited += bool(fr.get("edited"))
                # The picture's row for index.csv (paths with forward slashes, empty where there is no value).
                rows.append({"idx": idx, "image": img.replace(os.sep, "/"), "depth": dep.replace(os.sep, "/"), "lidar": "", "time_unix": "" if fr.get("time_unix") is None else fr["time_unix"],
                             "depth_pixels": n, "sharpness": "" if fr.get("sharpness") is None else fr["sharpness"]})
                done += 1
                # Report progress every 10 pictures and at the end.
                if progress and (done % 10 == 0 or done == total):
                    progress(done, total)
            # Write the recording's index.csv.
            with open(os.path.join(folder, "index.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["idx", "image", "depth", "lidar", "time_unix", "depth_pixels", "sharpness"])
                w.writeheader()
                w.writerows(rows)
            # Write its meta.json.
            _write_json(os.path.join(folder, "meta.json"), rec["meta"])
            # Note the recording in the summary.
            summary["recordings"].append({"name": rec["name"], "side": rec["side"], "pictures": len(rows), "edited": edited, "dots": dots})
    except BaseException:
        # Something went wrong or it was stopped: remove what was written, so no half-made dataset is left.
        shutil.rmtree(dest, ignore_errors=True)
        # Then pass the problem on.
        raise
    # All written: save the summary as dataset.json.
    with open(os.path.join(dest, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary


def _copy_picture(src, dst):
    """The picture file as it is (hard-linked where the drive allows, else copied)."""
    try:
        # A hard link takes no extra space.
        os.link(src, dst)
    except OSError:
        # A link is not possible here: copy instead.
        shutil.copyfile(src, dst)


def dataset_recordings(folder):
    """The recording folders of a dataset (or of one recording): [(path, side or None, meta)], those that are written as a Gimble recording (index.csv and images/)."""
    folder = os.fspath(folder)
    # The folder itself when it is one recording, else every folder inside it.
    cands = [folder] if os.path.isfile(os.path.join(folder, "index.csv")) else [os.path.join(folder, n) for n in sorted(os.listdir(folder))]
    out = []
    for p in cands:
        # Only those written as a Gimble recording (index.csv and an images folder).
        if os.path.isfile(os.path.join(p, "index.csv")) and os.path.isdir(os.path.join(p, "images")):
            try:
                with open(os.path.join(p, "meta.json"), encoding="utf-8") as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                # No meta.json, or not valid: no information.
                meta = {}
            # The folder, its side and its meta.json.
            out.append((p, side_from_meta(meta), meta if isinstance(meta, dict) else {}))
    return out


def import_dataset(project_data, folder, progress=None):
    """Takes the recordings of a dataset into an Annotator project (annotator_core.Project) with its own import, one after the other.  A recording already in the project is not written twice
    (the Annotator skips pictures it has).  -> [{"session", "side", "new", "skipped", "no_depth"}]"""
    # The recordings in the folder.
    recs = dataset_recordings(folder)
    # None were found.
    if not recs:
        raise ValueError("There is no recording in this folder (a recording has index.csv and a folder of images).")
    out = []
    # One recording after another.
    for k, (path, side, _meta) in enumerate(recs):
        # Use the Annotator's own import, and note the side in the project.
        res = project_data.import_gimble_session(path, stride=1, copy_lidar=False, progress_cb=None, source_path=os.path.abspath(path), extra={"lidar_dataset": {"side": side}})
        # What came of it: pictures added, skipped, without depth, and missing.
        out.append({"session": res["session_id"], "side": side, "new": len(res["new_ids"]), "skipped": res["skipped_existing"], "no_depth": len(res["no_depth"]), "missing": len(res["missing"])})
        if progress:
            # Report how many recordings are done.
            progress(k + 1, len(recs))
    return out


def dataset_sides(data):
    """{recording: "train" | "val"} for the recordings of the Annotator project `data` that came from a dataset (their meta.json says the side)."""
    out = {}
    # The project's recordings folder.
    sdir = getattr(data, "sessions_dir", "") or ""
    # No such folder: no sides.
    if not sdir or not os.path.isdir(sdir):
        return out
    # Each recording.
    for name in sorted(os.listdir(sdir)):
        try:
            with open(os.path.join(sdir, name, "meta.json"), encoding="utf-8") as f:
                # The side its meta.json says.
                side = side_from_meta(json.load(f))
        except (OSError, ValueError):
            # No usable meta.json.
            side = None
        # Only recordings that came from a dataset.
        if side:
            out[name] = side
    return out
