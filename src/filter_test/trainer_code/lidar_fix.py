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
import csv
import hashlib
import json
import math
import os
import re
import shutil
import threading
import time

import numpy as np

FORMAT = "openpara-lidar-fixes"
DATASET_FORMAT = "openpara-lidar-dataset"
DATASET_KEY = "openpara_lidar_dataset"            # in a recording's meta.json: {"format", "side", "version", "source", "edited": [sample numbers], "calibration": id the dots are drawn with}
ERRORS_FILE = "frame_errors.json"                  # in a run's folder: how far off the network was, picture by picture
ERRORS_FORMAT = "openpara-lidar-frame-errors"
MAX_UNDO = 200
MIN_DOTS = 20                                      # a picture with fewer dots is not ranked (its median would say nothing)
STATES = ("fixed", "fine")                         # fixed = dots were changed; fine = looked at and left as it is
_NAME_SUFFIX = re.compile(r"^(?P<base>.*?)(?:_fix(?P<n>\d+)(?:_(?P<side>train|val))?)?$")


# ---------------------------------------------------------------- dots of one picture, while they are corrected
def points_in_polygon(x, y, poly):
    """Which of the points (x, y arrays) lie inside the polygon `poly` (list of (x, y), at least 3): the even-odd rule, all at once."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    inside = np.zeros(len(x), bool)
    p = [(float(a), float(b)) for a, b in poly]
    if len(p) < 3 or not len(x):
        return inside
    j = len(p) - 1
    for i in range(len(p)):
        xi, yi = p[i]
        xj, yj = p[j]
        if yi != yj:
            cross = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
            inside ^= cross
        j = i
    return inside


class EditState:
    """The dots of one picture while a person corrects them.  `depth_mm` = the picture's depth image as the run sees it ((H, W) uint16 millimetres, 0 = no dot).
    Dots are kept at float positions while they are dragged and are put on whole pixels (edits()) when the picture is confirmed.  Every change is one step of the history (undo / redo).
    A drag is begin() ... preview_*() any number of times ... commit() (or cancel()): the preview is always worked out from where the dots were at begin(), so it does not drift."""

    def __init__(self, depth_mm):
        d = np.asarray(depth_mm)
        self.H, self.W = int(d.shape[0]), int(d.shape[1])
        v, u = np.nonzero(d)
        self.u0 = u.astype(np.int32)
        self.v0 = v.astype(np.int32)
        self.z = d[v, u].astype(np.uint16)
        self.x = self.u0.astype(np.float64)
        self.y = self.v0.astype(np.float64)
        self.alive = np.ones(len(u), bool)
        self.sel = np.zeros(len(u), bool)
        self.undo_stack, self.redo_stack = [], []
        self._base = None
        self.stale = 0                                   # corrections that named a dot this picture no longer has (load_edits)

    # ---- what there is
    @property
    def n(self):
        return int(len(self.z))

    def n_alive(self):
        return int(self.alive.sum())

    def n_selected(self):
        return int((self.sel & self.alive).sum())

    def _snap(self):
        return (self.x.copy(), self.y.copy(), self.alive.copy())

    def _restore(self, snap):
        self.x, self.y, self.alive = snap[0].copy(), snap[1].copy(), snap[2].copy()
        self.sel &= self.alive

    def _same_as(self, snap):
        return bool(np.array_equal(snap[2], self.alive) and np.allclose(snap[0], self.x) and np.allclose(snap[1], self.y))

    def changed(self):
        """True when any dot has been moved (to another pixel) or deleted."""
        e = self.edits()
        return bool(e["moves"] or e["dels"])

    # ---- selection (it is not part of the history)
    def select_none(self):
        self.sel[:] = False

    def select_all(self):
        self.sel[:] = self.alive

    def _select(self, hit, mode):
        hit = hit & self.alive
        if mode == "add":
            self.sel |= hit
        elif mode == "remove":
            self.sel &= ~hit
        else:
            self.sel = hit.copy()
        return self.n_selected()

    def select_rect(self, x0, y0, x1, y1, mode="replace"):
        """Selects the dots in the rectangle (picture pixels, any two opposite corners).  mode: "replace", "add" or "remove"."""
        xa, xb = sorted((float(x0), float(x1)))
        ya, yb = sorted((float(y0), float(y1)))
        return self._select((self.x >= xa) & (self.x <= xb) & (self.y >= ya) & (self.y <= yb), mode)

    def select_polygon(self, poly, mode="replace"):
        return self._select(points_in_polygon(self.x, self.y, poly), mode)

    def nearest(self, x, y, max_px=6.0):
        """The index of the live dot nearest to (x, y) within max_px, or -1."""
        if not self.alive.any():
            return -1
        d = np.where(self.alive, (self.x - x) ** 2 + (self.y - y) ** 2, np.inf)
        k = int(np.argmin(d))
        return k if d[k] <= max_px * max_px else -1

    def select_dot(self, x, y, mode="replace", max_px=6.0):
        k = self.nearest(x, y, max_px)
        hit = np.zeros(self.n, bool)
        if k >= 0:
            hit[k] = True
        return self._select(hit, mode)

    def bounds(self):
        """(x0, y0, x1, y1) of the selected dots, or None."""
        m = self.sel & self.alive
        if not m.any():
            return None
        return float(self.x[m].min()), float(self.y[m].min()), float(self.x[m].max()), float(self.y[m].max())

    # ---- a drag
    def begin(self):
        self._base = self._snap()

    def cancel(self):
        if self._base is not None:
            self._restore(self._base)
        self._base = None

    def commit(self):
        """Ends the drag.  -> True when something changed (and is now one step of the history)."""
        base, self._base = self._base, None
        if base is None or self._same_as(base):
            return False
        self.undo_stack.append(base)
        del self.undo_stack[:-MAX_UNDO]
        self.redo_stack.clear()
        return True

    def _need_base(self):
        if self._base is None:
            raise RuntimeError("begin() the drag first")
        return self._base

    def preview_move(self, dx, dy):
        bx, by, _ = self._need_base()
        m = self.sel & self.alive
        self.x, self.y = bx.copy(), by.copy()
        self.x[m] += float(dx)
        self.y[m] += float(dy)

    def preview_scale(self, sx, sy, cx, cy):
        """The selected dots stretched by sx across and sy down about the point (cx, cy)."""
        bx, by, _ = self._need_base()
        m = self.sel & self.alive
        self.x, self.y = bx.copy(), by.copy()
        self.x[m] = cx + (bx[m] - cx) * float(sx)
        self.y[m] = cy + (by[m] - cy) * float(sy)

    def preview_rotate(self, angle, cx, cy):
        """The selected dots turned by `angle` (radians, clockwise on the screen: y points down) about (cx, cy)."""
        bx, by, _ = self._need_base()
        m = self.sel & self.alive
        c, s = math.cos(angle), math.sin(angle)
        self.x, self.y = bx.copy(), by.copy()
        self.x[m] = cx + (bx[m] - cx) * c - (by[m] - cy) * s
        self.y[m] = cy + (bx[m] - cx) * s + (by[m] - cy) * c

    def bend_weights(self, cx, cy, radius, base=None):
        """How much of a drag each dot follows: 1 under the pointer, 0 at `radius` and beyond, a smooth cosine between (only the selected dots when some are selected, else every live dot)."""
        bx, by, _ = base or self._need_base()
        d = np.hypot(bx - cx, by - cy)
        w = 0.5 * (1.0 + np.cos(np.pi * np.minimum(d / max(1e-6, float(radius)), 1.0)))
        w[d >= radius] = 0.0
        m = (self.sel & self.alive) if (self.sel & self.alive).any() else self.alive
        return np.where(m, w, 0.0)

    def preview_bend(self, cx, cy, dx, dy, radius):
        """Pulls the dots around (cx, cy), where the drag began, by (dx, dy): the nearer a dot is to that point the more of the pull it follows."""
        bx, by, _ = self._need_base()
        w = self.bend_weights(cx, cy, radius)
        self.x = bx + w * float(dx)
        self.y = by + w * float(dy)

    # ---- whole steps
    def move(self, dx, dy):
        self.begin()
        self.preview_move(dx, dy)
        return self.commit()

    def scale(self, sx, sy, cx, cy):
        self.begin()
        self.preview_scale(sx, sy, cx, cy)
        return self.commit()

    def rotate(self, angle, cx, cy):
        self.begin()
        self.preview_rotate(angle, cx, cy)
        return self.commit()

    def bend(self, cx, cy, dx, dy, radius):
        self.begin()
        self.preview_bend(cx, cy, dx, dy, radius)
        return self.commit()

    def delete(self):
        """Deletes the selected dots.  -> how many."""
        m = self.sel & self.alive
        k = int(m.sum())
        if not k:
            return 0
        self.begin()
        self.alive = self.alive & ~m
        self.sel &= self.alive
        self.commit()
        return k

    def reset(self):
        """Every dot back where the LiDAR put it (one step of the history, so it can be undone)."""
        self.begin()
        self.x, self.y = self.u0.astype(np.float64), self.v0.astype(np.float64)
        self.alive = np.ones(self.n, bool)
        return self.commit()

    def undo(self):
        if not self.undo_stack:
            return False
        self.redo_stack.append(self._snap())
        self._restore(self.undo_stack.pop())
        return True

    def redo(self):
        if not self.redo_stack:
            return False
        self.undo_stack.append(self._snap())
        self._restore(self.redo_stack.pop())
        return True

    # ---- to and from the saved form
    def _pixels(self):
        """The whole pixel each live dot is on now, and whether it is inside the picture."""
        u1 = np.rint(self.x).astype(np.int64)
        v1 = np.rint(self.y).astype(np.int64)
        inside = (u1 >= 0) & (u1 < self.W) & (v1 >= 0) & (v1 < self.H)
        return u1, v1, inside

    def edits(self):
        """What was done, as saved: {"moves": [[u0, v0, u1, v1], ...] (dots now on another pixel), "dels": [[u, v], ...] (dots deleted, or moved off the picture)}.  Sorted by the dots' old pixel,
        so the same corrections always give the same file."""
        u1, v1, inside = self._pixels()
        order = np.lexsort((self.u0, self.v0))
        u0, v0, u1, v1 = self.u0[order], self.v0[order], u1[order], v1[order]
        gone = ~(self.alive[order] & inside[order])
        moved = ~gone & ((u1 != u0) | (v1 != v0))
        return {"moves": np.column_stack([u0[moved], v0[moved], u1[moved], v1[moved]]).astype(int).tolist() if moved.any() else [],
                "dels": np.column_stack([u0[gone], v0[gone]]).astype(int).tolist() if gone.any() else []}

    def lost_to_overlap(self):
        """How many dots end on a pixel another dot also ends on (only one of them can stay: apply_edits keeps the later one)."""
        u1, v1, inside = self._pixels()
        m = self.alive & inside
        key = v1[m] * (self.W + 1) + u1[m]
        return int(len(key) - len(np.unique(key)))

    def load_edits(self, edits):
        """Puts saved corrections back on the dots (as one step that can be undone).  -> how many named a dot the picture does not have (kept in self.stale)."""
        self.begin()
        index = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(self.u0, self.v0))}
        stale = 0
        for u0, v0, u1, v1 in edits.get("moves") or []:
            k = index.get((int(u0), int(v0)))
            if k is None:
                stale += 1
                continue
            self.x[k], self.y[k] = float(u1), float(v1)
        for u, v in edits.get("dels") or []:
            k = index.get((int(u), int(v)))
            if k is None:
                stale += 1
                continue
            self.alive[k] = False
        self.sel &= self.alive
        self.stale = stale
        self.commit()
        return stale

    def depth(self):
        """The corrected depth image ((H, W) uint16)."""
        return apply_edits(self.to_depth_original(), self.edits())[0]

    def to_depth_original(self):
        d = np.zeros((self.H, self.W), np.uint16)
        d[self.v0, self.u0] = self.z
        return d


def apply_edits(depth_mm, edits):
    """The depth image with the corrections made: a moved dot leaves its pixel and appears on the new one, a deleted dot leaves.  A dot that lands on a pixel another dot holds replaces it (and,
    of two that land on one pixel, the later one in the list stays).  A correction that names a pixel with no dot (the depth image has changed since) is left out and counted.
    -> (new array, {"moved", "deleted", "stale"})"""
    d = np.asarray(depth_mm)
    out = d.astype(np.uint16, copy=True)
    H, W = out.shape
    moved, deleted, stale = 0, 0, 0
    put = []
    for u0, v0, u1, v1 in edits.get("moves") or []:
        if not (0 <= u0 < W and 0 <= v0 < H) or d[v0, u0] == 0:
            stale += 1
            continue
        put.append((int(u1), int(v1), d[v0, u0]))
        out[v0, u0] = 0
    for u, v in edits.get("dels") or []:
        if not (0 <= u < W and 0 <= v < H) or d[v, u] == 0:
            stale += 1
            continue
        out[v, u] = 0
        deleted += 1
    for u1, v1, z in put:
        if 0 <= u1 < W and 0 <= v1 < H:
            out[v1, u1] = z
            moved += 1
        else:
            deleted += 1
    return out, {"moved": moved, "deleted": deleted, "stale": stale}


def write_depth_png(path, depth_mm):
    """A (H, W) uint16 depth image as a 16-bit PNG, written whole and then put in place (so a link to another file is replaced, never written through)."""
    from PIL import Image
    tmp = path + ".part"
    Image.fromarray(np.ascontiguousarray(depth_mm, np.uint16)).save(tmp, format="PNG", compress_level=3)
    os.replace(tmp, path)


# ---------------------------------------------------------------- the corrections of a project
def _safe(name):
    """A file name for a picture id: the id itself when it is plain, else a short digest."""
    s = str(name)
    return s if re.fullmatch(r"[A-Za-z0-9_.\-]{1,120}", s) and not s.startswith(".") else "id_" + hashlib.sha1(s.encode("utf-8")).hexdigest()[:20]


def _write_json(path, obj):
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)


class FixStore:
    """The corrections of a project, in `<project>/lidar_fixes`.  A record is {"id", "state": "fixed" | "fine", "session", "index", "side", "calibration", "time", "moves", "dels"}; the index
    (index.json) holds the same without the dots, so the list of what was done is read without opening every file.  Safe to read from many threads; written by one at a time."""

    def __init__(self, root):
        self.root = os.fspath(root)
        self.dir = os.path.join(self.root, "frames")
        self.index_path = os.path.join(self.root, "index.json")
        self.lock = threading.Lock()
        self._index = None
        self._stamp = None

    # ---- the index
    def _load(self):
        try:
            st = os.stat(self.index_path)
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            stamp = None
        if self._index is not None and stamp == self._stamp:
            return self._index
        idx = {"format": FORMAT, "frames": {}, "exports": 0}
        if stamp is not None:
            try:
                with open(self.index_path, encoding="utf-8") as f:
                    d = json.load(f)
                if isinstance(d, dict) and isinstance(d.get("frames"), dict):
                    idx = {"format": FORMAT, "frames": d["frames"], "exports": int(d.get("exports") or 0)}
            except (OSError, ValueError):
                pass
        self._index, self._stamp = idx, stamp
        return idx

    def _save(self):
        os.makedirs(self.root, exist_ok=True)
        _write_json(self.index_path, self._index)
        st = os.stat(self.index_path)
        self._stamp = (st.st_mtime_ns, st.st_size)

    def index(self):
        """{picture id: {"state", "session", "index", "side", "calibration", "time", "moves": n, "dels": n}}"""
        with self.lock:
            return dict(self._load()["frames"])

    def exports(self):
        with self.lock:
            return int(self._load()["exports"])

    def next_version(self):
        """The number the next export gets (and counts it)."""
        with self.lock:
            idx = self._load()
            idx["exports"] = int(idx["exports"]) + 1
            self._save()
            return idx["exports"]

    # ---- one picture
    def get(self, frame_id):
        """The saved record of a picture (with its dots), or None."""
        p = os.path.join(self.dir, _safe(frame_id) + ".json")
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            return d if isinstance(d, dict) and d.get("id") == frame_id else None
        except (OSError, ValueError):
            return None

    def state_of(self, frame_id):
        rec = self.index().get(frame_id)
        return rec.get("state") if rec else None

    def put(self, frame_id, state, edits=None, session="", index=0, side="", calibration="", width=0, height=0):
        """Saves the record of a picture: state "fixed" with its corrections (`edits` = EditState.edits()), or "fine" (looked at, left as it is)."""
        if state not in STATES:
            raise ValueError("state must be 'fixed' or 'fine'")
        edits = edits or {}
        moves, dels = list(edits.get("moves") or []), list(edits.get("dels") or [])
        if state == "fixed" and not moves and not dels:
            state = "fine"
        if state == "fine":
            moves, dels = [], []
        rec = {"id": frame_id, "state": state, "session": str(session), "index": int(index), "side": str(side), "calibration": str(calibration or ""), "time": round(time.time(), 1),
               "width": int(width), "height": int(height), "moves": moves, "dels": dels}
        with self.lock:
            os.makedirs(self.dir, exist_ok=True)
            _write_json(os.path.join(self.dir, _safe(frame_id) + ".json"), rec)
            idx = self._load()
            idx["frames"][frame_id] = {k: rec[k] for k in ("state", "session", "index", "side", "calibration", "time")} | {"moves": len(moves), "dels": len(dels)}
            self._save()
        return rec

    def remove(self, frame_id):
        """Forgets the corrections of a picture (it is as the LiDAR recorded it again).  -> True when there were some."""
        with self.lock:
            idx = self._load()
            had = idx["frames"].pop(frame_id, None) is not None
            try:
                os.remove(os.path.join(self.dir, _safe(frame_id) + ".json"))
            except OSError:
                pass
            if had:
                self._save()
            return had

    def counts(self):
        """{"fixed": n, "fine": n, "train": n, "val": n} of the records (train / val = the side the picture was on when it was confirmed)."""
        out = {"fixed": 0, "fine": 0, "train": 0, "val": 0}
        for r in self.index().values():
            out[r.get("state", "fine")] = out.get(r.get("state", "fine"), 0) + 1
            if r.get("side") in ("train", "val"):
                out[r["side"]] += 1
        return out


class RunFixes:
    """What a run needs to put the corrections on its frames: add() for one frame (from many threads), report() for frames.json.  `key_of(frame)` = the lens the frame's dots are drawn with in the
    run (a record is used only when it was made with the same one)."""

    def __init__(self, store, key_of):
        self.store, self.key_of = store, key_of
        self.index = store.index()
        self.lock = threading.Lock()
        self.stats = {"pictures": 0, "changed": 0, "moved": 0, "deleted": 0, "stale": 0, "other_lens": 0, "errors": 0, "train": 0, "val": 0}

    def wants(self, frame):
        r = self.index.get(frame.id)
        return bool(r and r.get("state") == "fixed")

    def add(self, f, dest, side=""):
        """Makes the corrections of picture `f` in the depth image `dest` (the run's file, as the run has it: after the calibration).  A new file is written over `dest`, which may be a link to the
        project's own depth image: the link is replaced and never written through.  -> True when the file changed."""
        rec_i = self.index.get(f.id)
        if not rec_i or rec_i.get("state") != "fixed":
            return False
        try:
            rec = self.store.get(f.id)
            if rec is None:
                return False
            if str(rec.get("calibration") or "") != str(self.key_of(f) or ""):
                with self.lock:
                    self.stats["other_lens"] += 1
                return False
            from PIL import Image
            with Image.open(dest) as im:
                depth = np.array(im).astype(np.uint16)
            out, st = apply_edits(depth, rec)
            write_depth_png(dest, out)
            with self.lock:
                self.stats["pictures"] += 1
                self.stats["changed"] += 1
                self.stats["moved"] += st["moved"]
                self.stats["deleted"] += st["deleted"]
                self.stats["stale"] += st["stale"]
                if side in ("train", "val"):
                    self.stats[side] += 1
            return True
        except Exception:                                 # a picture that cannot be read or written stays as it is
            with self.lock:
                self.stats["errors"] += 1
            return False

    def report(self):
        s = dict(self.stats)
        return {"pictures": s["pictures"], "moved_dots": s["moved"], "deleted_dots": s["deleted"], "training_pictures": s["train"], "held_out_pictures": s["val"],
                "left_out_other_lens": s["other_lens"], "stale": s["stale"], "errors": s["errors"], "in_the_store": len(self.index)}

    def text(self):
        """A line for the run's log."""
        return report_text(self.report())


def report_text(r):
    """The line for a run's log from RunFixes.report() (what frames.json keeps under "fixes"); empty when there is nothing to say."""
    if not r or not (r.get("pictures") or r.get("left_out_other_lens")):
        return ""
    bits = [f"dot corrections: {r['pictures']:,} pictures ({r['training_pictures']:,} training, {r['held_out_pictures']:,} held out), {r['moved_dots']:,} dots moved, {r['deleted_dots']:,} deleted"]
    if r.get("left_out_other_lens"):
        bits.append(f"{r['left_out_other_lens']:,} pictures were corrected with another calibration and are used as recorded")
    if r.get("stale"):
        bits.append(f"{r['stale']:,} corrections named a dot that is no longer there")
    return "; ".join(bits)


def plan_text(store, plan_frames=None):
    """A line for the Data page: what the store holds (empty when it holds nothing)."""
    c = store.counts()
    if not (c["fixed"] or c["fine"]):
        return ""
    return (f"Dot corrections: {c['fixed']:,} pictures corrected and {c['fine']:,} looked at and left as they are ({c['train']:,} of them on the training side, {c['val']:,} held out).")


# ---------------------------------------------------------------- which pictures were furthest off
def frame_errors(collected, rows, sides, range_m, dmin=0.1):
    """Picture by picture, how far off a network was: `collected` = lidar_net.collect_dots output for `rows` (dicts with "id", "session", "index"), `sides` = a side ("train" | "val") for each
    row.  -> [{"id", "session", "index", "side", "dots", "median_rel"}] for the pictures with at least MIN_DOTS dots (the relative error |answer - dot| / dot at each dot, the median of them)."""
    out = []
    if not collected or not len(collected.get("true", ())):
        return out
    true = np.asarray(collected["true"], np.float64)
    pred = np.asarray(collected["pred"], np.float64)
    frame = np.asarray(collected["frame"])
    good = np.isfinite(true) & np.isfinite(pred) & (true > 0)
    tc = np.clip(true, dmin, range_m)
    pc = np.clip(pred, dmin, range_m)
    rel = np.abs(pc - tc) / tc
    order = np.argsort(frame, kind="stable")
    frame_sorted = frame[order]
    cuts = np.flatnonzero(np.diff(frame_sorted)) + 1
    for seg in np.split(order, cuts):
        if not len(seg):
            continue
        seg = seg[good[seg]]
        if len(seg) < MIN_DOTS:
            continue
        k = int(frame[seg[0]])
        r = rows[k]
        out.append({"id": r["id"], "session": r.get("session", ""), "index": int(r.get("index", 0)), "side": sides[k], "dots": int(len(seg)), "median_rel": float(np.median(rel[seg]))})
    return out


def write_errors(run_dir, rows, best_epoch=None, range_m=None):
    """frame_errors.json of a run: the rows of frame_errors(), worst first."""
    rows = sorted(rows, key=lambda r: -r["median_rel"])
    _write_json(os.path.join(run_dir, ERRORS_FILE), {"format": ERRORS_FORMAT, "best_epoch": best_epoch, "range_m": range_m, "time": round(time.time(), 1), "frames": rows})
    return os.path.join(run_dir, ERRORS_FILE)


def read_errors(path):
    """The rows of a run's frame_errors.json, worst first ([] when there is no usable file)."""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict) and d.get("format") == ERRORS_FORMAT:
            return sorted((r for r in d.get("frames", []) if isinstance(r, dict) and "id" in r), key=lambda r: -float(r.get("median_rel", 0.0)))
    except (OSError, ValueError):
        pass
    return []


def error_runs(runs_dir):
    """The runs of a project folder that kept frame_errors.json, newest first: [{"run", "path", "time", "pictures", "best_epoch"}]."""
    out = []
    try:
        names = sorted(os.listdir(runs_dir), reverse=True)
    except OSError:
        return out
    for n in names:
        p = os.path.join(runs_dir, n, ERRORS_FILE)
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and d.get("format") == ERRORS_FORMAT:
            out.append({"run": n, "path": p, "time": d.get("time"), "pictures": len(d.get("frames") or []), "best_epoch": d.get("best_epoch")})
    return out


# ---------------------------------------------------------------- the corrected data as a dataset
def split_name(session):
    """(base name, version, side) of a recording name the dataset export made, e.g. 'walk3_fix2_val' -> ('walk3', 2, 'val'); a plain name -> (name, 0, None)."""
    m = _NAME_SUFFIX.match(str(session))
    base = m.group("base") if m else str(session)
    return (base or str(session), int(m.group("n") or 0) if m else 0, m.group("side") if m else None)


def dataset_names(sides_of_session, version):
    """The names the recordings of an export get.  `sides_of_session` = {session: set of sides its pictures are on}.  A recording on one side is `<base>_fix<N>`; one on both sides (a single
    recording whose last part is held out) is two recordings, `<base>_fix<N>_train` and `<base>_fix<N>_val`.  -> {(session, side): name}"""
    out = {}
    for s, sides in sides_of_session.items():
        base = split_name(s)[0]
        if len(sides) > 1:
            for side in sorted(sides):
                out[(s, side)] = f"{base}_fix{int(version)}_{side}"
        else:
            out[(s, next(iter(sides)))] = f"{base}_fix{int(version)}"
    return out


def side_from_meta(meta):
    """The side ("train" | "val") a recording's meta.json says it is on, or None."""
    d = (meta or {}).get(DATASET_KEY)
    side = d.get("side") if isinstance(d, dict) else None
    return side if side in ("train", "val") else None


def meta_for_export(source_meta, side, version, source, edited, calibration_block=None, calibration_id=""):
    """The meta.json of an exported recording: the source's own, with the calibration block of the lens the exported dots are drawn with (when the run brought them to one) and DATASET_KEY."""
    meta = json.loads(json.dumps(source_meta or {}))
    if calibration_block:
        meta["calibration"] = calibration_block
        for k in ("camera_matrix", "distortion", "R_camera_from_lidar", "t_camera_from_lidar_m"):
            meta.pop(k, None)                              # (the older form is replaced by the block: it would say the old lens)
    meta[DATASET_KEY] = {"format": DATASET_FORMAT, "side": side, "version": int(version), "source": str(source), "edited": sorted(int(i) for i in edited),
                         "calibration": str(calibration_id or ""), "made": time.strftime("%Y-%m-%d %H:%M")}
    return meta


def export_dataset(dest, recordings, progress=None, stop=None, name="", version=0):
    """Writes the corrected recordings into the folder `dest` (made new: it must not hold files already).  `recordings` = [{"name", "side", "meta": dict, "frames": [{"index", "image": path of the
    picture, "depth": () -> (H, W) uint16 (the corrected depth image), "time_unix", "sharpness", "edited": bool}]}].  One folder per recording, written as a Gimble recording is (index.csv, images/,
    depth/, meta.json), and dataset.json that says what is in it.  `stop()` true ends it (what was written is removed).  -> the summary dict (also dataset.json)."""
    if os.path.isdir(dest) and os.listdir(dest):
        raise ValueError(f"{dest} is not empty: choose a new folder")
    os.makedirs(dest, exist_ok=True)
    total = sum(len(r["frames"]) for r in recordings)
    done = 0
    summary = {"format": DATASET_FORMAT, "name": name or os.path.basename(os.path.normpath(dest)), "version": int(version), "made": time.strftime("%Y-%m-%d %H:%M"), "recordings": []}
    try:
        for rec in recordings:
            folder = os.path.join(dest, rec["name"])
            os.makedirs(os.path.join(folder, "images"), exist_ok=True)
            os.makedirs(os.path.join(folder, "depth"), exist_ok=True)
            rows, edited, dots = [], 0, 0
            for fr in sorted(rec["frames"], key=lambda f: f["index"]):
                if stop and stop():
                    raise InterruptedError("stopped")
                idx = int(fr["index"])
                stem = f"{idx:06d}"
                img = os.path.join("images", stem + ".jpg")
                dep = os.path.join("depth", stem + ".png")
                _copy_picture(fr["image"], os.path.join(folder, img))
                d = fr["depth"]()
                write_depth_png(os.path.join(folder, dep), d)
                n = int(np.count_nonzero(d))
                dots += n
                edited += bool(fr.get("edited"))
                rows.append({"idx": idx, "image": img.replace(os.sep, "/"), "depth": dep.replace(os.sep, "/"), "lidar": "", "time_unix": "" if fr.get("time_unix") is None else fr["time_unix"],
                             "depth_pixels": n, "sharpness": "" if fr.get("sharpness") is None else fr["sharpness"]})
                done += 1
                if progress and (done % 10 == 0 or done == total):
                    progress(done, total)
            with open(os.path.join(folder, "index.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["idx", "image", "depth", "lidar", "time_unix", "depth_pixels", "sharpness"])
                w.writeheader()
                w.writerows(rows)
            _write_json(os.path.join(folder, "meta.json"), rec["meta"])
            summary["recordings"].append({"name": rec["name"], "side": rec["side"], "pictures": len(rows), "edited": edited, "dots": dots})
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    with open(os.path.join(dest, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary


def _copy_picture(src, dst):
    """The picture file as it is (hard-linked where the drive allows, else copied)."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def dataset_recordings(folder):
    """The recording folders of a dataset (or of one recording): [(path, side or None, meta)], those that are written as a Gimble recording (index.csv and images/)."""
    folder = os.fspath(folder)
    cands = [folder] if os.path.isfile(os.path.join(folder, "index.csv")) else [os.path.join(folder, n) for n in sorted(os.listdir(folder))]
    out = []
    for p in cands:
        if os.path.isfile(os.path.join(p, "index.csv")) and os.path.isdir(os.path.join(p, "images")):
            try:
                with open(os.path.join(p, "meta.json"), encoding="utf-8") as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                meta = {}
            out.append((p, side_from_meta(meta), meta if isinstance(meta, dict) else {}))
    return out


def import_dataset(project_data, folder, progress=None):
    """Takes the recordings of a dataset into an Annotator project (annotator_core.Project) with its own import, one after the other.  A recording already in the project is not written twice
    (the Annotator skips pictures it has).  -> [{"session", "side", "new", "skipped", "no_depth"}]"""
    recs = dataset_recordings(folder)
    if not recs:
        raise ValueError("There is no recording in this folder (a recording has index.csv and a folder of images).")
    out = []
    for k, (path, side, _meta) in enumerate(recs):
        res = project_data.import_gimble_session(path, stride=1, copy_lidar=False, progress_cb=None, source_path=os.path.abspath(path), extra={"lidar_dataset": {"side": side}})
        out.append({"session": res["session_id"], "side": side, "new": len(res["new_ids"]), "skipped": res["skipped_existing"], "no_depth": len(res["no_depth"]), "missing": len(res["missing"])})
        if progress:
            progress(k + 1, len(recs))
    return out


def dataset_sides(data):
    """{recording: "train" | "val"} for the recordings of the Annotator project `data` that came from a dataset (their meta.json says the side)."""
    out = {}
    sdir = getattr(data, "sessions_dir", "") or ""
    if not sdir or not os.path.isdir(sdir):
        return out
    for name in sorted(os.listdir(sdir)):
        try:
            with open(os.path.join(sdir, name, "meta.json"), encoding="utf-8") as f:
                side = side_from_meta(json.load(f))
        except (OSError, ValueError):
            side = None
        if side:
            out[name] = side
    return out
