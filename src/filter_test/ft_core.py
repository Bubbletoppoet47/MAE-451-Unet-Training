"""ft_core.py - the data side of the filter test: the settings, bringing the dataset zip in, the recordings and how they are split, and the numbers about the results.
Only numpy and the standard library: nothing here needs PyTorch or Qt (the network is trained by ft_worker.py, in the Python that has PyTorch).

What the filter test does, in the words the window and the summary use:
    1. a few whole recordings are set aside as the TEST GROUP; nothing is trained on them or filtered with them, they are only used to score the final models;
    2. the other recordings are dealt into FOLDS (5 groups of recordings);
    3. for each fold a brand new Speck is trained on the pictures of the OTHER folds and then grades every picture of the fold it never saw (how far off it is at the LiDAR dots);
    4. the pictures at or under the maximum error make the GOOD SET; the next round trains each fold's model on the good pictures of the other folds and grades again (the set grows);
    5. the good set is split into good training and good validation by whole recordings;
    6. two models of the same size are trained, A on random pictures and B on the good ones, and both are scored on the test group: that is what says whether the filter helps.
"""
import csv
import hashlib
import json
import math
import os
import random
import shutil
import time
import zipfile

import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.join(HERE, "trainer_code") not in sys.path:
    sys.path.insert(0, os.path.join(HERE, "trainer_code"))
import zipsrc  # noqa: E402  (the zip reader: a picture's path may point into the dataset zip)

MIN_DOTS = 20                          # a picture with fewer dots is not graded (the same number the Trainer's Correct dots window uses)
BANDS = ((0.0, 3.0), (3.0, 6.0), (6.0, 12.0), (12.0, 1e9))        # metres: the distance bands the numbers are given in

DEFAULTS = {
    "max_error": 26.0,                 # per cent: a picture whose own error (the median over its dots) is above this is not kept
    "test_share": 15.0,                # per cent of the pictures, as whole recordings, set aside and never used for anything but the final check
    "folds": 5,
    "rounds": 2,                       # round 1 is graded by models that never saw the picture's recording; later rounds train on the good pictures of the other folds
    "repeats": 3,                      # models trained for each of A and B in the final check
    "train_pictures": 3000,            # pictures one model trains on (what the Trainer's "one in 40" came to for the Speck run)
    "val_pictures": 400,               # pictures one model picks its best epoch on
    "val_share": 20.0,                 # per cent of the pictures, as whole recordings, kept back from each model's training for that (and for the good validation set)
    "stop_growth": 1.0,                # per cent: the rounds stop when fewer than this share of the good pictures changed
    "seed": 1,
    "size": "k",                       # Speck
    "epochs": 50,
    "batch": 8,
    "imgsz": 320,
    "lr": 0.002,
    "weight_decay": "aggressive",
    "bins": 64,
    "softness": 10,
    "weights": True,
    "cores": 0,
    "every": 1,                        # use one picture in this many (1 = all of them; a trial run uses a few)
    "export": True,                    # write the good set as a dataset the Trainer can import
    "python": "",                      # the Python that has PyTorch ("" = look for one)
    "work_dir": "",                    # where the results and the models' working files go ("" = the folders next to this program)
}
INT_KEYS = ("every", "folds", "rounds", "repeats", "train_pictures", "val_pictures", "seed", "epochs", "batch", "imgsz", "bins", "softness", "cores")
FLOAT_KEYS = ("max_error", "test_share", "val_share", "stop_growth", "lr")
LIMITS = {"every": (1, 1000), "max_error": (1.0, 500.0), "test_share": (5.0, 50.0), "folds": (2, 20), "rounds": (1, 10), "repeats": (1, 10), "train_pictures": (8, 100000), "val_pictures": (4, 20000),
          "val_share": (5.0, 50.0), "stop_growth": (0.0, 50.0), "epochs": (1, 1000), "batch": (1, 256), "imgsz": (32, 1280), "bins": (8, 512), "softness": (0, 100), "cores": (0, 256),
          "lr": (1e-6, 1.0)}


def clean_settings(s=None):
    """DEFAULTS over what was saved, every number made a number and held to a sensible range; anything unknown is dropped."""
    out = dict(DEFAULTS)
    for k, v in (s or {}).items():
        if k not in out:
            continue
        try:
            if k in INT_KEYS:
                v = int(round(float(v)))
            elif k in FLOAT_KEYS:
                v = float(v)
            elif k in ("weights", "export"):
                v = bool(v)
            else:
                v = str(v) if isinstance(DEFAULTS[k], str) else v
        except (TypeError, ValueError):
            continue
        if k in LIMITS:
            lo, hi = LIMITS[k]
            v = min(max(v, lo), hi)
        out[k] = v
    if out["size"] not in ("k", "t", "n", "s", "m", "l"):
        out["size"] = "k"
    if out["weight_decay"] not in ("soft", "moderate", "aggressive"):
        out["weight_decay"] = "aggressive"
    return out


# ---------------------------------------------------------------- the dataset, read where it is
def _row(uid, session, index, image, depth, e, present):
    dots = int(e.get("depth_pixels") or 0)
    return {"id": uid, "session": session, "index": index, "image": image, "depth": depth, "width": int(e.get("width") or 0), "height": int(e.get("height") or 0), "dots": dots,
            "sharpness": e.get("sharpness"), "time_unix": e.get("time_unix"), "ok": bool(e.get("has_depth", True)) and dots >= MIN_DOTS and bool(present)}


def open_zip(zip_path):
    """The pictures of a dataset zip (the Annotator's "gimble-folder-v2": index.json, images/ and depth/), WITHOUT unpacking it: a picture's path points into the zip (zipsrc) and is
    read when the network needs it.  -> {"kind": "zip", "path", "rows", "text"}"""
    zip_path = os.path.abspath(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        if "index.json" not in names:
            raise ValueError("This zip has no index.json: it is not a dataset zip made by the Annotator (a folder with index.json, images and depth).")
        d = json.loads(z.read("index.json").decode("utf-8"))
    entries = d.get("images") if isinstance(d, dict) else d
    rows = []
    for e in entries or []:
        uid = str(e.get("uid") or "")
        if not uid:
            continue
        i, dp = f"images/{uid}.jpg", f"depth/{uid}.png"
        rows.append(_row(uid, str(e.get("set") or e.get("session_id") or e.get("source") or "?"), int(e.get("sample_index") or 0), zipsrc.make_path(zip_path, i),
                         zipsrc.make_path(zip_path, dp), e, i in names and dp in names))
    return _finish("zip", zip_path, rows)


def open_project(folder):
    """The pictures of an Annotator project folder (.annotator), read in place: the pictures are in images/annotated or images/unannotated, the depth images in depth/, the list in
    manifest.json.  Nothing is copied.  -> {"kind": "project", "path", "rows", "text"}"""
    folder = os.path.abspath(folder)
    man = read_json(os.path.join(folder, "manifest.json"))
    if not isinstance(man, dict) or not isinstance(man.get("images"), dict):
        raise ValueError("This folder has no manifest.json of an Annotator project (a .annotator folder).")

    def listing(*parts):
        try:
            return set(os.listdir(os.path.join(folder, *parts)))
        except OSError:
            return set()
    have_i = {"annotated": listing("images", "annotated"), "unannotated": listing("images", "unannotated")}
    have_d = listing("depth")
    rows = []
    for key, m in man["images"].items():
        if not m.get("has_depth"):
            continue
        first, other = ("annotated", "unannotated") if m.get("annotated") else ("unannotated", "annotated")
        sub = first if (key + ".jpg") in have_i[first] else other
        rows.append(_row(str(key), str(m.get("session_id") or m.get("source_name") or m.get("set_name") or "?"), int(m.get("sample_index") or 0),
                         os.path.join(folder, "images", sub, key + ".jpg"), os.path.join(folder, "depth", key + ".png"), m, (key + ".jpg") in have_i[sub] and (key + ".png") in have_d))
    return _finish("project", folder, rows)


def open_dataset(path):
    """A dataset zip or an Annotator project folder -> open_zip / open_project."""
    if os.path.isdir(path):
        return open_project(path)
    if os.path.isfile(path):
        return open_zip(path)
    raise ValueError(f"{path} is not there")


def _finish(kind, path, rows):
    rows.sort(key=lambda r: (r["session"], r["index"], r["id"]))
    good = sum(1 for r in rows if r["ok"])
    sess = len({r["session"] for r in rows})
    text = (f"{len(rows):,} pictures in {sess} recordings, read straight out of the zip (nothing is unpacked)" if kind == "zip" else
            f"{len(rows):,} pictures in {sess} recordings, read where they are in the Annotator project (nothing is copied)")
    if good != len(rows):
        text += f"; {len(rows) - good:,} cannot be used (a file is missing, or fewer than {MIN_DOTS} dots)"
    return {"kind": kind, "path": path, "rows": rows, "text": text}


# ---------------------------------------------------------------- splitting
def thin_rows(rows, every):
    """One picture in `every` of each recording (the first, then every `every`-th), whole recordings kept: what a trial run uses.  every = 1 returns the rows as they are."""
    every = max(1, int(every))
    if every == 1:
        return list(rows)
    seen, out = {}, []
    for r in rows:
        n = seen.get(r["session"], 0)
        seen[r["session"]] = n + 1
        if n % every == 0:
            out.append(r)
    return out


def sessions_of(rows):
    """{recording: [rows]} in the order of the pictures."""
    out = {}
    for r in rows:
        out.setdefault(r["session"], []).append(r)
    return out


def rng_for(seed, *words):
    """A random generator that depends on the seed and on words (so every choice has its own, and one choice never changes another)."""
    h = hashlib.sha1((str(int(seed)) + "|" + "|".join(str(w) for w in words)).encode("utf-8")).hexdigest()
    return random.Random(int(h[:12], 16))


def pick_sessions(sizes, share, rng, keep_one=True):
    """Whole recordings that add up to about `share` per cent of the pictures: {recording: pictures} -> a sorted list of recordings.  A recording that would overshoot the share by much is
    skipped for a smaller one; at least one is chosen, and (with keep_one) at least one is left."""
    names = sorted(sizes)
    rng.shuffle(names)
    total = sum(sizes.values())
    target = total * float(share) / 100.0
    got, out = 0, []
    for s in names:
        if got >= target:
            break
        if out and got + sizes[s] > target * 1.4:
            continue
        if keep_one and len(out) >= len(names) - 1:
            break
        out.append(s)
        got += sizes[s]
    return sorted(out)


def make_groups(rows, settings):
    """The test group and the folds: {"test": [recordings], "folds": [[recordings]], "sizes": {recording: graded pictures}}.  Counted over the pictures that can be graded ("ok").
    The folds are made by dealing the biggest recordings first to the fold with the fewest pictures, so they come out about the same size."""
    s = clean_settings(settings)
    sizes = {k: sum(1 for r in v if r["ok"]) for k, v in sessions_of(rows).items()}
    sizes = {k: v for k, v in sizes.items() if v > 0}
    if len(sizes) < 4:
        raise ValueError(f"There are only {len(sizes)} recordings with pictures that can be graded: the filter test needs at least 4 (a test group and two folds, each of whole recordings).")
    test = pick_sessions(sizes, s["test_share"], rng_for(s["seed"], "test"))
    rest = sorted(k for k in sizes if k not in test)
    k = max(2, min(int(s["folds"]), len(rest)))
    order = sorted(rest, key=lambda n: (-sizes[n], rng_for(s["seed"], "order", n).random()))
    folds, load = [[] for _ in range(k)], [0] * k
    for n in order:
        j = min(range(k), key=lambda i: (load[i], i))
        folds[j].append(n)
        load[j] += sizes[n]
    return {"test": test, "folds": [sorted(f) for f in folds], "sizes": sizes}


def even_pick(rows, n, offset=0.0):
    """About `n` pictures spread evenly over `rows` (the order of the pictures, so every recording takes its share); `offset` (0 to 1) moves the choice by a part of a step, so a second
    pick takes other pictures."""
    rows = list(rows)
    n = int(n)
    if n <= 0 or not rows:
        return []
    if len(rows) <= n:
        return rows
    step = (len(rows) - 1) / max(1, n - 1) if n > 1 else 0.0
    idx = sorted({min(len(rows) - 1, int(round(i * step + float(offset) * step * 0.5))) for i in range(n)})
    return [rows[i] for i in idx]


def task_key(spec):
    """A short name for a task that depends on everything that decides its result (the pictures, the settings, the seed), so a task that was done is not done again."""
    body = {k: spec[k] for k in ("kind", "cfg", "range_m", "seed") if k in spec}
    for k in ("train", "val", "score", "sample"):
        if k in spec:
            body[k] = [r["id"] for r in spec[k]]
    return hashlib.sha1(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def row_for_worker(r):
    """The part of a picture's row the network's code needs."""
    return {"id": r["id"], "session": r["session"], "index": r["index"], "image": r["image"], "depth": r["depth"], "width": r["width"], "height": r["height"]}


def cfg_for_worker(s):
    """The settings a model is trained with (the Trainer's Speck run, unless the settings say otherwise)."""
    return {k: s[k] for k in ("size", "epochs", "batch", "imgsz", "lr", "weight_decay", "bins", "softness", "weights", "cores")}


# ---------------------------------------------------------------- numbers
def rel_errors(true, pred, range_m, dmin=0.3):
    """The relative error at every dot, the way the Trainer scores it: both numbers held between dmin and the range."""
    t = np.clip(np.asarray(true, np.float64), dmin, range_m)
    p = np.clip(np.asarray(pred, np.float64), dmin, range_m)
    return np.abs(p - t) / t


def pooled_scores(true, pred, range_m, dmin=0.3):
    """The error over all the dots together (what the Trainer's held-out score is), and by distance band: {"n", "median_rel", "within_20", "bands": [{"lo", "hi", "n", "median_rel"}]}."""
    true = np.asarray(true, np.float64)
    pred = np.asarray(pred, np.float64)
    good = np.isfinite(true) & np.isfinite(pred) & (true > 0)
    true, pred = true[good], pred[good]
    if not len(true):
        return {"n": 0, "median_rel": None, "within_20": None, "bands": []}
    rel = rel_errors(true, pred, range_m, dmin)
    bands = []
    for lo, hi in BANDS:
        m = (true >= lo) & (true < hi)
        bands.append({"lo": lo, "hi": hi if hi < 1e8 else None, "n": int(m.sum()), "median_rel": float(np.median(rel[m])) if m.any() else None})
    return {"n": int(len(rel)), "median_rel": float(np.median(rel)), "within_20": float(np.mean(rel <= 0.2)), "bands": bands}


def picture_scores(errs, max_error):
    """The numbers of a set of pictures' own errors (fractions): count, median, mean, share at or under the maximum error."""
    e = np.asarray([x for x in errs if x is not None and np.isfinite(x)], np.float64)
    if not len(e):
        return {"n": 0, "median": None, "mean": None, "share_ok": None}
    return {"n": int(len(e)), "median": float(np.median(e)), "mean": float(np.mean(e)), "share_ok": float(np.mean(e <= max_error / 100.0))}


def ranks(x):
    """The ranks of the numbers in x (ties get the average rank), for a rank correlation."""
    x = np.asarray(x, np.float64)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def rank_correlation(a, b):
    """Spearman's rank correlation of two lists (None when it cannot be told)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return None
    ra, rb = ranks(a[ok]), ranks(b[ok])
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def band_shares(dists):
    """The share of the pictures (by their median dot distance) in each distance band."""
    d = np.asarray([x for x in dists if x is not None and np.isfinite(x)], np.float64)
    if not len(d):
        return [None] * len(BANDS)
    return [float(np.mean((d >= lo) & (d < hi))) for lo, hi in BANDS]


def band_name(lo, hi):
    return f"{lo:g} to {hi:g} m" if hi and hi < 1e8 else f"{lo:g} m and more"


# ---------------------------------------------------------------- files
def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def hms(seconds):
    """A time as '2 h 05 min', '14 min' or '40 s'."""
    s = int(round(max(0.0, seconds)))
    if s >= 3600:
        return f"{s // 3600} h {(s % 3600) // 60:02d} min"
    if s >= 90:
        return f"{round(s / 60)} min"
    return f"{s} s"
