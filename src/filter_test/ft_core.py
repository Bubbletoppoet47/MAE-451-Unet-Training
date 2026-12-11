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
import csv  # writes the result tables
import hashlib  # makes short codes from text
import json  # reads and writes JSON files
import math  # (maths helpers)
import os  # file paths and folders
import random  # seeded random choices
import shutil  # (file copying)
import time  # (clock)
import zipfile  # reads the dataset zip

import sys  # the module search path

import numpy as np  # numpy: arrays and statistics

# This file's folder.
HERE = os.path.dirname(os.path.abspath(__file__))
# Make the trainer_code folder importable.
if os.path.join(HERE, "trainer_code") not in sys.path:
    # At the front of the search path.
    sys.path.insert(0, os.path.join(HERE, "trainer_code"))
import zipsrc  # noqa: E402  (the zip reader: a picture's path may point into the dataset zip)

MIN_DOTS = 20                          # a picture with fewer dots is not graded (the same number the Trainer's Correct dots window uses)
BANDS = ((0.0, 3.0), (3.0, 6.0), (6.0, 12.0), (12.0, 1e9))        # metres: the distance bands the numbers are given in

# Every setting and its starting value.
DEFAULTS = {
    "max_error": 26.0,                 # per cent: a picture whose own error (the median over its dots) is above this is not kept
    "test_share": 15.0,                # per cent of the pictures, as whole recordings, set aside and never used for anything but the final check
    "folds": 5,  # how many groups the recordings are dealt into
    "rounds": 2,                       # round 1 is graded by models that never saw the picture's recording; later rounds train on the good pictures of the other folds
    "repeats": 3,                      # models trained for each of A and B in the final check
    "train_pictures": 3000,            # pictures one model trains on (what the Trainer's "one in 40" came to for the Speck run)
    "val_pictures": 400,               # pictures one model picks its best epoch on
    "val_share": 20.0,                 # per cent of the pictures, as whole recordings, kept back from each model's training for that (and for the good validation set)
    "stop_growth": 1.0,                # per cent: the rounds stop when fewer than this share of the good pictures changed
    "seed": 1,  # the seed for the random choices
    "size": "k",                       # Speck
    "epochs": 50,  # how many times one model goes over its training pictures
    "batch": 8,  # pictures per training step
    "imgsz": 320,  # the picture size setting for the network
    "lr": 0.002,  # learning rate
    "weight_decay": "aggressive",  # soft, moderate or aggressive
    "bins": 64,  # how many bins the network answers with
    "softness": 10,  # softness of the bins, in per cent
    "weights": True,  # use the training weights (on or off)
    "cores": 0,  # processor cores to use
    "every": 1,                        # use one picture in this many (1 = all of them; a trial run uses a few)
    "export": True,                    # write the good set as a dataset the Trainer can import
    "python": "",                      # the Python that has PyTorch ("" = look for one)
    "work_dir": "",                    # where the results and the models' working files go ("" = the folders next to this program)
}
# These settings are whole numbers...
INT_KEYS = ("every", "folds", "rounds", "repeats", "train_pictures", "val_pictures", "seed", "epochs", "batch", "imgsz", "bins", "softness", "cores")
# ...and these are decimal numbers.
FLOAT_KEYS = ("max_error", "test_share", "val_share", "stop_growth", "lr")
# The smallest and largest value allowed for each setting.
LIMITS = {"every": (1, 1000), "max_error": (1.0, 500.0), "test_share": (5.0, 50.0), "folds": (2, 20), "rounds": (1, 10), "repeats": (1, 10), "train_pictures": (8, 100000), "val_pictures": (4, 20000),
          "val_share": (5.0, 50.0), "stop_growth": (0.0, 50.0), "epochs": (1, 1000), "batch": (1, 256), "imgsz": (32, 1280), "bins": (8, 512), "softness": (0, 100), "cores": (0, 256),
          "lr": (1e-6, 1.0)}


def clean_settings(s=None):
    """DEFAULTS over what was saved, every number made a number and held to a sensible range; anything unknown is dropped."""
    # Start from the defaults.
    out = dict(DEFAULTS)
    # Go through the saved settings.
    for k, v in (s or {}).items():
        # A name that is not a setting...
        if k not in out:
            # ...is dropped.
            continue
        # Convert the value to the right kind.
        try:
            # Whole numbers are rounded.
            if k in INT_KEYS:
                # (also accepts text such as "5.0")
                v = int(round(float(v)))
            # Decimal numbers.
            elif k in FLOAT_KEYS:
                v = float(v)
            # Yes or no settings.
            elif k in ("weights", "export"):
                v = bool(v)
            # Text settings stay text; anything else is kept as it is.
            else:
                v = str(v) if isinstance(DEFAULTS[k], str) else v
        # A value that cannot be converted...
        except (TypeError, ValueError):
            # ...is dropped.
            continue
        # Hold the value between its smallest and largest.
        if k in LIMITS:
            lo, hi = LIMITS[k]
            # Raise it to the smallest, then cut it down to the largest.
            v = min(max(v, lo), hi)
        # Keep the cleaned value.
        out[k] = v
    # The network size must be one of the known letters...
    if out["size"] not in ("k", "t", "n", "s", "m", "l"):
        # ...otherwise use k (the Speck).
        out["size"] = "k"
    # The weight decay must be one of the three names...
    if out["weight_decay"] not in ("soft", "moderate", "aggressive"):
        # ...otherwise use the default.
        out["weight_decay"] = "aggressive"
    # The cleaned settings.
    return out


# ---------------------------------------------------------------- the dataset, read where it is
# Build one picture's row from its entry in the dataset's index.
def _row(uid, session, index, image, depth, e, present):
    # How many LiDAR dots the picture has (0 if it does not say).
    dots = int(e.get("depth_pixels") or 0)
    # The row: ids, paths, size, dot count, and "ok" (has depth, enough dots and both files present).
    return {"id": uid, "session": session, "index": index, "image": image, "depth": depth, "width": int(e.get("width") or 0), "height": int(e.get("height") or 0), "dots": dots,
            "sharpness": e.get("sharpness"), "time_unix": e.get("time_unix"), "ok": bool(e.get("has_depth", True)) and dots >= MIN_DOTS and bool(present)}


def open_zip(zip_path):
    """The pictures of a dataset zip (the Annotator's "gimble-folder-v2": index.json, images/ and depth/), WITHOUT unpacking it: a picture's path points into the zip (zipsrc) and is
    read when the network needs it.  -> {"kind": "zip", "path", "rows", "text"}"""
    # Use the full path of the zip.
    zip_path = os.path.abspath(zip_path)
    # Open the zip.
    with zipfile.ZipFile(zip_path) as z:
        # The names of all the files inside it.
        names = set(z.namelist())
        # Every dataset zip has an index.json.
        if "index.json" not in names:
            # If it is missing, this is not a dataset zip.
            raise ValueError("This zip has no index.json: it is not a dataset zip made by the Annotator (a folder with index.json, images and depth).")
        # Read the index.
        d = json.loads(z.read("index.json").decode("utf-8"))
    # The list of pictures: under "images" if the index is a dictionary, otherwise the index itself.
    entries = d.get("images") if isinstance(d, dict) else d
    # One row per picture.
    rows = []
    # Each picture's entry.
    for e in entries or []:
        # Its id.
        uid = str(e.get("uid") or "")
        # An entry without an id...
        if not uid:
            # ...is skipped.
            continue
        # Where its picture and depth files should be inside the zip.
        i, dp = f"images/{uid}.jpg", f"depth/{uid}.png"
        # Add its row: recording name, picture number, paths into the zip, and whether both files are there.
        rows.append(_row(uid, str(e.get("set") or e.get("session_id") or e.get("source") or "?"), int(e.get("sample_index") or 0), zipsrc.make_path(zip_path, i),
                         zipsrc.make_path(zip_path, dp), e, i in names and dp in names))
    # Sort the rows and make the summary text.
    return _finish("zip", zip_path, rows)


def open_project(folder):
    """The pictures of an Annotator project folder (.annotator), read in place: the pictures are in images/annotated or images/unannotated, the depth images in depth/, the list in
    manifest.json.  Nothing is copied.  -> {"kind": "project", "path", "rows", "text"}"""
    # Use the full path of the folder.
    folder = os.path.abspath(folder)
    # Read the project's manifest.
    man = read_json(os.path.join(folder, "manifest.json"))
    # There is no usable list of pictures.
    if not isinstance(man, dict) or not isinstance(man.get("images"), dict):
        # So this is not an Annotator project.
        raise ValueError("This folder has no manifest.json of an Annotator project (a .annotator folder).")

    # The file names in a subfolder (none if the folder is missing).
    def listing(*parts):
        # Try to list the folder.
        try:
            # The names found.
            return set(os.listdir(os.path.join(folder, *parts)))
        # The folder is missing or cannot be read.
        except OSError:
            # No names.
            return set()
    # The picture files present, in the annotated and the unannotated folder.
    have_i = {"annotated": listing("images", "annotated"), "unannotated": listing("images", "unannotated")}
    # The depth files present.
    have_d = listing("depth")
    # One row per picture.
    rows = []
    # Each picture in the manifest.
    for key, m in man["images"].items():
        # A picture without depth...
        if not m.get("has_depth"):
            # ...is left out.
            continue
        # Look in the folder that fits the picture's annotated flag first, then in the other one.
        first, other = ("annotated", "unannotated") if m.get("annotated") else ("unannotated", "annotated")
        # Use the first folder if it holds the picture, otherwise the other.
        sub = first if (key + ".jpg") in have_i[first] else other
        # Add its row, with paths in that folder and a check that both files exist.
        rows.append(_row(str(key), str(m.get("session_id") or m.get("source_name") or m.get("set_name") or "?"), int(m.get("sample_index") or 0),
                         os.path.join(folder, "images", sub, key + ".jpg"), os.path.join(folder, "depth", key + ".png"), m, (key + ".jpg") in have_i[sub] and (key + ".png") in have_d))
    # Sort the rows and make the summary text.
    return _finish("project", folder, rows)


def open_dataset(path):
    """A dataset zip or an Annotator project folder -> open_zip / open_project."""
    # A folder is an Annotator project...
    if os.path.isdir(path):
        # ...read in place.
        return open_project(path)
    # A file is a dataset zip.
    if os.path.isfile(path):
        # Read it from the zip.
        return open_zip(path)
    # It is neither.
    raise ValueError(f"{path} is not there")


# Sort the rows and write a one-line summary.
def _finish(kind, path, rows):
    # Order by recording, then picture number, then id.
    rows.sort(key=lambda r: (r["session"], r["index"], r["id"]))
    # How many pictures can be used.
    good = sum(1 for r in rows if r["ok"])
    # How many recordings there are.
    sess = len({r["session"] for r in rows})
    # The summary text, worded for a zip or for a project.
    text = (f"{len(rows):,} pictures in {sess} recordings, read straight out of the zip (nothing is unpacked)" if kind == "zip" else
            f"{len(rows):,} pictures in {sess} recordings, read where they are in the Annotator project (nothing is copied)")
    # Some pictures cannot be used...
    if good != len(rows):
        # ...so say how many.
        text += f"; {len(rows) - good:,} cannot be used (a file is missing, or fewer than {MIN_DOTS} dots)"
    # The kind, the path, the rows and the summary.
    return {"kind": kind, "path": path, "rows": rows, "text": text}


# ---------------------------------------------------------------- splitting
def thin_rows(rows, every):
    """One picture in `every` of each recording (the first, then every `every`-th), whole recordings kept: what a trial run uses.  every = 1 returns the rows as they are."""
    # At least 1.
    every = max(1, int(every))
    # Every picture is wanted...
    if every == 1:
        # ...so give back a copy of the list.
        return list(rows)
    # Pictures counted so far in each recording, and the ones kept.
    seen, out = {}, []
    # Go through the pictures in order.
    for r in rows:
        # How many pictures of this recording came before this one.
        n = seen.get(r["session"], 0)
        # Count this one.
        seen[r["session"]] = n + 1
        # Keep the first picture, then every nth one.
        if n % every == 0:
            # Keep it.
            out.append(r)
    # The kept pictures.
    return out


def sessions_of(rows):
    """{recording: [rows]} in the order of the pictures."""
    # One list per recording.
    out = {}
    # Go through the pictures.
    for r in rows:
        # Add the picture to its recording's list.
        out.setdefault(r["session"], []).append(r)
    # The lists.
    return out


def rng_for(seed, *words):
    """A random generator that depends on the seed and on words (so every choice has its own, and one choice never changes another)."""
    # Mix the seed and the words into one fixed code.
    h = hashlib.sha1((str(int(seed)) + "|" + "|".join(str(w) for w in words)).encode("utf-8")).hexdigest()
    # Seed a generator with the first 12 hex digits of that code.
    return random.Random(int(h[:12], 16))


def pick_sessions(sizes, share, rng, keep_one=True):
    """Whole recordings that add up to about `share` per cent of the pictures: {recording: pictures} -> a sorted list of recordings.  A recording that would overshoot the share by much is
    skipped for a smaller one; at least one is chosen, and (with keep_one) at least one is left."""
    # All the recordings, in a fixed order...
    names = sorted(sizes)
    # ...then shuffled (the same way for the same seed).
    rng.shuffle(names)
    # All the pictures together.
    total = sum(sizes.values())
    # How many pictures to aim for.
    target = total * float(share) / 100.0
    # Pictures picked so far, and the chosen recordings.
    got, out = 0, []
    # Go through the recordings in shuffled order.
    for s in names:
        # Enough pictures already.
        if got >= target:
            # Stop.
            break
        # If this recording would overshoot by too much...
        if out and got + sizes[s] > target * 1.4:
            # ...try a smaller one.
            continue
        # Always leave at least one recording unpicked.
        if keep_one and len(out) >= len(names) - 1:
            # Stop.
            break
        # Pick this recording.
        out.append(s)
        # Count its pictures.
        got += sizes[s]
    # The picked recordings, sorted.
    return sorted(out)


def make_groups(rows, settings):
    """The test group and the folds: {"test": [recordings], "folds": [[recordings]], "sizes": {recording: graded pictures}}.  Counted over the pictures that can be graded ("ok").
    The folds are made by dealing the biggest recordings first to the fold with the fewest pictures, so they come out about the same size."""
    # The cleaned settings.
    s = clean_settings(settings)
    # The number of gradable pictures in each recording.
    sizes = {k: sum(1 for r in v if r["ok"]) for k, v in sessions_of(rows).items()}
    # Drop recordings with none.
    sizes = {k: v for k, v in sizes.items() if v > 0}
    # Too few recordings.
    if len(sizes) < 4:
        # Say what is needed.
        raise ValueError(f"There are only {len(sizes)} recordings with pictures that can be graded: the filter test needs at least 4 (a test group and two folds, each of whole recordings).")
    # Pick the test recordings (the random choice depends on the seed).
    test = pick_sessions(sizes, s["test_share"], rng_for(s["seed"], "test"))
    # All the other recordings.
    rest = sorted(k for k in sizes if k not in test)
    # The number of folds: at least 2, and no more than there are recordings left.
    k = max(2, min(int(s["folds"]), len(rest)))
    # Biggest recordings first; ties are broken by a seeded random number.
    order = sorted(rest, key=lambda n: (-sizes[n], rng_for(s["seed"], "order", n).random()))
    # Empty folds, and the number of pictures in each so far.
    folds, load = [[] for _ in range(k)], [0] * k
    # Deal out the recordings in that order.
    for n in order:
        # The fold with the fewest pictures so far (the lowest number if tied).
        j = min(range(k), key=lambda i: (load[i], i))
        # Put the recording in that fold.
        folds[j].append(n)
        # Count its pictures.
        load[j] += sizes[n]
    # The test group, the folds and the sizes.
    return {"test": test, "folds": [sorted(f) for f in folds], "sizes": sizes}


def even_pick(rows, n, offset=0.0):
    """About `n` pictures spread evenly over `rows` (the order of the pictures, so every recording takes its share); `offset` (0 to 1) moves the choice by a part of a step, so a second
    pick takes other pictures."""
    # A copy of the list.
    rows = list(rows)
    # How many pictures to pick.
    n = int(n)
    # Nothing to pick from, or nothing wanted.
    if n <= 0 or not rows:
        # So give back nothing.
        return []
    # There are not more pictures than wanted...
    if len(rows) <= n:
        # ...so take them all.
        return rows
    # The gap between picks, in pictures.
    step = (len(rows) - 1) / max(1, n - 1) if n > 1 else 0.0
    # The positions picked (shifted by part of a step by offset), each only once.
    idx = sorted({min(len(rows) - 1, int(round(i * step + float(offset) * step * 0.5))) for i in range(n)})
    # The pictures at those positions.
    return [rows[i] for i in idx]


def task_key(spec):
    """A short name for a task that depends on everything that decides its result (the pictures, the settings, the seed), so a task that was done is not done again."""
    # The parts of the task that decide its result.
    body = {k: spec[k] for k in ("kind", "cfg", "range_m", "seed") if k in spec}
    # The picture lists...
    for k in ("train", "val", "score", "sample"):
        # (when the task has them)
        if k in spec:
            # ...are counted only by their pictures' ids.
            body[k] = [r["id"] for r in spec[k]]
    # A 16-character code made from all of that.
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
    # The true distances, held between dmin and the range.
    t = np.clip(np.asarray(true, np.float64), dmin, range_m)
    # The network's answers, held the same way.
    p = np.clip(np.asarray(pred, np.float64), dmin, range_m)
    # The size of the miss divided by the true distance.
    return np.abs(p - t) / t


def pooled_scores(true, pred, range_m, dmin=0.3):
    """The error over all the dots together (what the Trainer's held-out score is), and by distance band: {"n", "median_rel", "within_20", "bands": [{"lo", "hi", "n", "median_rel"}]}."""
    # The true distances.
    true = np.asarray(true, np.float64)
    # The network's answers.
    pred = np.asarray(pred, np.float64)
    # Usable dots: both values real, true distance above zero.
    good = np.isfinite(true) & np.isfinite(pred) & (true > 0)
    # Keep only those.
    true, pred = true[good], pred[good]
    # No usable dots...
    if not len(true):
        # ...so empty results.
        return {"n": 0, "median_rel": None, "within_20": None, "bands": []}
    # The relative error of each dot.
    rel = rel_errors(true, pred, range_m, dmin)
    # The results for each distance band.
    bands = []
    # Each distance band in turn.
    for lo, hi in BANDS:
        # The dots whose true distance is in this band.
        m = (true >= lo) & (true < hi)
        # Save the band's dot count and median error (the last band has no upper end).
        bands.append({"lo": lo, "hi": hi if hi < 1e8 else None, "n": int(m.sum()), "median_rel": float(np.median(rel[m])) if m.any() else None})
    # All dots together: count, median error and the share within 20 percent, then the bands.
    return {"n": int(len(rel)), "median_rel": float(np.median(rel)), "within_20": float(np.mean(rel <= 0.2)), "bands": bands}


def picture_scores(errs, max_error):
    """The numbers of a set of pictures' own errors (fractions): count, median, mean, share at or under the maximum error."""
    # Keep only the real numbers.
    e = np.asarray([x for x in errs if x is not None and np.isfinite(x)], np.float64)
    # There are none...
    if not len(e):
        # ...so empty results.
        return {"n": 0, "median": None, "mean": None, "share_ok": None}
    # Count, median, mean, and the share at or under the maximum error.
    return {"n": int(len(e)), "median": float(np.median(e)), "mean": float(np.mean(e)), "share_ok": float(np.mean(e <= max_error / 100.0))}


def ranks(x):
    """The ranks of the numbers in x (ties get the average rank), for a rank correlation."""
    # The numbers as an array.
    x = np.asarray(x, np.float64)
    # Their positions, smallest number first.
    order = np.argsort(x, kind="mergesort")
    # Room for the ranks.
    r = np.empty(len(x), np.float64)
    # Give each number its place: 0 for the smallest, 1 for the next, and so on.
    r[order] = np.arange(len(x), dtype=np.float64)
    # For each value that appears...
    for v in np.unique(x):
        # ...find where it is.
        m = x == v
        # If it appears more than once...
        if m.sum() > 1:
            # ...they all get the average of their ranks.
            r[m] = r[m].mean()
    # The ranks.
    return r


def rank_correlation(a, b):
    """Spearman's rank correlation of two lists (None when it cannot be told)."""
    # Both lists as arrays.
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    # Use only the pairs where both are real numbers.
    ok = np.isfinite(a) & np.isfinite(b)
    # Too few pairs to tell.
    if ok.sum() < 5:
        # So no answer.
        return None
    # Rank each list.
    ra, rb = ranks(a[ok]), ranks(b[ok])
    # One list is all the same, so there is no correlation to find.
    if ra.std() == 0 or rb.std() == 0:
        # No answer.
        return None
    # The ordinary correlation of the two lists of ranks.
    return float(np.corrcoef(ra, rb)[0, 1])


def band_shares(dists):
    """The share of the pictures (by their median dot distance) in each distance band."""
    # Keep only the real distances.
    d = np.asarray([x for x in dists if x is not None and np.isfinite(x)], np.float64)
    # There are none...
    if not len(d):
        # ...so no shares.
        return [None] * len(BANDS)
    # For each band, the share of distances inside it.
    return [float(np.mean((d >= lo) & (d < hi))) for lo, hi in BANDS]


def band_name(lo, hi):
    # "3 to 6 m" for a band with an upper end; "12 m and more" for the last band.
    return f"{lo:g} to {hi:g} m" if hi and hi < 1e8 else f"{lo:g} m and more"


# ---------------------------------------------------------------- files
def write_json(path, obj):
    # Make the folder if it is missing.
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    # Write to a temporary file first...
    tmp = path + ".part"
    # (open it for writing)
    with open(tmp, "w", encoding="utf-8") as f:
        # Indented so it is easy to read.
        json.dump(obj, f, indent=1)
    # ...then swap it in, so a half-written file never has the real name.
    os.replace(tmp, path)


def read_json(path):
    # Try to read the file.
    try:
        # Open it.
        with open(path, encoding="utf-8") as f:
            # Give back its contents.
            return json.load(f)
    # The file is missing or is not valid JSON...
    except (OSError, ValueError):
        # ...so give back nothing.
        return None


def write_csv(path, header, rows):
    # Make the folder if it is missing.
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    # Open the file for writing.
    with open(path, "w", newline="", encoding="utf-8") as f:
        # A writer for comma-separated rows.
        w = csv.writer(f)
        # The header row...
        w.writerow(header)
        # ...then all the data rows.
        w.writerows(rows)


def hms(seconds):
    """A time as '2 h 05 min', '14 min' or '40 s'."""
    # Whole seconds, never below zero.
    s = int(round(max(0.0, seconds)))
    # An hour or more...
    if s >= 3600:
        # ...hours and minutes.
        return f"{s // 3600} h {(s % 3600) // 60:02d} min"
    # From 90 seconds up...
    if s >= 90:
        # ...whole minutes.
        return f"{round(s / 60)} min"
    # Under 90 seconds: seconds.
    return f"{s} s"
