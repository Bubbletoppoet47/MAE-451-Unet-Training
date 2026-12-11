"""lidar_data.py - the LiDAR frames of a project as numbers for the LiDAR network (numpy and Pillow only: no PyTorch, no Qt).

A LiDAR network looks at the picture and nothing else, and says for every pixel how far away it is: a depth heat map.  It learns from the LiDAR dots of the pictures
(a depth PNG in millimetres, 0 where the LiDAR had no return) and is judged at dots it has not seen.  Everything that is about the data and about judging is here, so
the Trainer's job (which needs PyTorch) and the tests (which do not) read the same numbers:

    frames_of(project)            every picture of the project that has a depth image, annotated or not (the network needs no boxes)
    existing_paths / missing_frames / par_iter / io_threads / loader_workers
                                  how the files are looked at, linked and read with many threads (the disk is the limit, not the processor); only the pictures that are CHOSEN are looked at
    allocate_frames(...)          which of them train and which are held out: whole recordings (chosen by a share, pinned by hand), then every Nth picture of each side
    listed_frames(project)        the same frames as the manifest lists them, with no file looked for (the table of recordings and the preview use it)
    split_frames(...)             the earlier way: whole recordings, or blocks of consecutive pictures with a gap beside them (kept for the tests and old runs)
    range_stats / suggest_range   how far the dots are (a histogram), and the maximum range the network is asked for: a dot at or beyond it counts as "range or more"
    dots_to_grid                  the dots of a picture as a target at the network's size: ln distance per cell (the median of the dots in it), where there is one
    calibrate_weights / weights_to_grid / dot_levels / trust_scores
                                  how far each cell of the target can be trusted (how many dots it holds and how well they agree), the weight it pulls with in training, and the error by trust
    score_dots / bins_for         the error at dots by distance range: median relative error, share within 10 % and 20 %, mean error in metres
    baseline_eval                 the plain interpolation baseline: hide some dots, fill them in from the others (nearest dot, or the 4 nearest weighted), at several shares kept
    camera_of                     the camera of the recordings (size and matrix from each session's meta.json) and whether they agree

The relative error is |predicted - labelled| / labelled, the one the Trainer's distance models are scored with (eval_harness); both numbers are held to the range first
(a labelled 45 m with a range of 30 m is 30 m, and a prediction of 30 m for it is right).  Distances are metres of z-depth along the optical axis, as the depth PNG has them.
"""
import itertools  # slices iterators (used by par_iter)
import math  # logs, ceilings and the error function
import os  # file paths and folder listings
import zlib  # crc32: turns a frame's name into a repeatable number
from collections import deque, namedtuple  # a queue for waiting jobs, and the Frame type
from concurrent.futures import ThreadPoolExecutor  # runs a function on several threads

import numpy as np  # numpy: arrays

DMIN = 0.3                                   # nearest distance (m) the network answers; a dot closer than this is held at it
RANGE_MIN, RANGE_MAX = 5.0, 200.0            # the maximum range may be chosen between these (m)
RANGE_PERCENTILE = 99.0                      # the suggested range is this share of all dots, rounded up to 5 m
BIN_EDGES = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0)    # the ranges errors are reported for; the last one before the range ends at it, and "range or more" follows
HIST_EDGES = tuple(float(e) for e in list(range(0, 20)) + list(range(20, 60, 5)) + list(range(60, 201, 20)))   # 1 m bins up to 20 m, 5 m up to 60 m, 20 m up to 200 m
KEEP_SHARES = (1.0, 0.1, 0.01)               # the baseline is given this share of the dots that stay visible (all of them, one in ten, one in a hundred)
TEST_SHARE = 0.2                             # the share of the dots of a held-out picture that are hidden and asked for
BLOCK, GAP = 100, 10                         # consecutive pictures in a block, and the pictures taken out of the training side beside a held-out block
ONECYCLE_PCT = 0.15                          # the share of a LiDAR run in which the learning rate rises to its largest value (it then falls to nearly nothing)
WEIGHT_FLOOR = 0.2                           # the least a cell that holds a dot pulls on the training (a cell that is trusted fully pulls 1)
COUNT_PERCENTILE = 75.0                      # the dots per cell that count as "well supported": this percentile of the cells that hold dots (never fewer than 2)
SPREAD_PERCENTILES = (50.0, 95.0)            # of the cells with two dots or more: the spread at which trust starts to fall, and the spread at which it is down to the floor
TRUST_EDGES = (1.0 / 3.0, 2.0 / 3.0)         # the trust (0 to 1) of a cell is "low" below the first, "high" from the second, "middle" between
TRUST_NAMES = ("low", "middle", "high")
LIST_RATIO = 4                               # a folder is listed once (instead of one lookup per file) when the files wanted from it are at least 1 in LIST_RATIO of the pictures
WEIGHT_DECAY = {"soft": 1e-4, "moderate": 1e-2, "aggressive": 5e-2}      # the levels of the weight decay setting: the number AdamW takes (each step every weight is shrunk by the learning rate times it)
WEIGHT_DECAY_DEFAULT = "soft"                # what every run made before the setting existed used (1e-4), so a project saved earlier trains the same way


def clean_weight_decay(level):
    """The level the setting means: one of WEIGHT_DECAY's names (in any case, spaces ignored); anything else (missing, empty, a name that is not a level, a number) is "soft",
    what every run has always used."""
    # Tidy the text: lower case, no spaces round it. Anything that is not text becomes empty.
    s = str(level).strip().lower() if isinstance(level, str) else ""
    # A known level name is kept; anything else gets the default.
    return s if s in WEIGHT_DECAY else WEIGHT_DECAY_DEFAULT


def stop_counts_from(epochs):
    """The first epoch (1 is the first) whose lack of a better score counts towards stopping early: the one by which the learning rate has fallen to half of its largest value,
    the half-way point of the fall (15 % + 85 % / 2 of the run, so epoch 58 of 100).  Before that the score may go flat without it meaning anything."""
    # The half-way epoch of the fall, rounded up (the round() first stops float noise from pushing it up by one).
    return max(1, math.ceil(round((ONECYCLE_PCT + (1 - ONECYCLE_PCT) / 2) * int(epochs), 6)))


def early_stop_step(since, improved, epoch, epochs, patience):
    """One epoch of the stop-early rule of the LiDAR network -> (epochs without a better score that count, stop now?).
    A better score sets the count to 0; an epoch without one adds to it only from stop_counts_from(epochs) on, because the score of a one-cycle run often sits flat while the learning
    rate is high and only drops as it falls, so a flat stretch there must not end the run.  patience 0 never stops."""
    # A better score resets the count.
    if improved:
        # The count goes back to 0 and the run goes on.
        return 0, False
    # Only epochs from the half-way point of the fall count.
    if int(epoch) >= stop_counts_from(epochs):
        # One more epoch without a better score.
        since += 1
    # Stop once the count reaches the patience (a patience of 0 never stops).
    return since, bool(patience) and since >= int(patience)

# One picture of a recording: its id, recording name, number in the recording, picture path, depth path, size, quarter turns and whether it is annotated.
Frame = namedtuple("Frame", "id session index image depth width height turns annotated")


# ---------------------------------------------------------------- many threads
def cores_of(value=0):
    """The number of cores the person asked for (0 = automatic, anything else a whole number from 1 up)."""
    try:
        # A whole number from 0 to 64 (nothing, or 0, gives 0).
        return max(0, min(64, int(round(float(value or 0)))))
    except (TypeError, ValueError):
        # Not a number: automatic.
        return 0


def io_threads(cores=0):
    """Threads for looking at, linking and reading files.  Waiting for the disk is not work for a core, so many threads help: the cores asked for, else most of this computer's (4 to 16)."""
    # The cores asked for (0 means automatic).
    n = cores_of(cores)
    # The number asked for, else most of this computer's cores, but never fewer than 4 or more than 16.
    return n if n else max(4, min(16, os.cpu_count() or 1))


def loader_workers(cores=0):
    """Processes that load and change the pictures while the network trains (this IS work for a core, and the training itself needs one and the system a few): the cores asked for, else
    4 on a small computer and more as it has more cores, up to 12 (16 cores: 12)."""
    # The cores asked for (0 means automatic).
    n = cores_of(cores)
    # A number was asked for: use it, up to 32.
    if n:
        return min(n, 32)
    # This computer's core count (1 if it cannot be told).
    c = os.cpu_count() or 1
    # The cores minus 4, at most 12; at least 4 (or every core when there are fewer than 4).
    return max(min(4, c), min(12, c - 4))


def par_iter(fn, items, workers=1):
    """fn(item) for each item IN THE ORDER of the items, with `workers` threads working a few items ahead (a generator: the first result comes as soon as it is made, and the results that
    wait are never more than 3 per thread).  workers 1 is a plain loop.  An exception in fn comes out where that item's result is wanted."""
    # A list, so the items can be counted and stepped through.
    items = list(items)
    # One worker, or nothing to share out: a plain loop.
    if workers <= 1 or len(items) < 2:
        for x in items:
            # Each result is made when it is asked for.
            yield fn(x)
        # Stop here; the threaded part below is not needed.
        return
    # No more threads than items.
    n = min(int(workers), len(items))
    # Start n threads; they are stopped at the end of this block.
    with ThreadPoolExecutor(max_workers=n) as ex:
        # The items that have not been handed to a thread yet.
        todo = iter(items)
        # Start the first 3 jobs per thread; this queue holds the jobs in the order of the items.
        wait = deque(ex.submit(fn, x) for x in itertools.islice(todo, n * 3))
        # Until every job has been handed back.
        while wait:
            # The oldest job's result (waits if it is not done; an error in fn is raised here).
            res = wait.popleft().result()
            # Take the next item, if there is one...
            for x in itertools.islice(todo, 1):
                # ...and start its job at the back of the queue.
                wait.append(ex.submit(fn, x))
            # Hand back the result, in order.
            yield res


def existing_paths(paths, workers=1, universe=None):
    """The set of `paths` that exist.  A folder that most of the pictures are wanted from (`universe` = how many pictures there are; the files wanted are at least 1 in LIST_RATIO of
    them) is listed ONCE and its files are told from the list; any other file is looked up by itself, `workers` at a time."""
    # A list, in case a generator was given.
    paths = list(paths)
    # The wanted paths, grouped by the folder they are in.
    by_dir = {}
    # Group the paths by folder.
    for p in paths:
        by_dir.setdefault(os.path.dirname(p), []).append(p)
    # found: the paths that exist. single: the paths to look up one at a time.
    found, single = set(), []
    # The folders to list once: folder -> its wanted paths.
    listed = {}
    # Decide, folder by folder, how to check its files.
    for d, ps in by_dir.items():
        # Many of the pictures are wanted from this folder: listing it once is cheaper.
        if universe and len(ps) * LIST_RATIO >= int(universe):
            listed[d] = ps
        else:
            # Few are wanted: look each file up by itself.
            single += ps

    # The set of file names in folder d.
    def names(d):
        try:
            # Read the folder's list once.
            with os.scandir(d) as it:
                # The names, in the form the computer treats as equal (normcase).
                return {os.path.normcase(e.name) for e in it}
        except OSError:
            # Folder missing or unreadable: nothing in it.
            return set()
    # List the chosen folders (several at a time) and pair each with its paths.
    for (d, ps), have in zip(listed.items(), par_iter(names, list(listed), min(len(listed), max(1, int(workers))))):
        # Keep the paths whose file name is in the folder's list.
        found.update(p for p in ps if os.path.normcase(os.path.basename(p)) in have)
    # Look up the other files one by one (several at a time) and keep those that exist.
    found.update(p for p, yes in zip(single, par_iter(os.path.exists, single, workers)) if yes)
    # The paths that exist.
    return found


def missing_frames(frames, assign, workers=1, sides=("train", "val")):
    """The ids of the frames on `sides` of the allocation (only those: a frame that is skipped is never looked at) that lack their picture or their depth image."""
    # Only frames that train or are scored are checked.
    chosen = [f for f in frames if assign.get(f.id) in sides]
    # Which of their picture and depth files exist.
    have = existing_paths([p for f in chosen for p in (f.image, f.depth)], workers, universe=len(frames))
    # The ids of the frames that lack either file.
    return [f.id for f in chosen if f.image not in have or f.depth not in have]


# ---------------------------------------------------------------- the frames
def counts_of(data):
    """What the manifest says about the LiDAR frames of the project `data`, without looking at a single file: {"frames": pictures with a depth image, "annotated": of them
    annotated, "recordings": how many recordings they come from}.  (frames_of looks for each file; this is what the window shows until the frames are counted.)"""
    # n counts the frames with a depth image; a counts the annotated ones.
    n = a = 0
    # The recording names seen.
    sess = set()
    # Each picture the manifest lists.
    for m in data.manifest["images"].values():
        # Only those with a depth image.
        if m.get("has_depth"):
            # Count the picture...
            n += 1
            # ...and count it as annotated if it is.
            a += bool(m.get("annotated"))
            # Note its recording (session id, else source name, else empty).
            sess.add(str(m.get("session_id") or m.get("source_name") or ""))
    # The three counts.
    return {"frames": n, "annotated": a, "recordings": len(sess)}


def frames_of(data, workers=1):
    """Every picture of the project `data` (annotator_core.Project) that has a depth image on disk, annotated or not, in the order of (recording, sample number).
    A picture the Annotator turned by a quarter turn is listed with `turns` (the depth image turned with it).  Looks for every picture's files, `workers` at a time (a run does not use
    this: it looks only at the pictures it chooses, see lidar_plan; counts_of is the cheap count)."""
    # Every frame the manifest lists, with the paths its files would have.
    listed = listed_frames(data, paths=True)
    # Which of those files are really there.
    have = existing_paths([p for f in listed for p in (f.image, f.depth)], workers, universe=len(listed))
    # Keep the frames that have both their picture and their depth file.
    return [f for f in listed if f.image in have and f.depth in have]


def sessions_of(frames):
    """{recording: [frames in order]}."""
    out = {}
    for f in frames:
        # Add the frame to its recording's list.
        out.setdefault(f.session, []).append(f)
    return out


def split_frames(frames, mode="blocks", val_share=0.2, block=BLOCK, gap=GAP, seed=0, val_sessions=None):
    """Which frames are held out.  -> ({id: "train" | "val" | "gap"}, info)
    mode "recordings": whole recordings are held out: those in `val_sessions` when given, else recordings chosen by `seed` until `val_share` of the frames is reached.
    mode "blocks": each recording is cut into blocks of `block` consecutive pictures and blocks are chosen by `seed` until `val_share` of the frames is reached; the `gap` pictures
        of the training side next to a held-out block are left out of both (neighbouring pictures are nearly the same picture).
    A single recording cannot be held out whole; asked to, the blocks are used and info["note"] says so.  At least one frame trains and, when there are two or more frames, one is held out."""
    # The frames grouped by recording.
    sess = sessions_of(frames)
    # How many frames in all.
    n = len(frames)
    # What is reported back; more is added below.
    info = {"mode": mode, "val_share": float(val_share), "block": int(block), "gap": int(gap), "seed": int(seed), "note": "", "val_sessions": []}
    # No frames: nothing to assign.
    if n == 0:
        return {}, info
    # Random numbers that are the same for the same seed.
    rng = np.random.default_rng(int(seed))
    # How many frames to hold out: the share (kept between 0 and 90 %), at least 1 when there are two or more frames.
    want = max(1, int(round(n * min(max(float(val_share), 0.0), 0.9)))) if n > 1 else 0
    # The recording names, in a fixed order.
    names = sorted(sess)
    # Whole recordings were asked for, but there is only one.
    if mode == "recordings" and len(names) < 2 and not val_sessions:
        # Say so in the note...
        info["note"] = "there is only one recording, so blocks of it are held out instead"
        # ...and hold out blocks instead.
        mode = "blocks"
    # Start with every frame training.
    assign = {f.id: "train" for f in frames}
    # Hold out whole recordings.
    if mode == "recordings":
        # The recordings named by hand that exist.
        chosen = [s for s in (val_sessions or []) if s in sess]
        # None were named: choose recordings at random.
        if not val_sessions:
            # A random order of the recordings.
            order = list(rng.permutation(len(names)))
            # The frames held out so far.
            count = 0
            for k in order:
                # Stop at the share, or when only one recording would be left to train.
                if count >= want or len(chosen) >= len(names) - 1:
                    break
                # Hold this recording out...
                chosen.append(names[k])
                # ...and add its frames to the count.
                count += len(sess[names[k]])
        if len(chosen) >= len(names):                                   # keep one recording for training
            # Let the last one train after all.
            chosen = chosen[:-1]
            # Say so in the note.
            info["note"] = "every recording was marked for validation; one trains anyway"
        # Mark every frame of a held-out recording as validation.
        for s in chosen:
            for f in sess[s]:
                assign[f.id] = "val"
        # Record which recordings are held out.
        info["val_sessions"] = sorted(chosen)
    else:
        blocks = []                                                      # (session, [frames])
        # The block size, at least 1.
        step = max(1, int(block))
        if n < 5 * step:                                                 # not enough pictures for five blocks: smaller ones, so that both sides exist
            # Smaller blocks: a fifth of all the frames.
            step = max(1, n // 5)
            # Add that to the note, after anything already said.
            info["note"] = (info["note"] + "; " if info["note"] else "") + f"the recordings are short: blocks of {step} pictures instead of {int(block)}"
        # Record the block size that was really used.
        info["block_used"] = step
        # Cut each recording into blocks of `step` consecutive frames.
        for s in names:
            fr = sess[s]
            for a in range(0, len(fr), step):
                # Each block remembers its recording.
                blocks.append((s, fr[a:a + step]))
        # A random order of the blocks.
        order = list(rng.permutation(len(blocks)))
        # taken: the blocks held out. count: the frames held out so far.
        taken, count = set(), 0
        for k in order:
            # Stop at the share, or when only one block would be left.
            if count >= want or len(taken) >= len(blocks) - 1:
                break
            # Hold this block out...
            taken.add(k)
            # ...and add its frames to the count.
            count += len(blocks[k][1])
        # Mark every frame of a held-out block as validation.
        for k in taken:
            for f in blocks[k][1]:
                assign[f.id] = "val"
        # The gap size, at least 0.
        g = max(0, int(gap))
        for k in sorted(taken):                                          # the gap: training pictures next to a held-out block, in the same recording
            # This held-out block's recording and frames.
            s, fr = blocks[k]
            # The block before it is in the same recording and is not held out.
            if k > 0 and blocks[k - 1][0] == s and (k - 1) not in taken:
                # That block's frames.
                prev = blocks[k - 1][1]
                # Its last `g` frames (none when the gap is 0).
                for f in prev[max(0, len(prev) - g):] if g else []:
                    # Take them out of training (only if they were training).
                    assign[f.id] = "gap" if assign[f.id] == "train" else assign[f.id]
            # The same for the block after it, if it is in the same recording and is not held out.
            if k + 1 < len(blocks) and blocks[k + 1][0] == s and (k + 1) not in taken:
                # Its first `g` frames.
                for f in blocks[k + 1][1][:g]:
                    # Take them out of training too.
                    assign[f.id] = "gap" if assign[f.id] == "train" else assign[f.id]
        if not any(v == "train" for v in assign.values()):                # a gap must never leave nothing to train on
            # Give the gap frames back to training.
            for f in frames:
                if assign[f.id] == "gap":
                    assign[f.id] = "train"
            # Say so in the note.
            info["note"] = (info["note"] + "; " if info["note"] else "") + "the gap would have left nothing to train on and was dropped"
    # Record which way was really used.
    info["mode_used"] = mode
    # Count the frames on each side.
    for key in ("train", "val", "gap"):
        info[key] = sum(1 for v in assign.values() if v == key)
    return assign, info


def listed_frames(data, paths=False):
    """The LiDAR frames the manifest of the project `data` lists (those flagged as having a depth image), without looking for a single file.  With `paths` each frame has the paths its
    files would have (made from the manifest, nothing looked at); without, the paths are empty.  The table of recordings and the preview of the split use the plain list; a run chooses
    from the list with paths and only then looks at the files it chose."""
    out = []
    # Each picture the manifest lists (i is its id).
    for i, m in data.manifest["images"].items():
        # Only those flagged as having a depth image.
        if m.get("has_depth"):
            # Build the frame from the manifest entry (paths only when asked; empty or 0 where the manifest has nothing).
            out.append(Frame(i, str(m.get("session_id") or m.get("source_name") or ""), int(m.get("sample_index") or 0), data.image_path(i) if paths else "", data.depth_path(i) if paths else "",
                             int(m.get("width") or 0), int(m.get("height") or 0), int(m.get("quarter_turns_cw") or 0), bool(m.get("annotated"))))
    # In order of recording, then number in the recording, then id.
    out.sort(key=lambda f: (f.session, f.index, f.id))
    return out


def recordings_of(frames):
    """One row per recording, by name: {"session", "frames", "annotated"}."""
    out = []
    # Each recording, by name.
    for name, fr in sorted(sessions_of(frames).items()):
        # Its frame count and how many of them are annotated.
        out.append({"session": name, "frames": len(fr), "annotated": sum(1 for f in fr if f.annotated)})
    return out


def stride_of(value):
    """A stride as a whole number from 1 up: 1 uses every picture, 11 every eleventh (ten left out between two used ones).  Nonsense is 1."""
    try:
        # A whole number from 1 to 100000.
        return max(1, min(100000, int(round(float(value)))))
    except (TypeError, ValueError):
        # Not a number: use every picture.
        return 1


def allocate_frames(frames, share=0.2, seed=0, stride_train=1, stride_val=1, pins=None, gap=GAP):
    """Which frames train and which are held out, in two steps.  -> ({id: "train" | "val" | "gap" | "skip"}, info)
    1. WHICH RECORDINGS: whole recordings are held out so that about `share` of the pictures is held out.  `pins` = {recording: "train" | "val"} are decided by hand (anything else,
       "auto" too, is left to the share).  Of the rest the recordings that come closest to the share are taken, by trying many orders from `seed` (the same seed on the same data gives
       the same choice).  At least one recording trains and, with a share asked for, one is held out.  A single recording cannot be held out whole: the last part of it is, with `gap`
       pictures before it left out of both ("gap"), and info["note"] says so.
    2. WHICH PICTURES: of each recording of a side, the 1st, then every stride-th picture (in the order they were recorded) is used; the others are "skip".  A stride of 11 uses one
       picture in eleven.  The two sides have a stride each.  Pictures of the recordings that are held out are never among those that train.
    info: mode_used "recordings" | "blocks" (the single recording), val_sessions, train_sessions, share asked and got (of the pictures before the strides), the strides, the counts
    train / val / gap / skip, and note (in words, empty when there is nothing to say)."""
    # The frames of each recording, in the order they were recorded.
    sess = {k: sorted(v, key=lambda f: (f.index, f.id)) for k, v in sessions_of(frames).items()}
    # The recording names, in a fixed order.
    names = sorted(sess)
    # How many frames in all.
    n = len(frames)
    # The two strides as whole numbers.
    st_t, st_v = stride_of(stride_train), stride_of(stride_val)
    # Keep the share between 0 and 90 %.
    share = min(max(float(share), 0.0), 0.9)
    # What is reported back; the counts are filled in at the end.
    info = {"mode": "recordings", "mode_used": "recordings", "val_share": share, "seed": int(seed), "train_stride": st_t, "val_stride": st_v, "note": "", "val_sessions": [],
            "train_sessions": [], "share_got": 0.0, "train": 0, "val": 0, "gap": 0, "skip": 0, "frames": n, "recordings": len(names)}
    # No frames: nothing to assign.
    if n == 0:
        return {}, info
    # Messages for the window, joined into one text at the end.
    notes = []
    # Keep only the hand-made choices for recordings that exist and say train or val.
    pins = {k: v for k, v in (pins or {}).items() if k in sess and v in ("train", "val")}
    side = {}                                                           # frame id -> "train" | "val" | "gap"
    # A single recording: hold out its last part.
    if len(names) < 2:
        # Its frames.
        fr = sess[names[0]]
        # How many to hold out: the share, at least 1, and never all of them.
        held = min(max(1, int(round(n * share))), n - 1) if n > 1 else 0
        # The gap size, at least 0.
        g = max(0, int(gap))
        # The position of the first held-out frame.
        cut = n - held
        # Label each frame by its position.
        for k, f in enumerate(fr):
            # The last `held` are validation; the `gap` before them are left out (if some training remains before them).
            side[f.id] = "val" if k >= cut else ("gap" if cut - g <= k < cut and cut - g >= 1 else "train")
        # Say it was done the single-recording way.
        info["mode_used"] = "blocks"
        # Something is held out: explain it.
        if held:
            notes.append(f"there is only one recording, so its last {held:,} pictures are held out, with {sum(1 for v in side.values() if v == 'gap')} left out before them")
        # The one recording trains (its first part).
        info["train_sessions"] = list(names)
    else:
        # How many frames to hold out.
        want = int(round(n * share))
        # The number of frames in each recording.
        sizes = {s: len(sess[s]) for s in names}
        # The recordings pinned to validation by hand.
        base_val = [s for s in names if pins.get(s) == "val"]
        # The recordings not pinned: these are left to the share.
        free = [s for s in names if s not in pins]
        # The frames held out by the pins alone.
        base_count = sum(sizes[s] for s in base_val)
        # The best choice so far and how far it is from the wanted count.
        best, best_gap = (list(base_val), base_count), abs(base_count - want)
        # Random numbers that are the same for the same seed.
        rng = np.random.default_rng(int(seed))
        # Still short of the share, with recordings left to choose from: try adding some.
        if free and base_count < want:
            # Try up to 200 random orders.
            for _t in range(200):
                # Each try starts from the pinned recordings.
                val, count = list(base_val), base_count
                # Go through the free recordings in a random order.
                for k in rng.permutation(len(free)):
                    s = free[int(k)]
                    # Add the recording only if that gets closer to the wanted count.
                    if abs(count + sizes[s] - want) < abs(count - want):
                        val.append(s)
                        count += sizes[s]
                # Keep this try if it is closer, or equally close with fewer recordings held out.
                if abs(count - want) < best_gap or (abs(count - want) == best_gap and len(val) < len(best[0])):
                    best, best_gap = (val, count), abs(count - want)
                # An exact match: stop trying.
                if best_gap == 0:
                    break
        # The recordings of the best try.
        val = best[0]
        if not val and want > 0 and free:                               # a share was asked for: something must be held out
            # The smallest free recording (ties go by name).
            small = min(free, key=lambda x: (sizes[x], x))
            val = [small]
            notes.append(f"the smallest recording, {small}, is already more than the {share * 100:g} % asked for")
        if len(val) >= len(names):                                      # one recording must train
            # If some were not pinned to validation, keep only the pinned ones (the free ones are given up first).
            val = [s for s in val if pins.get(s) == "val"] if any(pins.get(s) != "val" for s in val) else val
            # Still every recording.
            if len(val) >= len(names):
                # Let the last one train.
                val = val[:-1]
                notes.append("every recording was marked Validation: the last one trains anyway")
        # The held-out recordings, for quick lookup.
        valset = set(val)
        # Label every frame by the side of its recording.
        for s in names:
            for f in sess[s]:
                side[f.id] = "val" if s in valset else "train"
        # Record which recordings are held out...
        info["val_sessions"] = sorted(valset)
        # ...and which ones train.
        info["train_sessions"] = [s for s in names if s not in valset]
        # The share of the pictures that really is held out.
        got = sum(sizes[s] for s in valset) / n
        info["share_got"] = got
        # More than 5 points away from what was asked: say so.
        if abs(got - share) > 0.05:
            notes.append(f"asked for {share * 100:g} % held out, got {got * 100:.1f} %: the recordings are of different lengths (mark a recording Training or Validation, or change the seed)")
    # Step 2: choose which pictures of each side are used.
    assign = {}
    # Each recording in turn.
    for s in names:
        # How many training and validation pictures have been seen in this recording.
        k_t = k_v = 0
        # Each frame, in the order recorded.
        for f in sess[s]:
            # Its side from step 1.
            kind = side[f.id]
            if kind == "train":
                # The 1st picture, then every stride-th, is used; the others are skipped.
                assign[f.id] = "train" if k_t % st_t == 0 else "skip"
                k_t += 1
            elif kind == "val":
                # The same for the validation side.
                assign[f.id] = "val" if k_v % st_v == 0 else "skip"
                k_v += 1
            else:
                # Gap pictures are left out of both sides.
                assign[f.id] = "gap"
    if not any(v == "train" for v in assign.values()):                  # (cannot happen with a stride of 1 or more and a recording left to train: a first picture always counts)
        # The first training picture...
        first = next(f for f in frames if side[f.id] == "train")
        # ...is always used.
        assign[first.id] = "train"
    # All the notes as one text.
    info["note"] = "; ".join(notes)
    # Count the pictures of each kind.
    for key in ("train", "val", "gap", "skip"):
        info[key] = sum(1 for v in assign.values() if v == key)
    return assign, info


def _every(k):
    # Words for a stride: 1 is every picture, n is one picture in n.
    return "every picture" if int(k) <= 1 else f"one picture in {int(k)}"


def allocation_text(info):
    """The allocation of allocate_frames as words for the window: how many recordings are held out and how much of the pictures that is, what is used of each side, and the note."""
    # Nothing to describe.
    if not info or not info.get("frames"):
        return ""
    # The sentences, joined at the end.
    out = []
    # Whole recordings were held out.
    if info.get("mode_used") == "recordings":
        # How many recordings are held out.
        held = len(info.get("val_sessions") or [])
        # How many of them, and what share of the pictures that is.
        out.append(f"{held} of {info.get('recordings', 0)} recordings held out ({100 * info.get('share_got', 0.0):.1f} % of the pictures).")
    # How many pictures train and score, then the gap and any missing files, if there are some.
    out.append(f"Used: {info.get('train', 0):,} to train on ({_every(info.get('train_stride', 1))}) and {info.get('val', 0):,} to score on ({_every(info.get('val_stride', 1))})"
               + (f"; {info['gap']:,} left out between them" if info.get("gap") else "")
               + (f"; {info['missing']:,} chosen picture{'s' if info['missing'] != 1 else ''} left out because a file is missing" if info.get("missing") else "") + ".")
    # Add the note, with a capital letter and a full stop.
    if info.get("note"):
        out.append(info["note"][0].upper() + info["note"][1:] + ".")
    # All the sentences as one text.
    return " ".join(out)


def recording_now_text(row, info):
    """What the settings make of one recording (a row of Project.lidar_sets), for the table: where it goes and how many of its pictures are used."""
    # The single-recording way.
    if info.get("mode_used") == "blocks":
        return "Trains; the last part is held out"
    # The side this recording is on.
    side = row.get("goes")
    # The stride of that side.
    k = info.get("val_stride", 1) if side == "val" else info.get("train_stride", 1)
    # The pictures used: the recording's samples divided by the stride, rounded up.
    used = -(-int(row.get("samples", 0)) // max(1, int(k)))
    # For example "Training: 1,200 used".
    return ("Validation" if side == "val" else "Training") + f": {used:,} used"


# ---------------------------------------------------------------- the dots
def read_depth_mm(path):
    """(H, W) uint16 millimetres from a depth PNG (0 = no LiDAR return)."""
    # Pillow reads the PNG.
    from PIL import Image
    import zipsrc                                           # (filter test: a path may point into a dataset zip)
    # Open the PNG, from a plain file or from inside a zip.
    with Image.open(zipsrc.opener(path)) as im:
        # The pixels as an array of 16-bit whole numbers (millimetres).
        return np.array(im).astype(np.uint16)


def dots_of(depth_mm):
    """The dots of a depth image: (u, v, z) = column, row (int arrays) and distance in metres (float32)."""
    # The row and column of every pixel that has a LiDAR return.
    v, u = np.nonzero(depth_mm)
    # Column, row and distance in metres.
    return u.astype(np.int32), v.astype(np.int32), depth_mm[v, u].astype(np.float32) / 1000.0


def hist_edges():
    # A fresh list, so the caller can add to it.
    return list(HIST_EDGES)


def range_stats(frames, max_frames=300, max_dots=400000, seed=0, reader=read_depth_mm, workers=1):
    """How far the dots are, from a spread of the frames (at most `max_frames`, evenly spaced; at most `max_dots` dots kept at random).
    -> {"frames", "dots", "dots_per_frame", "edges", "counts", "percentiles": {"50", "90", "95", "99", "99.9", "max"}, "suggested_range"}; counts[k] are the dots from edges[k] up to edges[k+1],
    the last count those beyond the last edge.  No dots: counts of zero and the smallest range."""
    # A list of the frames.
    fr = list(frames)
    # Too many: keep an evenly spaced few.
    if len(fr) > max_frames:
        # Evenly spaced positions, rounded; unique drops repeats.
        pick = np.unique(np.linspace(0, len(fr) - 1, max_frames).round().astype(int))
        fr = [fr[k] for k in pick]
    # Random numbers that are the same for the same seed.
    rng = np.random.default_rng(int(seed))
    # zs: the distances kept. total: every dot seen.
    zs, total = [], 0
    # The most dots to keep from one frame.
    per = max(1, int(max_dots // max(1, len(fr))))
    # The dot distances of one frame (None if it cannot be read).
    def distances(f):
        try:
            return dots_of(reader(f.depth))[2]
        except Exception:
            return None
    for z in par_iter(distances, fr, workers):                           # (read `workers` at a time; the dots are kept at random in the order of the frames, as with one)
        # The frame could not be read: skip it.
        if z is None:
            continue
        # Count every dot.
        total += len(z)
        # Too many dots in this frame: keep a random `per` of them.
        if len(z) > per:
            z = z[rng.choice(len(z), per, replace=False)]
        # Keep this frame's distances.
        zs.append(z)
    # All the kept distances in one array.
    z = np.concatenate(zs) if zs else np.zeros(0, np.float32)
    # The histogram's bin edges.
    edges = hist_edges()
    # Dots per bin; distances beyond the last edge are put in the last bin.
    counts = np.histogram(np.minimum(z, edges[-1] + 1e-3), bins=edges + [edges[-1] + 1e9])[0] if len(z) else np.zeros(len(edges), int)
    # The percentiles of the distances.
    pc = {}
    for key, q in (("50", 50), ("90", 90), ("95", 95), ("99", 99), ("99.9", 99.9)):
        # The distance that share of the dots lie within (0 when there are no dots).
        pc[key] = float(np.percentile(z, q)) if len(z) else 0.0
    # The farthest dot.
    pc["max"] = float(z.max()) if len(z) else 0.0
    # Everything together, with the suggested range.
    return {"frames": len(fr), "dots": int(total), "dots_per_frame": float(total / max(1, len(fr))), "edges": edges, "counts": [int(c) for c in counts],
            "percentiles": pc, "suggested_range": suggest_range(z)}


def suggest_range(z):
    """The maximum range to ask for: the RANGE_PERCENTILE-th percentile of the dot distances, rounded up to a multiple of 5 m, kept between RANGE_MIN and RANGE_MAX."""
    z = np.asarray(z, float)
    # Keep real, positive distances.
    z = z[np.isfinite(z) & (z > 0)]
    # No dots: the smallest range.
    if z.size == 0:
        return float(RANGE_MIN)
    # The chosen percentile, rounded up to a multiple of 5 m.
    r = math.ceil(float(np.percentile(z, RANGE_PERCENTILE)) / 5.0) * 5.0
    # Held between the smallest and largest range allowed.
    return float(min(max(r, RANGE_MIN), RANGE_MAX))


def hist_text(stats, range_m=None):
    """Lines that say what the histogram shows (for the log and the window)."""
    # No dots to describe.
    if not stats or not stats.get("dots"):
        return ["no LiDAR dots found"]
    # The percentiles from range_stats.
    pc = stats["percentiles"]
    # Two lines: how many dots there are, and how far away they are.
    out = [f"{stats['dots']:,} dots in {stats['frames']} frames ({stats['dots_per_frame']:.0f} per frame)",
           f"distance of the dots: half within {pc['50']:.1f} m, 90 % within {pc['90']:.1f} m, 99 % within {pc['99']:.1f} m, the farthest {pc['max']:.1f} m"]
    # The range to describe: the one given, else the suggested one.
    r = float(range_m if range_m is not None else stats["suggested_range"])
    edges, counts = stats["edges"], stats["counts"]
    # The dots in bins that start at or beyond the range.
    far = sum(c for e, c in zip(edges, counts) if e >= r)
    # Say what share of the dots that is.
    out.append(f"maximum range {r:g} m: about {100.0 * far / max(1, sum(counts)):.1f} % of the dots are at or beyond it and count as \"{r:g} m or more\"")
    return out


# ---------------------------------------------------------------- the target at the network's size
def net_size(width, height, wide=320, multiple=16):
    """The network's input size (w, h) for pictures of width x height: `wide` pixels across (rounded to a multiple of 16) and the same shape."""
    # The width: `wide` rounded to a multiple of 16, at least 16.
    w = max(multiple, int(round(wide / multiple)) * multiple)
    # The height: the same shape as the picture, rounded the same way.
    h = max(multiple, int(round(wide * float(height) / max(1.0, float(width)) / multiple)) * multiple)
    return w, h


def cell_of(u, v, W, H, w, h):
    """The cell (column, row) at network size (w, h) that each dot at (u, v) of a W x H picture falls in."""
    # The cell's column: the pixel column scaled down to the network's width, at most the last column.
    cu = np.minimum((np.asarray(u, np.int64) * w) // max(1, W), w - 1)
    # The cell's row, the same way.
    cv = np.minimum((np.asarray(v, np.int64) * h) // max(1, H), h - 1)
    return cu.astype(np.int64), cv.astype(np.int64)


def dots_to_grid(u, v, z, W, H, w, h, range_m, dmin=DMIN):
    """The dots of a W x H picture as a target at size (w, h): (ln_depth (h, w) float32, mask (h, w) bool, far (h, w) bool).
    A cell with dots holds the (lower) median of their distances, held between dmin and range_m; `far` marks the cells whose median is at or beyond the range."""
    # Three flat arrays with one entry per cell: ln distance, has dots, is far.
    ln = np.zeros(h * w, np.float32)
    mask = np.zeros(h * w, bool)
    far = np.zeros(h * w, bool)
    z = np.asarray(z, np.float64)
    # Only when there are dots.
    if z.size:
        # The cell of each dot.
        cu, cv = cell_of(u, v, W, H, w, h)
        # The cell's number in the flat arrays: row * w + column.
        cell = cv * w + cu
        # Sort the dots by cell, then by distance within a cell.
        order = np.lexsort((z, cell))
        # The cells and distances in that order.
        cs, zs = cell[order], z[order]
        # Where each cell's run of dots starts.
        start = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
        # Where each run ends.
        end = np.r_[start[1:], len(cs)]
        # The lower median of each cell's distances.
        med = zs[(start + end - 1) // 2]
        # Store the ln of the median, held between dmin and the range.
        ln[cs[start]] = np.log(np.clip(med, dmin, range_m)).astype(np.float32)
        # Mark the cells that hold dots.
        mask[cs[start]] = True
        # Mark the cells whose median reaches the range.
        far[cs[start]] = med >= range_m
    # Back to rows and columns.
    return ln.reshape(h, w), mask.reshape(h, w), far.reshape(h, w)


def sample_map(m, u, v, W, H):
    """The values of a map (h, w) at the dots (u, v) of a W x H picture (the cell each dot falls in)."""
    # The map's size.
    h, w = m.shape[:2]
    # The cell of each dot.
    cu, cv = cell_of(u, v, W, H, w, h)
    # The map's value in each dot's cell (row first, then column).
    return np.asarray(m)[cv, cu]


# ---------------------------------------------------------------- the weights: how far a cell can be trusted
# A cell that holds one dot is one measurement; a cell whose dots lie close together (a flat surface) is a measurement that agrees with itself; a cell whose nearest and farthest dot are far
# apart sits on an edge (or the LiDAR saw through something), and its median is a guess.  The network is asked for the median of every cell the same way, but the cells it can be sure of should
# pull harder on it.  The trust of a cell is the count gate times the spread modulator (multiplied: a cell must be supported AND agree), never less than the floor, and the weight is the
# trust scaled so that the average weight over the cells with dots is 1.  The two ramps are set from the training frames themselves (percentiles), so they follow the rig and the
# picture size.  The score of a run is never weighted.
def cell_stats(u, v, z, W, H, w, h, range_m, dmin=DMIN):
    """The cells of a W x H picture that hold dots, at network size (w, h): -> (cell, count, spread), one entry per cell, cell ascending.
    cell = row * w + column; count = the dots in it; spread = (farthest dot - nearest dot) / median distance of the cell, the distances held between dmin and range_m first
    (as dots_to_grid holds them), so a cell of dots that are all at or beyond the range has spread 0; a cell of one dot has spread 0."""
    z = np.asarray(z, np.float64)
    # No dots: empty answers.
    if z.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64)
    # Hold the distances as dots_to_grid does.
    z = np.clip(z, dmin, range_m)
    # The cell of each dot.
    cu, cv = cell_of(u, v, W, H, w, h)
    # The cell's number: row * w + column.
    cell = cv * w + cu
    # Sort by cell, then by distance.
    order = np.lexsort((z, cell))
    # The cells and distances in that order.
    cs, zs = cell[order], z[order]
    # Where each cell's run of dots starts.
    start = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    # Where each run ends.
    end = np.r_[start[1:], len(cs)]
    med = zs[(start + end - 1) // 2]                                   # the same (lower) median as dots_to_grid
    # The cell numbers, the dots in each cell, and the spread: (farthest - nearest) / median.
    return cs[start], (end - start).astype(np.int64), (zs[end - 1] - zs[start]) / med


def raw_weights(count, spread, cal):
    """The trust (floor to 1) of cells from their dot counts and spreads, by the calibration `cal` (calibrate_weights): the count gate (count / cal["count_full"], at most 1) times the spread
    modulator (1 up to cal["spread_lo"], a straight fall to 0 at cal["spread_hi"]; 1 everywhere when there is no spread to go by), and never below cal["floor"]."""
    count, spread = np.asarray(count, np.float64), np.asarray(spread, np.float64)
    # The count gate: 1 once a cell has `count_full` dots, less before that.
    gate = np.minimum(count / float(cal["count_full"]), 1.0)
    # The spread limits (None when none was worked out).
    lo, hi = cal.get("spread_lo"), cal.get("spread_hi")
    # The spread modulator: 1 up to lo, a straight fall to 0 at hi; all 1 when there are no limits.
    mod = np.ones_like(gate) if lo is None or hi is None else 1.0 - np.clip((spread - lo) / max(float(hi) - float(lo), 1e-9), 0.0, 1.0)
    # Gate times modulator, never below the floor.
    return np.clip(gate * mod, float(cal["floor"]), 1.0)


def trust_level(raw):
    """0 = low, 1 = middle, 2 = high (TRUST_NAMES) for the trust of cells."""
    # 0, 1 or 2, by where the trust falls against the two edges.
    return np.digitize(np.asarray(raw, np.float64), TRUST_EDGES).astype(np.int64)


def calibrate_weights(frames, w, h, range_m, max_frames=300, reader=read_depth_mm, floor=WEIGHT_FLOOR, workers=1):
    """Sets the ramps of the weights from the training `frames` (at most max_frames, evenly spaced) at network size (w, h).
    -> {"floor", "count_full", "spread_lo", "spread_hi", "scale", "frames", "cells", "levels": [cells low, middle, high], "count_percentile", "spread_percentiles"}
    count_full = the COUNT_PERCENTILE of the dots per cell, at least 2 (a cell with that many dots or more passes the count gate fully); spread_lo and spread_hi = the SPREAD_PERCENTILES of the
    spread of the cells with two dots or more (None when no cell has two); scale = 1 / the average trust, so the average weight over the cells with dots is 1.  No dots: scale 1, nothing counted."""
    fr = list(frames)
    # Too many: keep an evenly spaced few.
    if len(fr) > max_frames:
        fr = [fr[k] for k in np.unique(np.linspace(0, len(fr) - 1, max_frames).round().astype(int))]
    # The dots per cell and the spread of each cell, from every frame.
    counts, spreads = [], []

    # The dots per cell and the spread of one frame's cells (None if it cannot be read).
    def stats(f):
        try:
            # The depth image.
            d = reader(f.depth)
        except Exception:
            return None
        # Its dots.
        u, v, z = dots_of(d)
        # Drop the cell numbers: keep the counts and spreads.
        return cell_stats(u, v, z, d.shape[1], d.shape[0], w, h, range_m)[1:]
    # Work through the frames, several at a time, in order.
    for got in par_iter(stats, fr, workers):
        # Unreadable frame: skip it.
        if got is None:
            continue
        # Keep this frame's dots per cell...
        counts.append(got[0])
        # ...and its spreads.
        spreads.append(got[1])
    # The calibration with its start values (these stay as they are when there are no dots).
    cal = {"floor": float(floor), "count_full": 2, "spread_lo": None, "spread_hi": None, "scale": 1.0, "frames": len(counts), "cells": 0, "levels": [0, 0, 0],
           "count_percentile": COUNT_PERCENTILE, "spread_percentiles": list(SPREAD_PERCENTILES)}
    # All the dot counts in one array.
    n = np.concatenate(counts) if counts else np.zeros(0, np.int64)
    # All the spreads in one array.
    s = np.concatenate(spreads) if spreads else np.zeros(0)
    # No cells with dots: keep the start values.
    if n.size == 0:
        return cal
    # The dots per cell that count as well supported: the chosen percentile, at least 2.
    cal["count_full"] = int(max(2, math.ceil(float(np.percentile(n, COUNT_PERCENTILE)) - 1e-9)))
    # The spreads of cells with two dots or more (one dot has no spread to go by).
    multi = s[n >= 2]
    # Some cells have two or more.
    if multi.size:
        # The two spread percentiles: where trust starts to fall, and where it reaches the floor.
        lo, hi = (float(x) for x in np.percentile(multi, SPREAD_PERCENTILES))
        # Keep hi above lo.
        cal["spread_lo"], cal["spread_hi"] = lo, max(hi, lo + 1e-6)
    # The trust of every cell.
    raw = raw_weights(n, s, cal)
    # Scale so that the average weight is 1.
    cal["scale"] = float(1.0 / raw.mean())
    # How many cells hold dots.
    cal["cells"] = int(n.size)
    # How many cells are low, middle and high trust.
    cal["levels"] = [int(c) for c in np.bincount(trust_level(raw), minlength=3)[:3]]
    return cal


def weights_to_grid(u, v, z, W, H, w, h, range_m, cal):
    """The weight of every cell of a picture's target at size (w, h): (h, w) float32, the trust of the cell times cal["scale"] where the cell holds dots, 0 where it holds none."""
    # Weight 0 everywhere to start with (cells without dots stay 0).
    out = np.zeros(h * w, np.float32)
    # The cells that hold dots, with their counts and spreads.
    cells, n, s = cell_stats(u, v, z, W, H, w, h, range_m)
    if cells.size:
        # Their weight: the trust times the scale.
        out[cells] = (raw_weights(n, s, cal) * float(cal["scale"])).astype(np.float32)
    # Back to rows and columns.
    return out.reshape(h, w)


def dot_levels(u, v, z, W, H, w, h, range_m, cal):
    """The trust level (0 low, 1 middle, 2 high) of the cell each dot of a picture falls in: an int array, one per dot."""
    # No dots.
    if len(z) == 0:
        return np.zeros(0, np.int64)
    # The cells that hold dots, with their counts and spreads.
    cells, n, s = cell_stats(u, v, z, W, H, w, h, range_m)
    # The trust level of each of those cells.
    level = trust_level(raw_weights(n, s, cal))
    # The cell of each dot.
    cu, cv = cell_of(u, v, W, H, w, h)
    # Find each dot's cell in the sorted cell list to get its level.
    return level[np.searchsorted(cells, cv * w + cu)]


def trust_scores(pred, true, levels, range_m):
    """The error at dots split by how far their cell can be trusted: -> [{"name", "n", "share", "median_rel", "within_20", "mae_m"}] for TRUST_NAMES (low, middle, high); share = of all the dots."""
    pred, true, levels = np.asarray(pred, float), np.asarray(true, float), np.asarray(levels, np.int64)
    # Keep dots with real numbers and a positive labelled distance.
    good = np.isfinite(pred) & np.isfinite(true) & (true > 0)
    # How many dots count.
    total = int(good.sum())
    out = []
    # One row per trust level.
    for k, name in enumerate(TRUST_NAMES):
        # The dots of this level.
        sel = good & (levels == k)
        # Score them (without the breakdown by range).
        s = score_dots(pred[sel], true[sel], range_m, edges=())
        # The row: the count, the share of all dots, and the error numbers.
        out.append({"name": name, "n": s["n"], "share": s["n"] / max(1, total), "median_rel": s["median_rel"], "within_20": s["within_20"], "mae_m": s["mae_m"]})
    return out


def trust_text(rows, label=""):
    """Lines for the log: the error at the dots of the well supported cells, then the middle, then the low."""
    out = []
    # The best supported level first.
    for r in reversed(rows):
        # This level has dots.
        if r["n"]:
            out.append(f"{label}{r['name'] + ' trust':<13}{r['n']:>10,} dots ({100 * r['share']:.0f} %): median error {100 * r['median_rel']:.1f} %, {100 * r['within_20']:.0f} % within 20 %, mean {r['mae_m']:.2f} m")
        else:
            # No dots at this level.
            out.append(f"{label}{r['name'] + ' trust':<13}{'no dots':>10}")
    return out


def weights_text(cal):
    """Lines for the log: what the weights are and how many cells of each trust level the training frames have."""
    # No calibration: the weights are off.
    if not cal:
        return ["cell weights are off: every cell that holds a dot pulls equally on the training"]
    # The first line says the weights are on.
    out = ["cell weights are on: a cell with few dots, or dots that disagree, pulls less on the training (the held-out score is not weighted)"]
    # The dots per cell that count as fully trusted.
    full = int(cal["count_full"])
    # Say how the count is used.
    out.append(f"  count: a cell with {full} dots or more is trusted fully, one with fewer in proportion (a cell with one dot: {1.0 / full:.2f})")
    # No cell held two dots.
    if cal.get("spread_lo") is None:
        out.append("  spread: no cell holds two dots, so how well dots agree is not used")
    else:
        # Say where trust starts to fall and where it reaches the floor.
        out.append(f"  spread (farthest dot minus nearest, over the median of the cell): trust starts to fall above {100 * cal['spread_lo']:.1f} % and is down to the floor at {100 * cal['spread_hi']:.1f} %")
    # Say what the floor and the scaling do.
    out.append(f"  floor {cal['floor']:g}: a cell with a dot never pulls less than {cal['floor']:g} of a fully trusted one; the weights are scaled so that their average is 1")
    # Some cells were counted: say how many there are of each level.
    if cal.get("cells"):
        lo, mid, hi = cal["levels"]
        # The total, never 0 because it is a divisor.
        tot = max(1, cal["cells"])
        out.append(f"  the {cal['cells']:,} cells with dots in {cal['frames']} training frame{'s' if cal['frames'] != 1 else ''}: high trust {hi:,} ({100 * hi / tot:.0f} %), middle {mid:,} ({100 * mid / tot:.0f} %), low {lo:,} ({100 * lo / tot:.0f} %)")
    return out


# ---------------------------------------------------------------- the distance ranges: an answer that is a spread of chances (the "bins" head)
# The network's other answer is one number per cell.  This one splits the distance between DMIN and the maximum range into BINS ranges, each the same share wider than the one before
# (equal steps in ln distance, so a range at 1 m is as wide in per cent as one at 20 m), and the network gives every cell a chance for each range.  The answer key is not one range: it is a
# bell of credit around the true distance, so the ranges next to the right one are partly right too.  The distance that is shown is the median of the chances.
BINS_DEFAULT = 64                            # how many distance ranges
SOFT_DEFAULT = 0.10                          # how wide the bell of credit around the true distance is, in ln distance (0.10 is about 10 % of the distance)
BINS_LIMITS = (8, 256)  # the fewest and most ranges allowed
SOFT_LIMITS = (0.01, 0.5)  # the narrowest and widest bell allowed
PROBE_FRAMES = 300                           # the training frames the training error is read at (evenly spaced), the same number the weights are set from

_erf = np.vectorize(math.erf, otypes=[float])  # math.erf made to work on a whole array


def clean_head(head, bins=BINS_DEFAULT, softness=SOFT_DEFAULT):
    """What the setting means: head "bins" -> {"type": "bins", "bins": n, "softness": s} (both held inside their limits), anything else -> None (one number per cell).
    `head` may also be a dict like that (what a model file holds): its own bins and softness are used."""
    # A dict, as a saved model holds it.
    if isinstance(head, dict):
        # Not a bins head.
        if head.get("type") != "bins":
            return None
        # Use the dict's own values, falling back to the arguments.
        bins, softness = head.get("bins", bins), head.get("softness", softness)
    elif head != "bins":
        # Anything else means one number per cell.
        return None
    try:
        # A whole number of ranges and a decimal softness.
        n, s = int(round(float(bins))), float(softness)
    except (TypeError, ValueError):
        # Values that cannot be read: use the defaults.
        n, s = BINS_DEFAULT, SOFT_DEFAULT
    # Both held inside their limits (a softness that is NaN or infinite gets the default).
    return {"type": "bins", "bins": max(BINS_LIMITS[0], min(BINS_LIMITS[1], n)), "softness": max(SOFT_LIMITS[0], min(SOFT_LIMITS[1], s if math.isfinite(s) else SOFT_DEFAULT))}


def bin_edges_ln(lo, hi, bins):
    """The edges of the ranges in ln distance: bins + 1 values from lo to hi, equally spaced."""
    # bins + 1 equally spaced values from lo to hi.
    return lo + (hi - lo) * np.arange(int(bins) + 1) / int(bins)


def bin_edges_m(range_m, bins, dmin=DMIN):
    """The edges of the ranges in metres (the first is dmin, the last the maximum range)."""
    # Equal steps in ln distance are steps of equal percentage in metres.
    return np.exp(bin_edges_ln(math.log(dmin), math.log(range_m), bins))


def soft_target(ln, lo, hi, bins, softness):
    """The answer key for cells whose true distance is `ln` (ln metres, held between lo and hi): (n, bins) chances that add up to 1 along each row.
    The chance of a range is how much of a bell (its spread `softness`, in ln distance, centred on the true distance) lies in the range, with what lies outside lo to hi taken away."""
    # The true distances as a flat list, held between lo and hi.
    v = np.clip(np.asarray(ln, float).reshape(-1), lo, hi)
    # The edges of the ranges in ln distance.
    e = bin_edges_ln(lo, hi, bins)
    # For each distance and each edge: how much of a bell centred on the distance lies below the edge.
    cdf = 0.5 * (1.0 + _erf((e[None, :] - v[:, None]) / (float(softness) * math.sqrt(2.0))))
    # The bell's share inside each range.
    mass = np.diff(cdf, axis=1)
    # Scaled so each row adds up to 1 (what lay outside lo to hi is dropped).
    return mass / np.maximum(mass.sum(1, keepdims=True), 1e-12)


def median_ln(probs, lo, hi):
    """The distance (ln metres) with half of the chances below it: `probs` (..., bins) add up to 1 along the last axis; inside a range the chance is taken as even.  A median that falls in the
    last range ("the maximum range or more") is the maximum range itself, so a cell that is far gets exactly the range, as the one-number answer gives."""
    p = np.asarray(probs, float)
    # The number of ranges.
    n = p.shape[-1]
    # The running total of the chances.
    cdf = np.cumsum(p, axis=-1)
    # The range where the running total first reaches one half.
    k = np.minimum((cdf < 0.5).sum(-1), n - 1)[..., None]
    # The chance in that range.
    pk = np.take_along_axis(p, k, -1)[..., 0]
    # The running total just before that range.
    prev = np.take_along_axis(cdf, k, -1)[..., 0] - pk
    # How far into the range the half-way point is (the chance is taken as even inside a range).
    frac = np.clip((0.5 - prev) / np.maximum(pk, 1e-12), 0.0, 1.0)
    # That point in ln distance.
    ln = lo + (k[..., 0] + frac) * (hi - lo) / n
    # The last range gives exactly the maximum range.
    return np.where(k[..., 0] == n - 1, hi, ln)


def soft_floor(lo, hi, bins, softness):
    """The lowest the cross-entropy of the bins answer can go: the spread of the answer key itself (in nats), for a true distance in the middle of the ranges.  A cell whose key is spread
    over several ranges cannot be answered with a loss of 0, so the loss of this answer is not on the scale of the one-number answer's."""
    # The answer key for a distance in the middle of the ranges.
    t = soft_target([0.5 * (lo + hi)], lo, hi, bins, softness)[0]
    # Drop the zeros (the log of 0 is not defined).
    t = t[t > 0]
    # The entropy of that key: the lowest the cross-entropy can be.
    return float(-(t * np.log(t)).sum())


def bins_text(head, range_m, dmin=DMIN):
    """Lines for the log: what the network answers with."""
    # No bins head: one number per cell.
    if not head:
        return ["the network answers with one number for every cell (the natural log of the distance)"]
    # The number of ranges and the softness.
    n, s = int(head["bins"]), float(head["softness"])
    # The two ends in ln distance.
    lo, hi = math.log(dmin), math.log(range_m)
    # How much wider each range is than the one before it, as a fraction.
    grow = math.exp((hi - lo) / n) - 1.0
    # Three lines: what it answers with, the answer key, and the lowest the loss can go.
    out = [f"the network answers with a spread of chances over {n} distance ranges from {dmin:g} m to {range_m:g} m, each {100 * grow:.1f} % wider than the one before; the distance it shows is the median of the chances",
           f"  the answer key is a bell of credit {100 * s:.0f} % wide around the true distance (the ranges next to the right one are partly right); the loss is the cross-entropy against it,",
           f"  which cannot go below about {soft_floor(lo, hi, n, s):.2f} because the key is itself spread over several ranges: it is not on the scale of the one-number answer's loss"]
    # The bell is narrower than half a range: add a warning.
    if s < 0.5 * (hi - lo) / n:
        out.append(f"  warning: the bell is narrower than half a range ({100 * grow:.1f} % wide): the key is then nearly one range, and the distance shown can only be as exact as a range. "
                   "Use more ranges or a wider bell.")
    return out


def evenly_spaced(items, n):
    """At most n of the items, evenly spaced through the list, in order."""
    # A list, so it can be counted and indexed.
    items = list(items)
    # Nothing to thin out.
    if n <= 0 or len(items) <= n:
        # All of them (or none when n is 0 or less).
        return items if n > 0 else []
    # Evenly spaced positions, rounded; unique drops repeats.
    return [items[k] for k in np.unique(np.linspace(0, len(items) - 1, int(n)).round().astype(int))]


# ---------------------------------------------------------------- the error by range
def bins_for(range_m, edges=BIN_EDGES):
    """[(name, lo, hi)] for a range: the ranges of BIN_EDGES below it, then the one that ends at it, then "range or more" (hi = inf)."""
    # The edges that are below the range.
    lo_list = [e for e in edges if e < range_m]
    # Then the range itself as the last edge.
    bounds = lo_list + [float(range_m)]
    # A name and two ends for each range between neighbouring edges.
    out = [(f"{a:g}-{b:g} m", a, b) for a, b in zip(bounds[:-1], bounds[1:])]
    # The last one: the range or more, with no upper end.
    out.append((f"{range_m:g} m or more", float(range_m), math.inf))
    return out


def _stats(rel, err):
    # No dots: empty numbers.
    if rel.size == 0:
        return {"n": 0, "median_rel": None, "within_10": None, "within_20": None, "mae_m": None}
    # The count, the median error, the share within 10 % and 20 %, and the mean error in metres.
    return {"n": int(rel.size), "median_rel": float(np.median(rel)), "within_10": float((rel <= 0.10 + 1e-9).mean()), "within_20": float((rel <= 0.20 + 1e-9).mean()), "mae_m": float(err.mean())}


def score_dots(pred, true, range_m, edges=BIN_EDGES):
    """How well `pred` (metres) matches `true` at dots.  Both are held between DMIN and range_m before they are compared.
    -> {"range_m", ...all dots: "n", "median_rel", "within_10", "within_20", "mae_m", "bins": [{"name", "lo", "hi", ...the same}]}; the bin of a dot is by its labelled distance."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    # Keep dots with real numbers and a positive labelled distance.
    good = np.isfinite(pred) & np.isfinite(true) & (true > 0)
    # Drop all the others.
    pred, true = pred[good], true[good]
    # Hold the labelled distances between DMIN and the range.
    tc = np.clip(true, DMIN, range_m)
    # Hold the predictions the same way.
    pc = np.clip(pred, DMIN, range_m)
    # The error in metres.
    err = np.abs(pc - tc)
    # The error as a share of the labelled distance.
    rel = err / tc
    out = {"range_m": float(range_m)}
    # The numbers for all dots...
    out.update(_stats(rel, err))
    # ...then one row for each distance range.
    out["bins"] = []
    for name, lo, hi in bins_for(range_m, edges):
        # The dots in this range (by labelled distance).
        sel = (true >= lo) & (true < hi)
        # The row's name and ends (hi is None for "or more").
        row = {"name": name, "lo": float(lo), "hi": None if math.isinf(hi) else float(hi)}
        # Its numbers.
        row.update(_stats(rel[sel], err[sel]))
        out["bins"].append(row)
    return out


def scores_text(sc, label=""):
    """Lines for the log: the error at all dots and in each range."""
    # One line of text for one set of numbers.
    def one(s):
        if not s.get("n"):
            return "no dots"
        return f"{s['n']:,} dots: median error {100 * s['median_rel']:.1f} %, {100 * s['within_20']:.0f} % within 20 %, mean {s['mae_m']:.2f} m"
    # The line for all ranges comes first...
    out = [f"{label}all ranges   " + one(sc)]
    # ...then a line for each range that has dots.
    out += [f"{label}{b['name']:<14}" + one(b) for b in sc.get("bins", []) if b.get("n")]
    return out


# ---------------------------------------------------------------- the baseline: fill in hidden dots from the others
def frame_rng(frame_id, seed):
    # Random numbers seeded by the seed and the frame's id, so the same frame always gets the same ones.
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(str(frame_id).encode("utf-8"))])


def hidden_dots(frame_id, n, seed=0, share=TEST_SHARE):
    """Which of the n dots of a held-out picture are hidden and asked for: a boolean array.  The same for the same picture and seed, so the network and the baseline are asked the same."""
    # Nothing is hidden to start with.
    hide = np.zeros(n, bool)
    # Only pictures with at least 10 dots hide any.
    if n >= 10:
        # How many to hide: the share, at least 1.
        k = max(1, int(round(n * share)))
        # Pick that many dots at random (the same ones for the same picture and seed).
        hide[frame_rng(frame_id, seed).choice(n, k, replace=False)] = True
    return hide


def interpolate_at(ku, kv, kz, qu, qv, k=4, power=2.0, chunk=256, tree=True):
    """The distance at the places (qu, qv) from the known dots (ku, kv, kz): k = 1 the nearest dot, k > 1 the k nearest weighted by 1 / distance^power (in pixels).
    No known dots: NaN.  `tree=False` uses numpy only (the answer is the same)."""
    qu, qv = np.asarray(qu, float), np.asarray(qv, float)
    # No known dots, or nothing asked for.
    if len(kz) == 0 or len(qu) == 0:
        return np.full(len(qu), np.nan)
    kz = np.asarray(kz, float)
    # At least 1, and no more than there are known dots.
    k = int(max(1, min(k, len(kz))))
    # The known dots' places as rows of (u, v).
    pts = np.stack([np.asarray(ku, float), np.asarray(kv, float)], 1)
    # The places asked for, the same way.
    qry = np.stack([qu, qv], 1)
    try:
        # Asked for numpy only: jump to the brute-force way.
        if not tree:
            raise ImportError
        # scipy's fast nearest-neighbour search.
        from scipy.spatial import cKDTree
        # For each place: the pixel distance to, and the number of, its k nearest known dots.
        d, idx = cKDTree(pts).query(qry, k=k)
        # One row per place, even when k is 1.
        d, idx = d.reshape(len(qry), k), idx.reshape(len(qry), k)
    except ImportError:                                            # no scipy (or asked not to): the same answer by brute force
        # Empty answers to fill in.
        d, idx = np.zeros((len(qry), k)), np.zeros((len(qry), k), int)
        # A chunk of places at a time, to keep memory small.
        for a in range(0, len(qry), chunk):
            # The pixel distance from each place in the chunk to every known dot.
            dd = np.hypot(qry[a:a + chunk, None, 0] - pts[None, :, 0], qry[a:a + chunk, None, 1] - pts[None, :, 1])
            # The k nearest of them (not yet in order).
            ii = np.argpartition(dd, k - 1, axis=1)[:, :k]
            # Their distances.
            dk = np.take_along_axis(dd, ii, 1)
            # The order, nearest first.
            o = np.argsort(dk, axis=1)
            # Store them nearest first.
            idx[a:a + chunk], d[a:a + chunk] = np.take_along_axis(ii, o, 1), np.take_along_axis(dk, o, 1)
    # One neighbour: the nearest dot's distance.
    if k == 1:
        return kz[idx[:, 0]]
    # Each neighbour's weight: 1 / pixel distance ^ power (the distance is held to at least 0.5 px so it never divides by 0).
    w = 1.0 / np.maximum(d, 0.5) ** power
    # The weighted average of their distances.
    return (w * kz[idx]).sum(1) / w.sum(1)


def baseline_eval(frames, range_m, keeps=KEEP_SHARES, test_share=TEST_SHARE, seed=0, max_frames=200, reader=read_depth_mm, min_known=3, workers=1):
    """The plain baseline at held-out dots.  In each frame (at most max_frames, evenly spaced) a share of the dots is hidden (hidden_dots); of the others a share `keep` stays visible and
    the hidden dots are filled in from those by the nearest dot and by the 4 nearest (inverse distance).  A baseline that sees all the other dots is a good guess at the best a plain
    method can do with this LiDAR; a network that has no dots at all is compared with it.
    -> {"frames", "hidden_dots", "rows": [{"method", "keep", "known_per_frame", "scores": score_dots(...)}]}"""
    fr = list(frames)
    # Too many: keep an evenly spaced few.
    if len(fr) > max_frames:
        fr = [fr[k] for k in np.unique(np.linspace(0, len(fr) - 1, max_frames).round().astype(int))]
    # The two ways to fill in a hidden dot: the nearest known dot, or the 4 nearest.
    methods = (("nearest dot", 1), ("4 nearest dots", 4))
    # For each method and share kept: the predictions, the true distances and the number of known dots used.
    acc = {(m, kp): [[], [], 0] for m, _k in methods for kp in keeps}
    # The frames used and the dots hidden so far.
    used, hidden = 0, 0
    # The dots of one frame (None if it cannot be read).
    def dots(f):
        try:
            return dots_of(reader(f.depth))
        except Exception:
            return None
    for f, got in zip(fr, par_iter(dots, fr, workers)):                   # (the files are read `workers` at a time; the rest is done one frame after the other, as with one)
        # Unreadable frame: skip it.
        if got is None:
            continue
        u, v, z = got
        # Which dots of this frame are hidden.
        hide = hidden_dots(f.id, len(z), seed, test_share)
        # None are hidden (too few dots): skip the frame.
        if not hide.any():
            continue
        # Count the frame and its hidden dots.
        used += 1
        hidden += int(hide.sum())
        # The dots that stay visible.
        ku, kv, kz = u[~hide], v[~hide], z[~hide]
        # Each share of the visible dots to give the baseline.
        for kp in keeps:
            # How many visible dots there are.
            n = len(kz)
            # Less than all of them.
            if kp < 1.0:
                # Pick that share at random (at least `min_known`); with that few dots or fewer, use them all.
                sel = frame_rng(f.id + "#keep", seed).choice(n, max(min_known, int(round(n * kp))), replace=False) if n > min_known else np.arange(n)
            else:
                # All of them.
                sel = np.arange(n)
            # Too few known dots to go by: skip.
            if len(sel) < min_known:
                continue
            # Fill in the hidden dots with each method.
            for name, k in methods:
                # The predicted distance at each hidden dot.
                pred = interpolate_at(ku[sel], kv[sel], kz[sel], u[hide], v[hide], k=k)
                # The running totals for this method and share.
                a = acc[(name, kp)]
                # Keep the predictions and the true distances.
                a[0].append(pred)
                a[1].append(z[hide])
                # Count the known dots that were given.
                a[2] += len(sel)
    rows = []
    # One row per method and share kept.
    for (name, kp), (p, t, kn) in acc.items():
        # Nothing was predicted: no row.
        if not p:
            continue
        # Score the hidden dots of all the frames together.
        rows.append({"method": name, "keep": float(kp), "known_per_frame": float(kn / max(1, used)), "scores": score_dots(np.concatenate(p), np.concatenate(t), range_m)})
    # The frames used, the dots hidden, the rows and the range.
    return {"frames": used, "hidden_dots": hidden, "rows": rows, "range_m": float(range_m)}


def baseline_text(res):
    """Lines for the log: one per method and share kept, the error at the hidden dots."""
    # The heading line.
    out = [f"plain interpolation at {res['hidden_dots']:,} hidden dots of {res['frames']} held-out frames (the network is not given any dots):"]
    # A line for each row.
    for r in res["rows"]:
        s = r["scores"]
        # Only when the row has dots.
        if s["n"]:
            out.append(f"  {r['method']:<15} given {100 * r['keep']:g} % of the other dots (~{r['known_per_frame']:.0f} per frame): median error {100 * s['median_rel']:.1f} %, {100 * s['within_20']:.0f} % within 20 %, mean {s['mae_m']:.2f} m")
    return out


# ---------------------------------------------------------------- the camera
def camera_of(data, frames, tolerance=0.03, calibration=None):
    """The camera of the recordings of `frames`: -> {"image_size": [W, H], "camera_matrix": 3x3 or None, "sessions": {name: {"image_size", "camera_matrix", "frames", "turned"}}, "consistent": bool, "warnings": [..]}.
    Read from each session's meta.json (what the Gimble wrote).  A network trained from scratch learns one camera: recordings with another picture size, another focal length (more than
    `tolerance` apart) or pictures turned in the Annotator are listed in the warnings.
    `calibration` (lidar_calib.camera_hint: {"id", "name", "model", "size", "K", "sessions": {name: {"action", "why"}}}) says that the depth images of the recordings it lists as "fix" or
    "same" are brought to that one calibration: those recordings have ITS camera matrix (at their picture size), so they no longer differ by how well each was calibrated; a recording it
    could not bring is listed in the warnings with the reason."""
    # reads each recording's meta.json
    import json
    # The frames grouped by recording.
    sess = sessions_of(frames)
    # What is found out about each recording.
    info = {}
    # What the calibration says to do with each recording (nothing when there is no calibration).
    todo = (calibration or {}).get("sessions") or {}
    # Each recording.
    for s, fr in sess.items():
        # Empty unless its meta.json can be read.
        meta = {}
        # Where its meta.json is.
        p = os.path.join(getattr(data, "sessions_dir", ""), s, "meta.json")
        try:
            with open(p, encoding="utf-8") as fh:
                # Read it.
                meta = json.load(fh)
        except (OSError, ValueError):
            # No file, or not valid JSON: no information.
            meta = {}
        # The camera matrix it records.
        K = meta.get("camera_matrix")
        try:
            # A 3 x 3 list of decimals, when it has three rows.
            K = [[float(x) for x in row] for row in K] if K and len(K) == 3 else None
        except (TypeError, ValueError):
            # Not usable: none.
            K = None
        # The picture size [W, H] from meta.json, else from the first frame.
        size = [int(x) for x in meta["image_size"]] if isinstance(meta.get("image_size"), (list, tuple)) and len(meta["image_size"]) == 2 else [fr[0].width, fr[0].height]
        # What the calibration says to do with this recording.
        action = (todo.get(s) or {}).get("action")
        # Its depth images are brought to the calibration, so use the calibration's camera matrix.
        if calibration and action in ("fix", "same"):
            # How much bigger or smaller this picture is than the calibration's.
            sx, sy = size[0] / float(calibration["size"][0]), size[1] / float(calibration["size"][1])
            Kc = calibration["K"]
            # The calibration's matrix scaled to this picture size.
            K = [[Kc[0][0] * sx, 0.0, Kc[0][2] * sx], [0.0, Kc[1][1] * sy, Kc[1][2] * sy], [0.0, 0.0, 1.0]]
        # The size, the matrix, the frame count, the turned pictures, the first frame's size and whether it was calibrated.
        info[s] = {"image_size": size, "camera_matrix": K, "frames": len(fr), "turned": sum(1 for f in fr if f.turns % 4), "picture_size": [fr[0].width, fr[0].height],
                   "calibrated": bool(calibration and action in ("fix", "same"))}
    # Things the person should be told.
    warnings = []
    # The different picture sizes there are.
    sizes = {tuple(v["picture_size"]) for v in info.values()}
    # The size that most of the frames have.
    main = max(sizes, key=lambda z: sum(v["frames"] for v in info.values() if tuple(v["picture_size"]) == z)) if sizes else (0, 0)
    # More than one size: warn.
    if len(sizes) > 1:
        warnings.append("the pictures are not all the same size (" + ", ".join(f"{a}x{b}" for a, b in sorted(sizes)) + "): they are all resized to one shape, which changes how far things look")
    # The pictures turned in the Annotator.
    turned = sum(v["turned"] for v in info.values())
    # Warn that the camera matrix of their recording no longer fits them.
    if turned:
        warnings.append(f"{turned} picture(s) were turned in the Annotator: the camera matrix of their recording no longer fits them")
    # The recordings the calibration could not be applied to.
    for s in sorted(todo):
        if s in info and todo[s].get("action") == "cannot":
            warnings.append(f"recording {s} was not brought to the calibration ({todo[s].get('why') or 'it cannot be'}): its depth images are used as recorded")
    # Each recording's focal length as a share of its picture width.
    fx = [v["camera_matrix"][0][0] / max(1, v["image_size"][0]) for v in info.values() if v["camera_matrix"]]
    # The focal lengths differ by more than the tolerance: warn.
    if len(fx) > 1 and (max(fx) - min(fx)) / max(1e-9, min(fx)) > tolerance:
        warnings.append("the recordings were made with different focal lengths (more than {:.0f} % apart): one network cannot learn both".format(100 * tolerance))
    # The first camera matrix found, if any.
    K0 = next((v["camera_matrix"] for v in info.values() if v["camera_matrix"]), None)
    # The main picture size and matrix, the details of each recording, whether there are no warnings, and which calibration was used.
    return {"image_size": list(main), "camera_matrix": K0, "sessions": info, "consistent": not warnings, "warnings": warnings,
            "calibration": {k: calibration[k] for k in ("id", "name", "model")} if calibration else None}
