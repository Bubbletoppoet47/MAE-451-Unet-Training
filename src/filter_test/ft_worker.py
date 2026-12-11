"""ft_worker.py - the part of the filter test that needs PyTorch.  It is started by the program (ft_run.py) in the Python that has PyTorch, one job at a time:

    python ft_worker.py <job.json>

A job is one of
    "range"        looks at the dots of some pictures and says how far the networks should answer (the same "from the dots" range the Trainer picks);
    "train_score"  trains a brand new network on the training pictures (the held-out pictures only choose its best epoch), then reads its answer at the dots of EVERY picture of the
                   score list and writes how far off it is on each picture (the median over the picture's dots, the number the Trainer's Correct dots window calls "% off"), and over all
                   the dots together.
The network and its training are the Trainer's own (trainer_code/lidar_net.py is a copy of the Trainer's file), so the numbers are the Trainer's numbers.  The result is written to
<out>/result.json; progress is printed as lines that start with "FT " and hold JSON.  A file named STOP in the <out> folder ends the job early.
"""
import json  # reads the job file, writes the result
import os  # file paths and folders
import sys  # module search path and exit code
import time  # measures how long each stage takes
import traceback  # prints the full error when a job fails

# The folder this file is in.
HERE = os.path.dirname(os.path.abspath(__file__))
for _site in reversed([_x for _x in (os.environ.get("FILTERTEST_SITE") or "").split(os.pathsep) if _x]):     # the PyTorch to use: the one this program downloaded, or OpenPara's, read where it is
    if os.path.isdir(_site) and _site not in sys.path:                                                           # (OpenPara's Python ignores PYTHONPATH, so the program hands the folders over here)
        sys.path.insert(1, _site)
# Also look for modules in trainer_code and in this folder.
for _p in (os.path.join(HERE, "trainer_code"), HERE):
    # Add each folder only once.
    if _p not in sys.path:
        # At the front, so these copies are found first.
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import ft_core as fc  # noqa: E402

SCORE_CHUNK = 1500                      # pictures read at a time when scoring
DOT_CAP = 400                           # dots read at most from one picture when scoring


# Print one progress line for the program to read.
def say(event, **kw):
    # Put the event name in with the other values.
    kw["event"] = event
    # The word FT, then the values as JSON; flushed so the program sees it at once.
    print("FT " + json.dumps(kw), flush=True)


# Turn one row of the job into the Frame record the Trainer's code uses.
def frame_of(ld, r):
    # Fill the record from the row; the last two values are fixed at 0 and False.
    return ld.Frame(r["id"], r.get("session", ""), int(r.get("index", 0)), r["image"], r["depth"], int(r.get("width", 0)), int(r.get("height", 0)), 0, False)


def picture_errors(col, rows, range_m, dmin):
    """Picture by picture, how far off the network was, from lidar_net.collect_dots: [{"id", "err" (the median relative error over the picture's dots), "dots", "dist" (the median distance of
    its dots, m)}] for the pictures that have at least MIN_DOTS dots.  The same measure as the Trainer's frame_errors, plus the pictures' median distance."""
    # The answer: one entry per picture.
    out = []
    # Nothing was read, so there is nothing to score.
    if not col or not len(col.get("true", ())):
        # Give back the empty list.
        return out
    # The real LiDAR distances, as numbers.
    true = np.asarray(col["true"], np.float64)
    # The network's answers at those same dots.
    pred = np.asarray(col["pred"], np.float64)
    # Which picture each dot belongs to (a row number of the job's list).
    frame = np.asarray(col["frame"])
    # A dot counts only if both values are real numbers and the true distance is above zero.
    good = np.isfinite(true) & np.isfinite(pred) & (true > 0)
    # How far off each dot is, relative to its true distance.
    rel = fc.rel_errors(true, pred, range_m, dmin)
    # Sort the dots so each picture's dots sit together.
    order = np.argsort(frame, kind="stable")
    # Find where one picture's dots end and the next picture's begin.
    cuts = np.flatnonzero(np.diff(frame[order])) + 1
    # Go through one picture's dots at a time.
    for seg in np.split(order, cuts):
        # Skip an empty group.
        if not len(seg):
            # Next picture.
            continue
        # Keep only the usable dots.
        seg = seg[good[seg]]
        # Too few dots to judge this picture.
        if len(seg) < fc.MIN_DOTS:
            # Skip it.
            continue
        # The job's row for this picture.
        r = rows[int(frame[seg[0]])]
        # Save its id, its median error, its dot count and the median distance of its dots.
        out.append({"id": r["id"], "err": float(np.median(rel[seg])), "dots": int(len(seg)), "dist": float(np.median(true[seg]))})
    # Give back all the pictures.
    return out


def job_range(job, ld):
    # The sample of pictures to look at.
    rows = job["sample"]
    # How many threads to read pictures with (from the cores setting).
    threads = ld.io_threads(job["cfg"].get("cores"))
    # Start the clock.
    t0 = time.time()
    # Read the dots of those pictures and work out statistics, including a suggested range.
    stats = ld.range_stats([frame_of(ld, r) for r in rows], workers=threads)
    # The suggested range in metres; 30 if none came back.
    rng = float(stats.get("suggested_range") or 30.0)
    # Report the range and how long it took.
    say("log", text=f"range from the dots of {len(rows)} pictures: {rng:g} m ({time.time() - t0:.0f} s)")
    # Send back the range, how many dots and pictures were used, and the time.
    return {"range_m": rng, "dots": int(stats.get("dots") or 0), "pictures": int(stats.get("frames") or 0), "seconds": time.time() - t0}


def job_train_score(job, ld, out_dir):
    # PyTorch, loaded only when this job runs.
    import torch
    # The Trainer's network and training code.
    import lidar_net as lnet
    # The settings and the random seed.
    cfg, seed = job["cfg"], int(job["seed"])
    # The three picture lists: to train on, held out, and to score.
    train, val, score = job["train"], job["val"], job["score"]
    # There are no training pictures.
    if not train:
        # Stop with a clear message.
        raise ValueError("there are no pictures to train on")
    # How far the network should answer, in metres.
    range_m = float(job["range_m"])
    # The picture size, from the first training picture (640 by 480 if it is missing).
    W, H = int(train[0]["width"] or 640), int(train[0]["height"] or 480)
    # The size the network works at.
    pw, ph = ld.net_size(W, H, int(cfg["imgsz"]))
    # Threads for reading pictures.
    threads = ld.io_threads(cfg.get("cores"))
    # Helper processes for loading pictures during training.
    workers = ld.loader_workers(cfg.get("cores"))
    # If a file named STOP appears in the output folder, the job ends early.
    stop_file = os.path.join(out_dir, "STOP")

    # Has the STOP file appeared?
    def stopped():
        # Yes if the file is there.
        return os.path.exists(stop_file)

    # Start the clock.
    t0 = time.time()
    # Work out the training weights from the training pictures (skipped when the weights setting is off).
    weights = ld.calibrate_weights([frame_of(ld, r) for r in train], pw, ph, range_m, workers=threads) if cfg.get("weights", True) else None
    # The output settings: the number of bins, and softness (percent, turned into a fraction).
    head = ld.clean_head("bins", int(cfg["bins"]), float(cfg["softness"]) / 100.0)
    # Everything the training function needs, in one dictionary.
    tcfg = {"size": cfg["size"], "width": pw, "height": ph, "range_m": range_m, "epochs": int(cfg["epochs"]), "batch": int(cfg["batch"]), "lr": float(cfg["lr"]), "seed": seed,
            "workers": int(workers), "threads": int(threads), "patience": 0, "weights": weights, "head": head, "distortions": None,
            "weight_decay": ld.clean_weight_decay(cfg.get("weight_decay")), "probe": 0}
    # The latest epoch number, kept where log() can change it.
    state = {"epoch": 0}

    # Receives the messages the training prints.
    def log(text):
        # Make sure it is text.
        text = str(text)
        # A progress line that starts with the word epoch.
        if text.startswith("epoch "):
            # Try to read the epoch number from it.
            try:
                # It is the second word, the part before the slash.
                state["epoch"] = int(text.split()[1].split("/")[0])
            # If the line is not in that form...
            except (ValueError, IndexError):
                # ...keep the old number.
                pass
            # Report the epoch, the total and the first 160 characters of the line.
            say("epoch", epoch=state["epoch"], epochs=int(cfg["epochs"]), text=text[:160])
        # Any other message...
        else:
            # ...is passed on, cut to 300 characters.
            say("log", text=text[:300])

    # Tell the program that training is starting.
    say("stage", name="train", pictures=len(train), held_out=len(val))
    # Train the network; the STOP file can end it early.
    res = lnet.train(train, val, tcfg, log=log, stop=stopped)
    # Training is over; note the time.
    t1 = time.time()
    # The STOP file appeared during training.
    if stopped():
        # Leave without scoring.
        raise InterruptedError("stopped")
    # Rebuild the network from the trained state that train() returned.
    net = lnet.from_state(cfg["size"], range_m, res["state"], head=res["head"])
    # The device the network sits on (processor or graphics card).
    device = next(net.parameters()).device
    # Use reduced-precision maths only on a CUDA graphics card.
    amp = device.type == "cuda"
    # The per-picture results, and all the true and predicted distances.
    pictures, tr, pr = [], [], []
    # Tell the program that scoring is starting.
    say("stage", name="score", pictures=len(score))
    # Score the pictures one chunk at a time.
    for a in range(0, len(score), SCORE_CHUNK):
        # Check for the STOP file before each chunk.
        if stopped():
            # Leave early.
            raise InterruptedError("stopped")
        # This chunk of pictures.
        part = score[a:a + SCORE_CHUNK]
        # Run the network on the chunk and read its answers at the LiDAR dots (at most DOT_CAP per picture).
        col = lnet.collect_dots(net, part, pw, ph, range_m, device, batch=16, workers=min(int(workers), 4), amp=amp, cal=None, threads=threads, per_frame_cap=DOT_CAP, seed=seed)
        # Add the error of each picture in the chunk.
        pictures += picture_errors(col, part, range_m, ld.DMIN)
        # Keep the true distances...
        tr.append(np.asarray(col["true"], np.float32))
        # ...and the network's answers.
        pr.append(np.asarray(col["pred"], np.float32))
        # Report how many pictures are done.
        say("progress", done=min(a + SCORE_CHUNK, len(score)), total=len(score))
    # Scoring is over; note the time.
    t2 = time.time()
    # The error over all the dots of all the pictures together.
    pooled = fc.pooled_scores(np.concatenate(tr) if tr else [], np.concatenate(pr) if pr else [], range_m, ld.DMIN)
    # The scores of the held-out pictures, if there are any.
    sc = res.get("scores") or {}
    # Send everything back: per-picture errors, pooled errors, counts, best epoch, device, times and sizes.
    return {"pictures": pictures, "pooled": pooled, "scored": len(score), "graded": len(pictures), "best_epoch": res["best_epoch"], "epochs": int(cfg["epochs"]),
            "val_median_rel": sc.get("median_rel"), "device": res["device"], "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "", "range_m": range_m,
            "train_seconds": t1 - t0, "score_seconds": t2 - t1, "parameters": res.get("params"), "train_pictures": len(train), "val_pictures": len(val)}


# Run one job from the command line.
def main(argv):
    # No job file was given.
    if len(argv) < 2:
        # Show how to start it.
        print("usage: python ft_worker.py <job.json>")
        # Exit code 2: wrong use.
        return 2
    # Read the job file.
    with open(argv[1], encoding="utf-8") as f:
        # Its contents.
        job = json.load(f)
    # The folder for the results.
    out_dir = job["out"]
    # Make it if it is not there yet.
    os.makedirs(out_dir, exist_ok=True)
    # Run the job; any error is caught below.
    try:
        # The Trainer's picture-reading code.
        import lidar_data as ld
        # Pick the job from its kind.
        if job["kind"] == "range":
            # Work out the range.
            result = job_range(job, ld)
        elif job["kind"] == "train_score":
            # Train a network and score the pictures.
            result = job_train_score(job, ld, out_dir)
        else:
            # Any other kind is an error.
            raise ValueError(f"unknown job {job['kind']!r}")
        # Mark the result as successful.
        result["ok"] = True
        # Write it to result.json.
        fc.write_json(os.path.join(out_dir, "result.json"), result)
        # Tell the program the job is finished.
        say("done")
        # Exit code 0: success.
        return 0
    # The STOP file ended the job.
    except InterruptedError:
        # Tell the program.
        say("stopped")
        # Exit code 3: stopped.
        return 3
    except BaseException as e:  # noqa: BLE001
        # Print the full error to the log.
        traceback.print_exc()
        # Write the error to result.json so the program can show it.
        fc.write_json(os.path.join(out_dir, "result.json"), {"ok": False, "error": f"{type(e).__name__}: {e}"})
        # Tell the program that the job failed.
        say("failed", error=f"{type(e).__name__}: {e}")
        # Exit code 1: failed.
        return 1


# Only run when started as a program.
if __name__ == "__main__":
    # Pass main()'s code on as the exit code.
    sys.exit(main(sys.argv))
