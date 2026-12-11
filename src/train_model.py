"""train_model.py - dataset zip in, distance model (.oplm) out.  No window; the network and its training are the Trainer's own code (src/filter_test/trainer_code, version 0.22.1).

What it trains: an encoder-decoder U-Net that gets the camera picture (and two channels that say where in the picture each pixel is) and answers, for every cell of a coarse grid, the
distance in metres.  It is trained from scratch, only at the pixels where the LiDAR left a dot (a picture is not dense; the dots are the "truth").  The answer is a spread of chances over
64 distance ranges (equal steps of ln distance up to the range), trained against a bell of 10 % around the true distance; the distance it reports is the median of that spread.
Sizes: k = Speck (78,628 parameters), t = Tiny, n = Nano, s = Small, m = Medium, l = Large.  The Filter test uses the Speck.

How the data is split: whole recordings, never pictures of one recording on both sides (20 % of the recordings, at least one, are held out and pick the best epoch).
With --only-good the pictures are the GOOD pictures of a Filter test run (its results folder), on the sides the Filter test gave them (good training / good validation).

    python train_model.py datasets/dataset.zip --out models/speck.oplm [--size k] [--epochs 50] [--only-good RESULTS_FOLDER]
Writes  <out>.oplm  (the model: header.json + weights.pt, see trainer_code/lidar_model.py),  <out>.log.txt,  <out>_history.csv (loss and error after every epoch).
"""
import argparse  # command-line options (--out, --size, --epochs ...)
import csv  # reads pictures.csv of a Filter test run, writes the history file
import json  # reads cameras.json out of the dataset zip
import os  # file paths and folders
import sys  # search path for imports, exit code
import time  # times the training run
import zipfile  # opens the dataset zip without unpacking it

# The folder this file is in, and the Filter test folder next to it.
HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.join(HERE, "filter_test")
# Make the Trainer's code and the Filter test code importable, once each.
for _p in (os.path.join(FT, "trainer_code"), FT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# numpy is imported after the path set-up above (hence the noqa mark).
import numpy as np  # noqa: E402

# Shared Filter test helpers: open the dataset, pick recordings, split pictures.
import ft_core as fc  # noqa: E402
# Turns a dataset row into the "frame" the Trainer's code expects.
import ft_worker as fw  # noqa: E402  (frame_of: a dataset row -> the Trainer's frame)


# Read the per-recording camera settings from the dataset zip.
def read_cameras(zip_path):
    # The zip may have no cameras.json (or not be a zip at all); that is not an error here.
    try:
        # Open the zip and read that one file straight out of it.
        with zipfile.ZipFile(zip_path) as z:
            # Decode the bytes as text, then parse the JSON.
            return json.loads(z.read("cameras.json").decode("utf-8"))
    # Missing file, unreadable file, bad JSON or not a zip: all end up the same way.
    except (KeyError, OSError, ValueError, zipfile.BadZipFile):
        # No camera information; the caller carries on without it.
        return {}


# The Filter test saves which pictures were good; this reads that list back.
def good_sides(results_folder):
    """{picture id: "train" | "val"} for the good pictures of a Filter test run (pictures.csv: columns id, good, good_side)."""
    # pictures.csv sits inside the Filter test's results folder.
    path = os.path.join(results_folder, "pictures.csv")
    # Stop early with a clear message if --only-good points at the wrong folder.
    if not os.path.isfile(path):
        raise ValueError(f"{path} is not there: --only-good takes a results folder of the Filter test (results/<date>_max<error>)")
    out = {}
    # Open the CSV; newline="" is what the csv module wants.
    with open(path, newline="", encoding="utf-8") as f:
        # One row per picture, read as a dictionary keyed by the column names.
        for r in csv.DictReader(f):
            # Keep a picture only if it is marked good (1) and was given a train or val side.
            if str(r.get("good")) == "1" and r.get("good_side") in ("train", "val"):
                # Remember which side (train or val) this picture was given.
                out[r["id"]] = r["good_side"]
    # A results folder with no usable pictures would mean training on nothing.
    if not out:
        raise ValueError(f"{path} has no good pictures with a side (train or val)")
    # {picture id: side}
    return out


# Decide which pictures train the network and which are held out to pick the best epoch.
def split_rows(rows, args):
    """-> (train rows, val rows, text).  Whole recordings on each side."""
    # Case 1: use only the good pictures of a Filter test run, on the sides it gave them.
    if args.only_good:
        # {picture id: "train" or "val"}
        side = good_sides(args.only_good)
        # Training pictures: the good ones the Filter test put on the training side.
        tr = [r for r in rows if side.get(r["id"]) == "train"]
        # Validation (held-out) pictures: the good ones on the validation side.
        va = [r for r in rows if side.get(r["id"]) == "val"]
        # A sentence for the log that says what was chosen.
        text = f"the good pictures of {os.path.basename(os.path.normpath(args.only_good))}: {len(tr)} to train on, {len(va)} to pick the best epoch with"
    # Case 2: use all pictures, but keep whole recordings together on one side.
    else:
        # Group the pictures by the recording they came from.
        by = fc.sessions_of(rows)
        # How many pictures each recording has.
        sizes = {k: len(v) for k, v in by.items()}
        # With one recording there is nothing to hold out, so stop.
        if len(sizes) < 2:
            raise ValueError("There is only one recording: a network needs at least two (one to train on, one held out).")
        # Choose whole recordings to hold out (about --val-share per cent, at least one); the seed makes the choice repeatable.
        held = set(fc.pick_sessions(sizes, args.val_share, fc.rng_for(args.seed, "val")))
        # Training pictures: everything from the recordings that were not held out.
        tr = [r for r in rows if r["session"] not in held]
        # Held-out pictures: everything from the held-out recordings.
        va = [r for r in rows if r["session"] in held]
        # A sentence for the log that says how many pictures each side got and which recordings were held out.
        text = f"all pictures: {len(tr)} to train on ({len(sizes) - len(held)} recordings), {len(va)} held out ({len(held)} whole recordings: {', '.join(sorted(held))})"
    # Either side being empty means the split is useless, so stop and say why.
    if not tr or not va:
        raise ValueError("The split left nothing to train on or nothing held out: " + text)
    # Optional cap on training pictures: keep that many, spread evenly through the list.
    if args.train_pictures and len(tr) > args.train_pictures:
        tr = fc.even_pick(tr, args.train_pictures)
    # Same cap for the held-out pictures (default 400, to keep each epoch's check quick).
    if args.val_pictures and len(va) > args.val_pictures:
        va = fc.even_pick(va, args.val_pictures)
    # The two lists and the log sentence.
    return tr, va, text


# Everything the program does, start to finish; argv is only passed in by tests.
def main(argv=None):
    # The command-line options; the docstring at the top becomes the --help text.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # The one required argument: the dataset zip (or an Annotator project folder).
    ap.add_argument("dataset", help="the dataset zip (make_dataset.py) or an Annotator project folder")
    # Where to write the model (.oplm is added if missing).
    ap.add_argument("--out", default=os.path.join("models", "model.oplm"), help="the model file to write (default: models/model.oplm)")
    # Network size: k = Speck (the smallest), then t, n, s, m, l.
    ap.add_argument("--size", default="k", choices=("k", "t", "n", "s", "m", "l"), help="network size, k = Speck (default)")
    # How many passes over the training pictures.
    ap.add_argument("--epochs", type=int, default=50)
    # Pictures per training step.
    ap.add_argument("--batch", type=int, default=8)
    # Pictures are shrunk to this width before the network sees them.
    ap.add_argument("--width", type=int, default=320, help="the picture is fed at this width (default 320)")
    # Learning rate (how big each weight update is).
    ap.add_argument("--lr", type=float, default=0.002)
    # How strongly weights are pulled toward zero to avoid over-fitting.
    ap.add_argument("--weight-decay", default="aggressive", choices=("soft", "moderate", "aggressive"))
    # The network answers as chances over this many distance ranges.
    ap.add_argument("--bins", type=int, default=64, help="distance ranges the network answers with")
    # Width of the bell drawn around the true distance when making the training target.
    ap.add_argument("--softness", type=float, default=10.0, help="the bell around the true distance, per cent")
    # Switch off the per-cell trust weights (every cell with dots then counts the same).
    ap.add_argument("--no-weights", action="store_true", help="every cell that holds dots pulls the same (default: cells pull as hard as they can be trusted)")
    # Optional cap on training pictures.
    ap.add_argument("--train-pictures", type=int, default=0, help="train on at most this many pictures, spread evenly (default 0 = all)")
    # Optional cap on held-out pictures.
    ap.add_argument("--val-pictures", type=int, default=400, help="hold out at most this many pictures (default 400)")
    # Share of the recordings to hold out.
    ap.add_argument("--val-share", type=float, default=20.0, help="share of the recordings held out, per cent (default 20)")
    # Train only on the good pictures of a Filter test run.
    ap.add_argument("--only-good", metavar="RESULTS", help="train on the good pictures of a Filter test run (its results folder)")
    # Seed for every random choice, so a run can be repeated.
    ap.add_argument("--seed", type=int, default=1)
    # CPU cores for reading pictures (0 = all but two).
    ap.add_argument("--cores", type=int, default=0, help="CPU cores to use for reading pictures (default 0 = all but two)")
    # Read the command line into the object a.
    a = ap.parse_args(argv)

    # The Trainer's code is imported here, not at the top, so --help works without PyTorch loaded.
    import lidar_data as ld
    # The model file format (header + weights).
    import lidar_model as lm
    # The network and its training loop.
    import lidar_net as lnet

    # Start the clock for the total training time.
    t_start = time.time()
    # Full path of the model file, with .oplm added if the user left it off.
    out = os.path.abspath(a.out if a.out.lower().endswith(lm.EXT) else a.out + lm.EXT)
    # Make the output folder if it is not there yet.
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # The log file, next to the model, gets a copy of everything printed.
    logf = open(os.path.splitext(out)[0] + ".log.txt", "w", encoding="utf-8")

    # Print a line on screen and also write it to the log file.
    def log(text):
        # Accept numbers or other objects too.
        text = str(text)
        # flush=True shows each line at once, even when output is piped.
        print(text, flush=True)
        # Same line into the log file.
        logf.write(text + "\n")
        # Written to disk right away, so a crash still leaves the log.
        logf.flush()

    # Read the dataset's index (the list of pictures and their LiDAR dot counts).
    ds = fc.open_dataset(a.dataset)
    # Keep the pictures that are usable (enough LiDAR dots).
    rows = [r for r in ds["rows"] if r["ok"]]
    # Say in the log what was found.
    log(ds["text"])
    # No usable pictures: nothing to train on.
    if not rows:
        # Tell the user why.
        log("There is no picture with enough LiDAR dots (at least 20).")
        # Exit code 2 = stopped for a reason, not a crash.
        return 2
    # Split into training pictures and held-out pictures (see split_rows).
    train, val, text = split_rows(rows, a)
    # Record how the split came out.
    log("training data: " + text)
    # The original picture size, taken from the first training picture.
    W, H = int(train[0]["width"]), int(train[0]["height"])
    # The size the picture is shrunk to for the network (width --width).
    pw, ph = ld.net_size(W, H, a.width)
    # How many threads read pictures and how many loader processes feed the training.
    threads, workers = ld.io_threads(a.cores), ld.loader_workers(a.cores)
    # Look at the LiDAR distances of up to 300 training pictures to see how far the dots reach.
    stats = ld.range_stats([fw.frame_of(ld, r) for r in train[:300]], workers=threads)
    # The farthest distance the network will answer (metres); 30 m if the data gives no suggestion.
    range_m = float(stats.get("suggested_range") or 30.0)
    # Say in the log what range was chosen and from how many pictures.
    log(f"the network answers up to {range_m:g} m (from the dots of {stats.get('frames')} training pictures)")
    # Work out how much each grid cell can be trusted from the training pictures, unless --no-weights.
    weights = ld.calibrate_weights([fw.frame_of(ld, r) for r in train], pw, ph, range_m, workers=threads) if not a.no_weights else None
    # The "head" settings: answer as chances over --bins ranges, with a bell of --softness per cent.
    head = ld.clean_head("bins", a.bins, a.softness / 100.0)
    # All the training settings in one dictionary for the training function.
    cfg = {"size": a.size, "width": pw, "height": ph, "range_m": range_m, "epochs": a.epochs, "batch": a.batch, "lr": a.lr, "seed": a.seed, "workers": int(workers), "threads": int(threads),
           "patience": 0, "weights": weights, "head": head, "distortions": None, "weight_decay": ld.clean_weight_decay(a.weight_decay), "probe": ld.PROBE_FRAMES}
    # Train the network; returns the best weights, the scores and the per-epoch history.
    res = lnet.train([fc.row_for_worker(r) for r in train], [fc.row_for_worker(r) for r in val], cfg, log=log)

    # The scores of the best epoch on the held-out pictures (empty if there are none).
    sc = res["scores"] or {}
    # The cameras of each recording, if the input is a dataset zip.
    cams = read_cameras(a.dataset) if os.path.isfile(a.dataset) else {}
    # Use the camera of the first training picture's recording, or any camera as a fallback.
    cam = cams.get(train[0]["session"]) or next(iter(cams.values()), None)
    # Build the model file's header: sizes, range, camera, scores and how the model was trained.
    header = lm.make_header(a.size, (pw, ph), (W, H), range_m, ld.DMIN, camera=cam, params=res["params"],
                            scores={"dist_median_err": sc.get("median_rel"), "dist_within_20": sc.get("within_20"), "dist_mae_m": sc.get("mae_m")},
                            by_range=sc.get("bins") or [], baseline=[],
                            trained={"program": "train_model.py", "dataset": os.path.basename(a.dataset), "training_pictures": len(train), "held_out_pictures": len(val), "seed": a.seed,
                                     "epochs": a.epochs, "best_epoch": res["best_epoch"], "batch": a.batch, "lr": a.lr, "weight_decay": res.get("weight_decay"), "only_good": a.only_good or None,
                                     "seconds": round(time.time() - t_start, 1), "device": res["device"]},
                            coords=True, head=res["head"])
    # Write the model file: the header and the weights.
    lm.write(out, header, lnet.state_bytes(res["state"]))
    # Also write the loss and error of every epoch to a CSV.
    with open(os.path.splitext(out)[0] + "_history.csv", "w", newline="", encoding="utf-8") as f:
        # The CSV columns.
        keys = ["epoch", "loss", "val_median_rel", "val_within_20", "val_mae_m", "train_median_rel", "train_within_20", "train_mae_m", "seconds"]
        # The CSV writer.
        w = csv.writer(f)
        # Header row.
        w.writerow(keys)
        # One row per epoch.
        for h in res["history"]:
            # A missing number is written as an empty cell.
            w.writerow([("" if h.get(k) is None else h[k]) for k in keys])
    # Median relative distance error on the held-out dots, as a fraction.
    err = sc.get("median_rel")
    # Final summary line: best epoch, its error in per cent, and the total time.
    log(f"best epoch {res['best_epoch']} of {a.epochs}: median error at the held-out dots " + (f"{100 * err:.1f} %" if err is not None else "?") + f"   ({time.time() - t_start:.0f} s)")
    # Say where the model is.
    log(f"model written: {out}")
    # Close the log file.
    logf.close()
    # Exit code 0 = success.
    return 0


# Only run main() when this file is started as a program, not when it is imported.
if __name__ == "__main__":
    # Pass main()'s return value on as the program's exit code.
    sys.exit(main())
