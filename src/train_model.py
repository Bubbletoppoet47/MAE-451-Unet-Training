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
import argparse
import csv
import json
import os
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.join(HERE, "filter_test")
for _p in (os.path.join(FT, "trainer_code"), FT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import ft_core as fc  # noqa: E402
import ft_worker as fw  # noqa: E402  (frame_of: a dataset row -> the Trainer's frame)


def read_cameras(zip_path):
    try:
        with zipfile.ZipFile(zip_path) as z:
            return json.loads(z.read("cameras.json").decode("utf-8"))
    except (KeyError, OSError, ValueError, zipfile.BadZipFile):
        return {}


def good_sides(results_folder):
    """{picture id: "train" | "val"} for the good pictures of a Filter test run (pictures.csv: columns id, good, good_side)."""
    path = os.path.join(results_folder, "pictures.csv")
    if not os.path.isfile(path):
        raise ValueError(f"{path} is not there: --only-good takes a results folder of the Filter test (results/<date>_max<error>)")
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if str(r.get("good")) == "1" and r.get("good_side") in ("train", "val"):
                out[r["id"]] = r["good_side"]
    if not out:
        raise ValueError(f"{path} has no good pictures with a side (train or val)")
    return out


def split_rows(rows, args):
    """-> (train rows, val rows, text).  Whole recordings on each side."""
    if args.only_good:
        side = good_sides(args.only_good)
        tr = [r for r in rows if side.get(r["id"]) == "train"]
        va = [r for r in rows if side.get(r["id"]) == "val"]
        text = f"the good pictures of {os.path.basename(os.path.normpath(args.only_good))}: {len(tr)} to train on, {len(va)} to pick the best epoch with"
    else:
        by = fc.sessions_of(rows)
        sizes = {k: len(v) for k, v in by.items()}
        if len(sizes) < 2:
            raise ValueError("There is only one recording: a network needs at least two (one to train on, one held out).")
        held = set(fc.pick_sessions(sizes, args.val_share, fc.rng_for(args.seed, "val")))
        tr = [r for r in rows if r["session"] not in held]
        va = [r for r in rows if r["session"] in held]
        text = f"all pictures: {len(tr)} to train on ({len(sizes) - len(held)} recordings), {len(va)} held out ({len(held)} whole recordings: {', '.join(sorted(held))})"
    if not tr or not va:
        raise ValueError("The split left nothing to train on or nothing held out: " + text)
    if args.train_pictures and len(tr) > args.train_pictures:
        tr = fc.even_pick(tr, args.train_pictures)
    if args.val_pictures and len(va) > args.val_pictures:
        va = fc.even_pick(va, args.val_pictures)
    return tr, va, text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="the dataset zip (make_dataset.py) or an Annotator project folder")
    ap.add_argument("--out", default=os.path.join("models", "model.oplm"), help="the model file to write (default: models/model.oplm)")
    ap.add_argument("--size", default="k", choices=("k", "t", "n", "s", "m", "l"), help="network size, k = Speck (default)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--width", type=int, default=320, help="the picture is fed at this width (default 320)")
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--weight-decay", default="aggressive", choices=("soft", "moderate", "aggressive"))
    ap.add_argument("--bins", type=int, default=64, help="distance ranges the network answers with")
    ap.add_argument("--softness", type=float, default=10.0, help="the bell around the true distance, per cent")
    ap.add_argument("--no-weights", action="store_true", help="every cell that holds dots pulls the same (default: cells pull as hard as they can be trusted)")
    ap.add_argument("--train-pictures", type=int, default=0, help="train on at most this many pictures, spread evenly (default 0 = all)")
    ap.add_argument("--val-pictures", type=int, default=400, help="hold out at most this many pictures (default 400)")
    ap.add_argument("--val-share", type=float, default=20.0, help="share of the recordings held out, per cent (default 20)")
    ap.add_argument("--only-good", metavar="RESULTS", help="train on the good pictures of a Filter test run (its results folder)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cores", type=int, default=0, help="CPU cores to use for reading pictures (default 0 = all but two)")
    a = ap.parse_args(argv)

    import lidar_data as ld
    import lidar_model as lm
    import lidar_net as lnet

    t_start = time.time()
    out = os.path.abspath(a.out if a.out.lower().endswith(lm.EXT) else a.out + lm.EXT)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    logf = open(os.path.splitext(out)[0] + ".log.txt", "w", encoding="utf-8")

    def log(text):
        text = str(text)
        print(text, flush=True)
        logf.write(text + "\n")
        logf.flush()

    ds = fc.open_dataset(a.dataset)
    rows = [r for r in ds["rows"] if r["ok"]]
    log(ds["text"])
    if not rows:
        log("There is no picture with enough LiDAR dots (at least 20).")
        return 2
    train, val, text = split_rows(rows, a)
    log("training data: " + text)
    W, H = int(train[0]["width"]), int(train[0]["height"])
    pw, ph = ld.net_size(W, H, a.width)
    threads, workers = ld.io_threads(a.cores), ld.loader_workers(a.cores)
    stats = ld.range_stats([fw.frame_of(ld, r) for r in train[:300]], workers=threads)
    range_m = float(stats.get("suggested_range") or 30.0)
    log(f"the network answers up to {range_m:g} m (from the dots of {stats.get('frames')} training pictures)")
    weights = ld.calibrate_weights([fw.frame_of(ld, r) for r in train], pw, ph, range_m, workers=threads) if not a.no_weights else None
    head = ld.clean_head("bins", a.bins, a.softness / 100.0)
    cfg = {"size": a.size, "width": pw, "height": ph, "range_m": range_m, "epochs": a.epochs, "batch": a.batch, "lr": a.lr, "seed": a.seed, "workers": int(workers), "threads": int(threads),
           "patience": 0, "weights": weights, "head": head, "distortions": None, "weight_decay": ld.clean_weight_decay(a.weight_decay), "probe": ld.PROBE_FRAMES}
    res = lnet.train([fc.row_for_worker(r) for r in train], [fc.row_for_worker(r) for r in val], cfg, log=log)

    sc = res["scores"] or {}
    cams = read_cameras(a.dataset) if os.path.isfile(a.dataset) else {}
    cam = cams.get(train[0]["session"]) or next(iter(cams.values()), None)
    header = lm.make_header(a.size, (pw, ph), (W, H), range_m, ld.DMIN, camera=cam, params=res["params"],
                            scores={"dist_median_err": sc.get("median_rel"), "dist_within_20": sc.get("within_20"), "dist_mae_m": sc.get("mae_m")},
                            by_range=sc.get("bins") or [], baseline=[],
                            trained={"program": "train_model.py", "dataset": os.path.basename(a.dataset), "training_pictures": len(train), "held_out_pictures": len(val), "seed": a.seed,
                                     "epochs": a.epochs, "best_epoch": res["best_epoch"], "batch": a.batch, "lr": a.lr, "weight_decay": res.get("weight_decay"), "only_good": a.only_good or None,
                                     "seconds": round(time.time() - t_start, 1), "device": res["device"]},
                            coords=True, head=res["head"])
    lm.write(out, header, lnet.state_bytes(res["state"]))
    with open(os.path.splitext(out)[0] + "_history.csv", "w", newline="", encoding="utf-8") as f:
        keys = ["epoch", "loss", "val_median_rel", "val_within_20", "val_mae_m", "train_median_rel", "train_within_20", "train_mae_m", "seconds"]
        w = csv.writer(f)
        w.writerow(keys)
        for h in res["history"]:
            w.writerow([("" if h.get(k) is None else h[k]) for k in keys])
    err = sc.get("median_rel")
    log(f"best epoch {res['best_epoch']} of {a.epochs}: median error at the held-out dots " + (f"{100 * err:.1f} %" if err is not None else "?") + f"   ({time.time() - t_start:.0f} s)")
    log(f"model written: {out}")
    logf.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
