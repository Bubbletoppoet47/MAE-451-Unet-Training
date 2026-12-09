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
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
for _site in reversed([_x for _x in (os.environ.get("FILTERTEST_SITE") or "").split(os.pathsep) if _x]):     # the PyTorch to use: the one this program downloaded, or OpenPara's, read where it is
    if os.path.isdir(_site) and _site not in sys.path:                                                           # (OpenPara's Python ignores PYTHONPATH, so the program hands the folders over here)
        sys.path.insert(1, _site)
for _p in (os.path.join(HERE, "trainer_code"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import ft_core as fc  # noqa: E402

SCORE_CHUNK = 1500                      # pictures read at a time when scoring
DOT_CAP = 400                           # dots read at most from one picture when scoring


def say(event, **kw):
    kw["event"] = event
    print("FT " + json.dumps(kw), flush=True)


def frame_of(ld, r):
    return ld.Frame(r["id"], r.get("session", ""), int(r.get("index", 0)), r["image"], r["depth"], int(r.get("width", 0)), int(r.get("height", 0)), 0, False)


def picture_errors(col, rows, range_m, dmin):
    """Picture by picture, how far off the network was, from lidar_net.collect_dots: [{"id", "err" (the median relative error over the picture's dots), "dots", "dist" (the median distance of
    its dots, m)}] for the pictures that have at least MIN_DOTS dots.  The same measure as the Trainer's frame_errors, plus the pictures' median distance."""
    out = []
    if not col or not len(col.get("true", ())):
        return out
    true = np.asarray(col["true"], np.float64)
    pred = np.asarray(col["pred"], np.float64)
    frame = np.asarray(col["frame"])
    good = np.isfinite(true) & np.isfinite(pred) & (true > 0)
    rel = fc.rel_errors(true, pred, range_m, dmin)
    order = np.argsort(frame, kind="stable")
    cuts = np.flatnonzero(np.diff(frame[order])) + 1
    for seg in np.split(order, cuts):
        if not len(seg):
            continue
        seg = seg[good[seg]]
        if len(seg) < fc.MIN_DOTS:
            continue
        r = rows[int(frame[seg[0]])]
        out.append({"id": r["id"], "err": float(np.median(rel[seg])), "dots": int(len(seg)), "dist": float(np.median(true[seg]))})
    return out


def job_range(job, ld):
    rows = job["sample"]
    threads = ld.io_threads(job["cfg"].get("cores"))
    t0 = time.time()
    stats = ld.range_stats([frame_of(ld, r) for r in rows], workers=threads)
    rng = float(stats.get("suggested_range") or 30.0)
    say("log", text=f"range from the dots of {len(rows)} pictures: {rng:g} m ({time.time() - t0:.0f} s)")
    return {"range_m": rng, "dots": int(stats.get("dots") or 0), "pictures": int(stats.get("frames") or 0), "seconds": time.time() - t0}


def job_train_score(job, ld, out_dir):
    import torch
    import lidar_net as lnet
    cfg, seed = job["cfg"], int(job["seed"])
    train, val, score = job["train"], job["val"], job["score"]
    if not train:
        raise ValueError("there are no pictures to train on")
    range_m = float(job["range_m"])
    W, H = int(train[0]["width"] or 640), int(train[0]["height"] or 480)
    pw, ph = ld.net_size(W, H, int(cfg["imgsz"]))
    threads = ld.io_threads(cfg.get("cores"))
    workers = ld.loader_workers(cfg.get("cores"))
    stop_file = os.path.join(out_dir, "STOP")

    def stopped():
        return os.path.exists(stop_file)

    t0 = time.time()
    weights = ld.calibrate_weights([frame_of(ld, r) for r in train], pw, ph, range_m, workers=threads) if cfg.get("weights", True) else None
    head = ld.clean_head("bins", int(cfg["bins"]), float(cfg["softness"]) / 100.0)
    tcfg = {"size": cfg["size"], "width": pw, "height": ph, "range_m": range_m, "epochs": int(cfg["epochs"]), "batch": int(cfg["batch"]), "lr": float(cfg["lr"]), "seed": seed,
            "workers": int(workers), "threads": int(threads), "patience": 0, "weights": weights, "head": head, "distortions": None,
            "weight_decay": ld.clean_weight_decay(cfg.get("weight_decay")), "probe": 0}
    state = {"epoch": 0}

    def log(text):
        text = str(text)
        if text.startswith("epoch "):
            try:
                state["epoch"] = int(text.split()[1].split("/")[0])
            except (ValueError, IndexError):
                pass
            say("epoch", epoch=state["epoch"], epochs=int(cfg["epochs"]), text=text[:160])
        else:
            say("log", text=text[:300])

    say("stage", name="train", pictures=len(train), held_out=len(val))
    res = lnet.train(train, val, tcfg, log=log, stop=stopped)
    t1 = time.time()
    if stopped():
        raise InterruptedError("stopped")
    net = lnet.from_state(cfg["size"], range_m, res["state"], head=res["head"])
    device = next(net.parameters()).device
    amp = device.type == "cuda"
    pictures, tr, pr = [], [], []
    say("stage", name="score", pictures=len(score))
    for a in range(0, len(score), SCORE_CHUNK):
        if stopped():
            raise InterruptedError("stopped")
        part = score[a:a + SCORE_CHUNK]
        col = lnet.collect_dots(net, part, pw, ph, range_m, device, batch=16, workers=min(int(workers), 4), amp=amp, cal=None, threads=threads, per_frame_cap=DOT_CAP, seed=seed)
        pictures += picture_errors(col, part, range_m, ld.DMIN)
        tr.append(np.asarray(col["true"], np.float32))
        pr.append(np.asarray(col["pred"], np.float32))
        say("progress", done=min(a + SCORE_CHUNK, len(score)), total=len(score))
    t2 = time.time()
    pooled = fc.pooled_scores(np.concatenate(tr) if tr else [], np.concatenate(pr) if pr else [], range_m, ld.DMIN)
    sc = res.get("scores") or {}
    return {"pictures": pictures, "pooled": pooled, "scored": len(score), "graded": len(pictures), "best_epoch": res["best_epoch"], "epochs": int(cfg["epochs"]),
            "val_median_rel": sc.get("median_rel"), "device": res["device"], "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "", "range_m": range_m,
            "train_seconds": t1 - t0, "score_seconds": t2 - t1, "parameters": res.get("params"), "train_pictures": len(train), "val_pictures": len(val)}


def main(argv):
    if len(argv) < 2:
        print("usage: python ft_worker.py <job.json>")
        return 2
    with open(argv[1], encoding="utf-8") as f:
        job = json.load(f)
    out_dir = job["out"]
    os.makedirs(out_dir, exist_ok=True)
    try:
        import lidar_data as ld
        if job["kind"] == "range":
            result = job_range(job, ld)
        elif job["kind"] == "train_score":
            result = job_train_score(job, ld, out_dir)
        else:
            raise ValueError(f"unknown job {job['kind']!r}")
        result["ok"] = True
        fc.write_json(os.path.join(out_dir, "result.json"), result)
        say("done")
        return 0
    except InterruptedError:
        say("stopped")
        return 3
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()
        fc.write_json(os.path.join(out_dir, "result.json"), {"ok": False, "error": f"{type(e).__name__}: {e}"})
        say("failed", error=f"{type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
