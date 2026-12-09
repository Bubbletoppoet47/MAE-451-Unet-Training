"""test_model.py - loads a distance model (.oplm) and tests it on pictures, videos, a recording, or a dataset.

What it takes (any number of these, mixed):
    a picture (.jpg .jpeg .png .bmp)            -> the picture beside the model's distance picture
    a folder of pictures                        -> the same for every picture in it
    a video (.mp4 .avi .mov .mkv .m4v)          -> a video with the distance picture beside every frame
    an R&D recording folder (frames.csv + frames/), or a folder of recordings -> their raw camera pictures, the same pictures the data was recorded as (a check that the model sees what training saw)
    a dataset zip (make_dataset.py)             -> SCORED: how far off the model is at the LiDAR dots of every picture (the numbers the Filter test and train_model.py give)
Pictures, videos and recordings have no LiDAR truth with them, so for those it gives the model's answer (nearest, median and farthest distance in the picture) and the picture to look at.
Only the dataset zip gives an error number.

The distance picture: red is near, blue is far, on one fixed scale from 0.3 m to the model's range, so two pictures can be compared by colour.

    python test_model.py models/speck.oplm recordings/made_up_01 some_video.mp4 datasets/dataset.zip --out tests/speck
Writes into --out: *_depth.png (picture | distance picture), *_depth.mp4 (videos), predictions.csv (one line per picture or frame), scores.json and per_picture_errors.csv (dataset zips), summary.txt.
"""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.join(HERE, "filter_test")
for _p in (os.path.join(FT, "trainer_code"), FT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

PICTURES = (".jpg", ".jpeg", ".png", ".bmp")
VIDEOS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def kind_of(path):
    if os.path.isdir(path):
        if os.path.isfile(os.path.join(path, "frames.csv")) and os.path.isdir(os.path.join(path, "frames")):
            return "recording"
        return "folder"
    ext = os.path.splitext(path)[1].lower()
    if ext in PICTURES:
        return "picture"
    if ext in VIDEOS:
        return "video"
    if ext == ".zip":
        return "dataset"
    return "unknown"


def pictures_in(folder):
    return sorted(os.path.join(folder, n) for n in os.listdir(folder) if n.lower().endswith(PICTURES))


def colour_depth(depth_m, lo, hi, size):
    """The model's distance map (metres) as a colour picture of the given size (w, h): red near, blue far, on a fixed scale lo..hi."""
    d = cv2.resize(np.asarray(depth_m, np.float32), size, interpolation=cv2.INTER_LINEAR)
    v = np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    img = cv2.applyColorMap(((1.0 - v) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return img, d


def label(img, text):
    """White text on a dark band across the top of the picture, so it reads on any colour."""
    band = img[:26].copy()
    img[:26] = (band * 0.35).astype(img.dtype)
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def side_by_side(bgr, depth_m, lo, hi, name=""):
    h, w = bgr.shape[:2]
    col, d = colour_depth(depth_m, lo, hi, (w, h))
    left, right = bgr.copy(), col
    label(left, name or "picture")
    label(right, f"distance: red {lo:g} m ... blue {hi:g} m")
    return np.hstack([left, right]), d


def stats_of(d):
    return float(np.min(d)), float(np.median(d)), float(np.max(d))


class Model:
    def __init__(self, path):
        import lidar_net as lnet
        self.lnet = lnet
        self.net, self.header = lnet.load(path)
        self.range_m = float(self.header["range_m"])
        self.dmin = float(self.header["dmin"])

    def predict_bgr(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.lnet.predict(self.net, self.header, rgb)


def test_pictures(model, paths, out, rows, source):
    n = 0
    for p in paths:
        bgr = cv2.imread(p)
        if bgr is None:
            print(f"  cannot read {p}")
            continue
        depth = model.predict_bgr(bgr)
        pic, d = side_by_side(bgr, depth, model.dmin, model.range_m, os.path.basename(p))
        stem = f"{source}_{os.path.splitext(os.path.basename(p))[0]}"
        cv2.imwrite(os.path.join(out, stem + "_depth.png"), pic)
        lo, med, hi = stats_of(d)
        rows.append([source, os.path.basename(p), "", f"{lo:.3f}", f"{med:.3f}", f"{hi:.3f}", stem + "_depth.png"])
        n += 1
    return n


def test_video(model, path, out, rows, every, max_frames):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"  cannot open {path}")
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    stem = os.path.splitext(os.path.basename(path))[0]
    writer, n, k = None, 0, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        k += 1
        if (k - 1) % every:
            continue
        depth = model.predict_bgr(bgr)
        pic, d = side_by_side(bgr, depth, model.dmin, model.range_m, f"{stem} frame {k}")
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(out, stem + "_depth.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / every, (pic.shape[1], pic.shape[0]))
        writer.write(pic)
        lo, med, hi = stats_of(d)
        rows.append([stem, f"frame {k}", f"{(k - 1) / fps:.3f}", f"{lo:.3f}", f"{med:.3f}", f"{hi:.3f}", stem + "_depth.mp4"])
        n += 1
        if max_frames and n >= max_frames:
            break
    cap.release()
    if writer is not None:
        writer.release()
    return n


def test_dataset(model, zip_path, out, max_pictures, seed):
    import ft_core as fc
    import ft_worker as fw
    import lidar_data as ld
    ds = fc.open_dataset(zip_path)
    rows = [r for r in ds["rows"] if r["ok"]]
    if max_pictures and len(rows) > max_pictures:
        rows = fc.even_pick(rows, max_pictures)
    if not rows:
        print("  no picture with enough LiDAR dots in " + zip_path)
        return None
    import torch
    lnet = model.lnet
    device = next(model.net.parameters()).device
    pw, ph = (int(v) for v in model.header["input"])
    work = [fc.row_for_worker(r) for r in rows]
    pictures, tr, pr = [], [], []
    for a in range(0, len(work), 1500):
        part = work[a:a + 1500]
        col = lnet.collect_dots(model.net, part, pw, ph, model.range_m, device, batch=16, workers=0, amp=device.type == "cuda", cal=None, threads=ld.io_threads(0),
                                per_frame_cap=fw.DOT_CAP, seed=seed)
        pictures += fw.picture_errors(col, part, model.range_m, ld.DMIN)
        tr.append(np.asarray(col["true"], np.float32))
        pr.append(np.asarray(col["pred"], np.float32))
    pooled = fc.pooled_scores(np.concatenate(tr), np.concatenate(pr), model.range_m, ld.DMIN)
    by_id = {r["id"]: r for r in rows}
    with open(os.path.join(out, "per_picture_errors.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "recording", "picture", "median_error_percent", "dots", "median_distance_m"])
        for p in pictures:
            r = by_id[p["id"]]
            w.writerow([p["id"], r["session"], r["index"], f"{100 * p['err']:.3f}", p["dots"], f"{p['dist']:.3f}"])
    med_pic = float(np.median([p["err"] for p in pictures])) * 100 if pictures else None
    res = {"dataset": os.path.basename(zip_path), "pictures": len(rows), "pictures_graded": len(pictures), "dots": pooled["n"],
           "median_error_percent_at_dots": None if pooled["median_rel"] is None else 100 * pooled["median_rel"],
           "within_20_percent_share": None if pooled["within_20"] is None else 100 * pooled["within_20"],
           "median_of_picture_errors_percent": med_pic,
           "by_distance_band": [{"from_m": b["lo"], "to_m": b["hi"], "dots": b["n"], "median_error_percent": None if b["median_rel"] is None else 100 * b["median_rel"]} for b in pooled["bands"]]}
    with open(os.path.join(out, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="the model file (.oplm)")
    ap.add_argument("inputs", nargs="+", help="pictures, folders of pictures, videos, R&D recording folders, dataset zips")
    ap.add_argument("--out", default="", help="where the results go (default: tests/<model>_<time>)")
    ap.add_argument("--every", type=int, default=1, help="videos and recordings: use every Nth frame (default 1)")
    ap.add_argument("--max-frames", type=int, default=0, help="videos and recordings: stop after this many frames each (default 0 = all)")
    ap.add_argument("--max-pictures", type=int, default=0, help="dataset zips: score at most this many pictures, spread evenly (default 0 = all)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    if not os.path.isfile(a.model):
        print(f"{a.model} is not a file")
        return 2
    import lidar_model as lm
    if lm.read_header(a.model) is None:
        print(f"{a.model} is not a distance model file (.oplm)")
        return 2
    out = a.out or os.path.join("tests", os.path.splitext(os.path.basename(a.model))[0] + "_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    model = Model(a.model)
    summary = [lm.describe(model.header), "camera it was trained on: " + lm.camera_text(model.header)]
    print(summary[0])
    rows, scored = [], []
    items = []
    for item in a.inputs:                                       # a folder that holds recordings (like recordings/) stands for each of them
        subs = sorted(os.path.join(item, n) for n in os.listdir(item)) if os.path.isdir(item) and kind_of(item) == "folder" else []
        subs = [x for x in subs if kind_of(x) == "recording"]
        items += subs or [item]
    for item in items:
        kind = kind_of(item)
        name = os.path.basename(os.path.normpath(item))
        if kind == "picture":
            n = test_pictures(model, [item], out, rows, "picture")
        elif kind == "folder":
            n = test_pictures(model, pictures_in(item), out, rows, name)
        elif kind == "recording":
            frames = pictures_in(os.path.join(item, "frames"))[::max(1, a.every)]
            if a.max_frames:
                frames = frames[:a.max_frames]
            n = test_pictures(model, frames, out, rows, name)
        elif kind == "video":
            n = test_video(model, item, out, rows, max(1, a.every), a.max_frames)
        elif kind == "dataset":
            res = test_dataset(model, item, out, a.max_pictures, a.seed)
            n = 0 if res is None else res["pictures_graded"]
            if res:
                scored.append(res)
        else:
            print(f"  {item}: not a picture, video, recording, folder or dataset zip, skipped")
            continue
        line = f"{name} ({kind}): {n} " + ("pictures scored against the LiDAR dots" if kind == "dataset" else "pictures or frames tested")
        print(line)
        summary.append(line)
    if rows:
        with open(os.path.join(out, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["source", "picture", "time_s", "nearest_m", "median_m", "farthest_m", "output_file"])
            w.writerows(rows)
    for res in scored:
        err = res["median_error_percent_at_dots"]
        summary.append(f"{res['dataset']}: median error {err:.1f} % at {res['dots']:,} LiDAR dots of {res['pictures_graded']} pictures; {res['within_20_percent_share']:.0f} % of the dots within 20 %")
        for b in res["by_distance_band"]:
            if b["dots"]:
                summary.append(f"    {b['from_m']:g} to {'' if b['to_m'] is None else format(b['to_m'], 'g') + ' '}m: {b['median_error_percent']:.1f} % ({b['dots']:,} dots)")
    summary.append(f"results in {os.path.abspath(out)}   ({time.time() - t0:.0f} s)")
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary) + "\n")
    print(summary[-1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
