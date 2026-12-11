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
import argparse  # command-line options
import csv  # writes predictions.csv and per_picture_errors.csv
import json  # writes scores.json
import os  # file paths and folders
import sys  # search path, exit code
import time  # times the run, names the output folder

# The folder this file is in, and the Filter test folder next to it.
HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.join(HERE, "filter_test")
# Make the Trainer's code and the Filter test code importable, once each.
for _p in (os.path.join(FT, "trainer_code"), FT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# OpenCV: reading pictures and videos, drawing, colour maps.
import cv2  # noqa: E402
# numpy: arrays.
import numpy as np  # noqa: E402

# File endings that count as pictures.
PICTURES = (".jpg", ".jpeg", ".png", ".bmp")
# File endings that count as videos.
VIDEOS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


# Decide what an input is: recording, folder of pictures, picture, video, dataset zip or unknown.
def kind_of(path):
    # A folder is either a recording or a plain folder of pictures.
    if os.path.isdir(path):
        # A recording has frames.csv and a frames folder.
        if os.path.isfile(os.path.join(path, "frames.csv")) and os.path.isdir(os.path.join(path, "frames")):
            return "recording"
        return "folder"
    # The file ending in lower case.
    ext = os.path.splitext(path)[1].lower()
    # A single picture.
    if ext in PICTURES:
        return "picture"
    # A video.
    if ext in VIDEOS:
        return "video"
    # A dataset zip.
    if ext == ".zip":
        return "dataset"
    # Anything else gets skipped later.
    return "unknown"


# All the pictures in a folder, in name order.
def pictures_in(folder):
    return sorted(os.path.join(folder, n) for n in os.listdir(folder) if n.lower().endswith(PICTURES))


# Turn the model's distance map into a colour picture.
def colour_depth(depth_m, lo, hi, size):
    """The model's distance map (metres) as a colour picture of the given size (w, h): red near, blue far, on a fixed scale lo..hi."""
    # Stretch the small distance map to the picture's size.
    d = cv2.resize(np.asarray(depth_m, np.float32), size, interpolation=cv2.INTER_LINEAR)
    # Scale the distances to 0 (at lo) ... 1 (at hi), cutting off anything outside.
    v = np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    # Colour them with the JET map, flipped so near is red and far is blue.
    img = cv2.applyColorMap(((1.0 - v) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    # The colour picture and the resized distances.
    return img, d


# Write a caption at the top of a picture.
def label(img, text):
    """White text on a dark band across the top of the picture, so it reads on any colour."""
    # The top 26 rows.
    band = img[:26].copy()
    # Darken them, so white text reads on any colour.
    img[:26] = (band * 0.35).astype(img.dtype)
    # Draw the text in white.
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


# Make one picture: the camera picture on the left, the colour distance picture on the right.
def side_by_side(bgr, depth_m, lo, hi, name=""):
    # Picture height and width.
    h, w = bgr.shape[:2]
    # The distance map in colour at the picture's size.
    col, d = colour_depth(depth_m, lo, hi, (w, h))
    # Copies, so the original picture is not drawn on.
    left, right = bgr.copy(), col
    # Caption the left half with the picture's name.
    label(left, name or "picture")
    # Caption the right half with its colour scale.
    label(right, f"distance: red {lo:g} m ... blue {hi:g} m")
    # Join them side by side; also give back the distances.
    return np.hstack([left, right]), d


# Nearest, median and farthest distance in the picture.
def stats_of(d):
    # Three numbers in metres.
    return float(np.min(d)), float(np.median(d)), float(np.max(d))


# A loaded distance model that can answer for one picture.
class Model:
    # Load the model file.
    def __init__(self, path):
        # The Trainer's network code (imported only when needed, so PyTorch loads late).
        import lidar_net as lnet
        # Keep it for later.
        self.lnet = lnet
        # The network with its weights, and the header that says how it was trained.
        self.net, self.header = lnet.load(path)
        # The farthest distance the model answers (metres).
        self.range_m = float(self.header["range_m"])
        # The nearest distance it answers (metres).
        self.dmin = float(self.header["dmin"])

    # Distance map (metres) for one OpenCV picture.
    def predict_bgr(self, bgr):
        # OpenCV loads pictures as blue-green-red; the network wants red-green-blue.
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Run the network.
        return self.lnet.predict(self.net, self.header, rgb)


# Test the model on a list of picture files.
def test_pictures(model, paths, out, rows, source):
    # Counts the pictures done.
    n = 0
    # One picture at a time.
    for p in paths:
        # Read it.
        bgr = cv2.imread(p)
        # OpenCV returns None for a file it cannot read.
        if bgr is None:
            # Say so and move on.
            print(f"  cannot read {p}")
            continue
        # The model's distance map.
        depth = model.predict_bgr(bgr)
        # Picture and colour distance map side by side.
        pic, d = side_by_side(bgr, depth, model.dmin, model.range_m, os.path.basename(p))
        # Output file name: where it came from plus the picture's name.
        stem = f"{source}_{os.path.splitext(os.path.basename(p))[0]}"
        # Save the side-by-side picture.
        cv2.imwrite(os.path.join(out, stem + "_depth.png"), pic)
        # Nearest, median and farthest distance.
        lo, med, hi = stats_of(d)
        # One line for predictions.csv.
        rows.append([source, os.path.basename(p), "", f"{lo:.3f}", f"{med:.3f}", f"{hi:.3f}", stem + "_depth.png"])
        # Count it.
        n += 1
    # How many pictures were done.
    return n


# Test the model on a video: a new video with the distance picture beside every frame.
def test_video(model, path, out, rows, every, max_frames):
    # Open the video.
    cap = cv2.VideoCapture(path)
    # Could not open it.
    if not cap.isOpened():
        # Say so.
        print(f"  cannot open {path}")
        # No frames done.
        return 0
    # The video's frame rate (15 if it does not say).
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    # The video's name without its ending.
    stem = os.path.splitext(os.path.basename(path))[0]
    # writer: the output video (made on the first frame); n: frames done; k: frames read.
    writer, n, k = None, 0, 0
    # Read frame after frame.
    while True:
        # ok is False at the end of the video.
        ok, bgr = cap.read()
        # No more frames.
        if not ok:
            # Stop.
            break
        # Count the frame read.
        k += 1
        # Skip frames to keep only every Nth.
        if (k - 1) % every:
            continue
        # The model's distance map for this frame.
        depth = model.predict_bgr(bgr)
        # Frame and colour distance map side by side.
        pic, d = side_by_side(bgr, depth, model.dmin, model.range_m, f"{stem} frame {k}")
        # First frame: now the output size is known.
        if writer is None:
            # Open the output video; its frame rate is lower when frames are skipped.
            writer = cv2.VideoWriter(os.path.join(out, stem + "_depth.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / every, (pic.shape[1], pic.shape[0]))
        # Add the picture to the video.
        writer.write(pic)
        # Nearest, median and farthest distance.
        lo, med, hi = stats_of(d)
        # One line for predictions.csv, with the frame's time in seconds.
        rows.append([stem, f"frame {k}", f"{(k - 1) / fps:.3f}", f"{lo:.3f}", f"{med:.3f}", f"{hi:.3f}", stem + "_depth.mp4"])
        # Count the frame done.
        n += 1
        # Stop early if a limit was given.
        if max_frames and n >= max_frames:
            break
    # Close the input video.
    cap.release()
    # If anything was written...
    if writer is not None:
        # ...close the output video so the file is finished.
        writer.release()
    # How many frames were done.
    return n


# Score the model against the LiDAR dots of a dataset's pictures.
def test_dataset(model, zip_path, out, max_pictures, seed):
    # Dataset helpers (imported here so the other test modes do not need them).
    import ft_core as fc
    # Helpers that turn a dataset row into the Trainer's frame and grade pictures.
    import ft_worker as fw
    # The Trainer's data code.
    import lidar_data as ld
    # Read the dataset's index.
    ds = fc.open_dataset(zip_path)
    # Keep the pictures with enough LiDAR dots.
    rows = [r for r in ds["rows"] if r["ok"]]
    # If a limit was given, keep that many spread evenly.
    if max_pictures and len(rows) > max_pictures:
        rows = fc.even_pick(rows, max_pictures)
    # Nothing to score.
    if not rows:
        # Say so.
        print("  no picture with enough LiDAR dots in " + zip_path)
        # The caller treats None as "no result".
        return None
    # PyTorch, needed to find out which device the model is on.
    import torch
    # The network code.
    lnet = model.lnet
    # CPU or GPU, wherever the model's weights are.
    device = next(model.net.parameters()).device
    # The picture size the network takes.
    pw, ph = (int(v) for v in model.header["input"])
    # The pictures in the form the worker code wants.
    work = [fc.row_for_worker(r) for r in rows]
    # pictures: per-picture errors; tr: true distances at the dots; pr: the model's distances there.
    pictures, tr, pr = [], [], []
    # Work through the pictures 1500 at a time to keep memory down.
    for a in range(0, len(work), 1500):
        # This batch of pictures.
        part = work[a:a + 1500]
        # Run the model on them and collect, at every LiDAR dot, the true and the predicted distance.
        col = lnet.collect_dots(model.net, part, pw, ph, model.range_m, device, batch=16, workers=0, amp=device.type == "cuda", cal=None, threads=ld.io_threads(0),
                                per_frame_cap=fw.DOT_CAP, seed=seed)
        # The median error of each picture in the batch.
        pictures += fw.picture_errors(col, part, model.range_m, ld.DMIN)
        # Remember the true distances.
        tr.append(np.asarray(col["true"], np.float32))
        # Remember the predicted distances.
        pr.append(np.asarray(col["pred"], np.float32))
    # Put all the dots of all the pictures together and score them: median error, share within 20 %, error by distance band.
    pooled = fc.pooled_scores(np.concatenate(tr), np.concatenate(pr), model.range_m, ld.DMIN)
    # Look up a picture's row by its id.
    by_id = {r["id"]: r for r in rows}
    # Write one line per picture to a CSV.
    with open(os.path.join(out, "per_picture_errors.csv"), "w", newline="", encoding="utf-8") as f:
        # The CSV writer.
        w = csv.writer(f)
        # Header row.
        w.writerow(["id", "recording", "picture", "median_error_percent", "dots", "median_distance_m"])
        # One row per picture.
        for p in pictures:
            # The picture's recording and number.
            r = by_id[p["id"]]
            # Its median error (per cent), dot count and median distance.
            w.writerow([p["id"], r["session"], r["index"], f"{100 * p['err']:.3f}", p["dots"], f"{p['dist']:.3f}"])
    # The median of the per-picture errors, in per cent.
    med_pic = float(np.median([p["err"] for p in pictures])) * 100 if pictures else None
    # The scores in one dictionary: pooled error, share within 20 %, error by distance band.
    res = {"dataset": os.path.basename(zip_path), "pictures": len(rows), "pictures_graded": len(pictures), "dots": pooled["n"],
           "median_error_percent_at_dots": None if pooled["median_rel"] is None else 100 * pooled["median_rel"],
           "within_20_percent_share": None if pooled["within_20"] is None else 100 * pooled["within_20"],
           "median_of_picture_errors_percent": med_pic,
           "by_distance_band": [{"from_m": b["lo"], "to_m": b["hi"], "dots": b["n"], "median_error_percent": None if b["median_rel"] is None else 100 * b["median_rel"]} for b in pooled["bands"]]}
    # Save the scores as JSON.
    with open(os.path.join(out, "scores.json"), "w", encoding="utf-8") as f:
        # Written with indentation so it is easy to read.
        json.dump(res, f, indent=1)
    # The scores, for the summary.
    return res


# The program: load the model, test every input, write the summary.
def main(argv=None):
    # Command-line options; the docstring is the --help text.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # The model file.
    ap.add_argument("model", help="the model file (.oplm)")
    # Any number of pictures, folders, videos, recordings and dataset zips.
    ap.add_argument("inputs", nargs="+", help="pictures, folders of pictures, videos, R&D recording folders, dataset zips")
    # Where the results go.
    ap.add_argument("--out", default="", help="where the results go (default: tests/<model>_<time>)")
    # Use every Nth frame of videos and recordings.
    ap.add_argument("--every", type=int, default=1, help="videos and recordings: use every Nth frame (default 1)")
    # Stop after this many frames per video or recording.
    ap.add_argument("--max-frames", type=int, default=0, help="videos and recordings: stop after this many frames each (default 0 = all)")
    # Score at most this many pictures of a dataset.
    ap.add_argument("--max-pictures", type=int, default=0, help="dataset zips: score at most this many pictures, spread evenly (default 0 = all)")
    # Seed for the random choices, so a run can be repeated.
    ap.add_argument("--seed", type=int, default=1)
    # Read the command line.
    a = ap.parse_args(argv)
    # The model file must exist.
    if not os.path.isfile(a.model):
        # Say so.
        print(f"{a.model} is not a file")
        # Exit code 2 = stopped for a reason.
        return 2
    # The model file format code.
    import lidar_model as lm
    # A real model file has a readable header.
    if lm.read_header(a.model) is None:
        # Say so.
        print(f"{a.model} is not a distance model file (.oplm)")
        # Exit code 2 = stopped for a reason.
        return 2
    # The output folder: tests/<model name>_<date and time> unless --out was given.
    out = a.out or os.path.join("tests", os.path.splitext(os.path.basename(a.model))[0] + "_" + time.strftime("%Y%m%d_%H%M%S"))
    # Make it.
    os.makedirs(out, exist_ok=True)
    # Start the clock.
    t0 = time.time()
    # Load the model.
    model = Model(a.model)
    # The summary text starts with a description of the model and the camera it was trained on.
    summary = [lm.describe(model.header), "camera it was trained on: " + lm.camera_text(model.header)]
    # Show it.
    print(summary[0])
    # rows: lines for predictions.csv; scored: the results of dataset zips.
    rows, scored = [], []
    # The inputs after folders of recordings have been opened up.
    items = []
    # A folder that holds recordings (like recordings/) stands for each recording in it.
    for item in a.inputs:                                       # a folder that holds recordings (like recordings/) stands for each of them
        # The folder's contents, if it is a plain folder.
        subs = sorted(os.path.join(item, n) for n in os.listdir(item)) if os.path.isdir(item) and kind_of(item) == "folder" else []
        # Keep only those that are recordings.
        subs = [x for x in subs if kind_of(x) == "recording"]
        # Use the recordings, or the input itself if there were none.
        items += subs or [item]
    # Test each input in turn.
    for item in items:
        # What is it?
        kind = kind_of(item)
        # Its name, for the output files.
        name = os.path.basename(os.path.normpath(item))
        # One picture.
        if kind == "picture":
            n = test_pictures(model, [item], out, rows, "picture")
        # A folder of pictures.
        elif kind == "folder":
            n = test_pictures(model, pictures_in(item), out, rows, name)
        # A recording: its raw camera pictures (every Nth one).
        elif kind == "recording":
            # The pictures in its frames folder, every Nth.
            frames = pictures_in(os.path.join(item, "frames"))[::max(1, a.every)]
            # Optional limit on how many.
            if a.max_frames:
                frames = frames[:a.max_frames]
            # Test them.
            n = test_pictures(model, frames, out, rows, name)
        # A video.
        elif kind == "video":
            n = test_video(model, item, out, rows, max(1, a.every), a.max_frames)
        # A dataset zip: the only input that gets an error number.
        elif kind == "dataset":
            # Score it against the LiDAR dots.
            res = test_dataset(model, item, out, a.max_pictures, a.seed)
            # How many pictures were scored.
            n = 0 if res is None else res["pictures_graded"]
            # If it was scored...
            if res:
                # ...keep the result for the summary.
                scored.append(res)
        # Anything else is skipped.
        else:
            # Say so.
            print(f"  {item}: not a picture, video, recording, folder or dataset zip, skipped")
            # Go on with the next input.
            continue
        # One summary line for this input.
        line = f"{name} ({kind}): {n} " + ("pictures scored against the LiDAR dots" if kind == "dataset" else "pictures or frames tested")
        # Show it.
        print(line)
        # And keep it for summary.txt.
        summary.append(line)
    # If any pictures, frames or recordings were tested...
    if rows:
        # ...write one line each to predictions.csv.
        with open(os.path.join(out, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
            # The CSV writer.
            w = csv.writer(f)
            # Header row: nearest, median and farthest distance for each picture.
            w.writerow(["source", "picture", "time_s", "nearest_m", "median_m", "farthest_m", "output_file"])
            # All the lines.
            w.writerows(rows)
    # For each scored dataset...
    for res in scored:
        # ...the median error at the LiDAR dots.
        err = res["median_error_percent_at_dots"]
        # A summary line with that error and the share of dots within 20 %.
        summary.append(f"{res['dataset']}: median error {err:.1f} % at {res['dots']:,} LiDAR dots of {res['pictures_graded']} pictures; {res['within_20_percent_share']:.0f} % of the dots within 20 %")
        # Then the error by distance band.
        for b in res["by_distance_band"]:
            # Skip bands that have no dots.
            if b["dots"]:
                summary.append(f"    {b['from_m']:g} to {'' if b['to_m'] is None else format(b['to_m'], 'g') + ' '}m: {b['median_error_percent']:.1f} % ({b['dots']:,} dots)")
    # The last line says where the results are and how long it took.
    summary.append(f"results in {os.path.abspath(out)}   ({time.time() - t0:.0f} s)")
    # Write the summary file.
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        # One line per entry.
        f.write("\n".join(summary) + "\n")
    # Show where the results are.
    print(summary[-1])
    # Exit code 0 = success.
    return 0


# Only run when started as a program.
if __name__ == "__main__":
    # Pass main()'s result on as the exit code.
    sys.exit(main())
