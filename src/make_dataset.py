"""make_dataset.py - session folders (export_session.py) -> ONE dataset zip that the Filter test, train_model.py and test_model.py read.

The zip has the layout of the Annotator's dataset zip ("gimble-folder-v2"), stored not compressed, so a picture can be read straight out of it:
    index.json        {"format": "gimble-folder-v2", "images": [ {uid, set, sample_index, time_unix, width, height, has_depth, depth_pixels, sharpness, annotated}, ... ]}
    images/<uid>.jpg  the camera picture
    depth/<uid>.png   the LiDAR dots on the picture's pixel grid: 16-bit PNG, millimetres, 0 = no dot
    cameras.json      one entry per recording: picture size, camera matrix, distortion (extra; the Filter test ignores it, train_model.py puts it in the model file)
uid is gim_<recording>_<picture number>, the same names the Annotator gives.  "set" is the recording: whole recordings are kept together when the data is split.

    python make_dataset.py sessions --out datasets/dataset.zip
"""
import argparse
import csv
import json
import os
import sys
import zipfile

FORMAT = "gimble-folder-v2"


def is_session(folder):
    return os.path.isfile(os.path.join(folder, "index.csv")) and os.path.isdir(os.path.join(folder, "depth"))


def find_sessions(paths):
    out = []
    for p in paths:
        p = os.path.abspath(p)
        if is_session(p):
            out.append(p)
        elif os.path.isdir(p):
            out += [os.path.join(p, n) for n in sorted(os.listdir(p)) if is_session(os.path.join(p, n))]
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def session_rows(folder):
    """[(entry dict, picture path, depth path)] for one session, from its index.csv."""
    name = os.path.basename(os.path.normpath(folder))
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    w, h = (int(v) for v in meta["image_size"])
    out = []
    with open(os.path.join(folder, "index.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            img, dep = os.path.join(folder, r["image"]), os.path.join(folder, r["depth"])
            if not (os.path.isfile(img) and os.path.isfile(dep)):
                continue
            idx = int(r["idx"])
            dots = int(float(r["depth_pixels"]))
            out.append(({"uid": f"gim_{name}_{idx:06d}", "set": name, "sample_index": idx, "time_unix": float(r["time_unix"]), "width": w, "height": h,
                         "has_depth": dots > 0, "depth_pixels": dots, "sharpness": float(r["sharpness"]), "annotated": False}, img, dep))
    cam = {"image_size": [w, h], "camera_matrix": meta.get("camera_matrix"), "distortion": meta.get("distortion") or meta.get("distortion_coefficients")}
    return name, out, cam


def build(session_folders, out_zip, log=print):
    entries, cameras = [], {}
    os.makedirs(os.path.dirname(os.path.abspath(out_zip)), exist_ok=True)
    tmp = out_zip + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for folder in session_folders:
            name, rows, cam = session_rows(folder)
            if not rows:
                log(f"  {name}: no pictures with depth, skipped")
                continue
            cameras[name] = cam
            for e, img, dep in rows:
                z.write(img, f"images/{e['uid']}.jpg")
                z.write(dep, f"depth/{e['uid']}.png")
                entries.append(e)
            log(f"  {name}: {len(rows)} pictures")
        z.writestr("index.json", json.dumps({"format": FORMAT, "images": entries}))
        z.writestr("cameras.json", json.dumps(cameras, indent=1))
    os.replace(tmp, out_zip)
    return len(entries), len(cameras)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", help="session folders, or folders that hold session folders")
    ap.add_argument("--out", default=os.path.join("datasets", "dataset.zip"), help="the zip to write (default: datasets/dataset.zip)")
    a = ap.parse_args(argv)
    folders = find_sessions(a.sessions)
    if not folders:
        print("No session folder found: a session has index.csv, images/, depth/ (export_session.py writes them).")
        return 2
    print(f"{len(folders)} session(s) -> {os.path.abspath(a.out)}")
    n, k = build(folders, a.out)
    print(f"done: {n} pictures in {k} recordings, {os.path.getsize(a.out) / 1e6:.1f} MB")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
