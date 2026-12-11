"""make_dataset.py - session folders (export_session.py) -> ONE dataset zip that the Filter test, train_model.py and test_model.py read.

The zip has the layout of the Annotator's dataset zip ("gimble-folder-v2"), stored not compressed, so a picture can be read straight out of it:
    index.json        {"format": "gimble-folder-v2", "images": [ {uid, set, sample_index, time_unix, width, height, has_depth, depth_pixels, sharpness, annotated}, ... ]}
    images/<uid>.jpg  the camera picture
    depth/<uid>.png   the LiDAR dots on the picture's pixel grid: 16-bit PNG, millimetres, 0 = no dot
    cameras.json      one entry per recording: picture size, camera matrix, distortion (extra; the Filter test ignores it, train_model.py puts it in the model file)
uid is gim_<recording>_<picture number>, the same names the Annotator gives.  "set" is the recording: whole recordings are kept together when the data is split.

    python make_dataset.py sessions --out datasets/dataset.zip
"""
import argparse  # command-line options
import csv  # reads each session's index.csv
import json  # reads meta.json, writes index.json and cameras.json
import os  # file paths and folders
import sys  # exit code
import zipfile  # writes the dataset zip

# The dataset layout's name; the Annotator's own dataset zips use the same one.
FORMAT = "gimble-folder-v2"


# A session folder is recognised by its index.csv and its depth folder.
def is_session(folder):
    # True only if both are there.
    return os.path.isfile(os.path.join(folder, "index.csv")) and os.path.isdir(os.path.join(folder, "depth"))


# Turn the folders the user gave into a list of session folders.
def find_sessions(paths):
    # The session folders found so far.
    out = []
    # Each path may be a session itself or a folder that holds sessions.
    for p in paths:
        # Full path, so the same folder is never listed twice under two spellings.
        p = os.path.abspath(p)
        # The path is a session: take it.
        if is_session(p):
            out.append(p)
        # Otherwise look one level down for session folders, in name order.
        elif os.path.isdir(p):
            out += [os.path.join(p, n) for n in sorted(os.listdir(p)) if is_session(os.path.join(p, n))]
    # Remove duplicates but keep the order.
    seen, uniq = set(), []
    # Walk the list once...
    for p in out:
        # ...and keep only the first time each folder appears.
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    # The session folders, each once.
    return uniq


# Read one session: one entry per picture that has both a picture file and a depth file.
def session_rows(folder):
    """[(entry dict, picture path, depth path)] for one session, from its index.csv."""
    # The session's name is its folder name; it becomes the "set" (the recording) in the dataset.
    name = os.path.basename(os.path.normpath(folder))
    # meta.json holds the picture size and the camera settings.
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    # Picture width and height in pixels.
    w, h = (int(v) for v in meta["image_size"])
    # The entries for this session.
    out = []
    # index.csv lists the session's pictures, one row each.
    with open(os.path.join(folder, "index.csv"), newline="", encoding="utf-8") as f:
        # Read the rows as dictionaries keyed by column name.
        for r in csv.DictReader(f):
            # Paths of the camera picture and of the depth picture (the LiDAR dots).
            img, dep = os.path.join(folder, r["image"]), os.path.join(folder, r["depth"])
            # Skip a row whose picture or depth file is missing.
            if not (os.path.isfile(img) and os.path.isfile(dep)):
                continue
            # The picture's number within the session.
            idx = int(r["idx"])
            # How many pixels of the depth picture hold a LiDAR dot.
            dots = int(float(r["depth_pixels"]))
            # One entry in the dataset's index format: a unique name, the recording it belongs to, its size, time and sharpness.
            out.append(({"uid": f"gim_{name}_{idx:06d}", "set": name, "sample_index": idx, "time_unix": float(r["time_unix"]), "width": w, "height": h,
                         "has_depth": dots > 0, "depth_pixels": dots, "sharpness": float(r["sharpness"]), "annotated": False}, img, dep))
    # The recording's camera settings, which go into cameras.json (the distortion key has two possible spellings).
    cam = {"image_size": [w, h], "camera_matrix": meta.get("camera_matrix"), "distortion": meta.get("distortion") or meta.get("distortion_coefficients")}
    # Recording name, its pictures, its camera.
    return name, out, cam


# Write the dataset zip from the session folders.
def build(session_folders, out_zip, log=print):
    # entries: the index of all pictures; cameras: one camera description per recording.
    entries, cameras = [], {}
    # Make the output folder if needed.
    os.makedirs(os.path.dirname(os.path.abspath(out_zip)), exist_ok=True)
    # Write to a temporary name first so a half-finished zip is never mistaken for the real one.
    tmp = out_zip + ".part"
    # ZIP_STORED = no compression, so a picture can be read straight out of the zip later.
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        # One session at a time.
        for folder in session_folders:
            # Read this session's pictures and camera.
            name, rows, cam = session_rows(folder)
            # A session with no usable pictures is left out.
            if not rows:
                log(f"  {name}: no pictures with depth, skipped")
                continue
            # Remember this recording's camera.
            cameras[name] = cam
            # Copy each picture into the zip...
            for e, img, dep in rows:
                # ...the camera picture under images/...
                z.write(img, f"images/{e['uid']}.jpg")
                # ...and its depth picture under depth/, with the same name.
                z.write(dep, f"depth/{e['uid']}.png")
                # Add the picture to the index.
                entries.append(e)
            # Say how many pictures this recording gave.
            log(f"  {name}: {len(rows)} pictures")
        # The index of all pictures.
        z.writestr("index.json", json.dumps({"format": FORMAT, "images": entries}))
        # The cameras of all recordings.
        z.writestr("cameras.json", json.dumps(cameras, indent=1))
    # The zip is complete: give it its real name.
    os.replace(tmp, out_zip)
    # Number of pictures and number of recordings.
    return len(entries), len(cameras)


# The program: find sessions, build the zip, report.
def main(argv=None):
    # Command-line options; the docstring is the --help text.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # One or more session folders, or folders that hold session folders.
    ap.add_argument("sessions", nargs="+", help="session folders, or folders that hold session folders")
    # Where to write the zip.
    ap.add_argument("--out", default=os.path.join("datasets", "dataset.zip"), help="the zip to write (default: datasets/dataset.zip)")
    # Read the command line.
    a = ap.parse_args(argv)
    # Look for the session folders.
    folders = find_sessions(a.sessions)
    # None found: tell the user what a session folder looks like and stop.
    if not folders:
        print("No session folder found: a session has index.csv, images/, depth/ (export_session.py writes them).")
        # Exit code 2 = nothing to do.
        return 2
    # Say what is about to happen.
    print(f"{len(folders)} session(s) -> {os.path.abspath(a.out)}")
    # Build the zip; n pictures, k recordings.
    n, k = build(folders, a.out)
    # Say what was written and how big it is.
    print(f"done: {n} pictures in {k} recordings, {os.path.getsize(a.out) / 1e6:.1f} MB")
    # Exit code 0 on success, 1 if the zip holds no pictures.
    return 0 if n else 1


# Only run when started as a program.
if __name__ == "__main__":
    # Pass main()'s result on as the exit code.
    sys.exit(main())
