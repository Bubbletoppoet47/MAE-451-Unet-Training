"""
rd_export.py - the data set: pictures with their backfilled LiDAR, written in the folder layout Record data writes, so OpenPara (the
Annotator's Import Gimble session, then the Trainer) reads it as a Gimble session.  OpenPara is not changed to fit this: this follows
what OpenPara reads (tests/test_rd_tools.py checks it against the Gimble's own writer and the Annotator and Trainer code):

    <folder>/images/000001.jpg      the camera picture, byte for byte
    <folder>/depth/000001.png       uint16 millimetres, 0 = no return, same pixel grid as the picture
    <folder>/depth_vis/000001.jpg   the picture dimmed with the dots drawn in (for looking at)
    <folder>/lidar/000001.npz       points (N,4) float32 x,y,z,intensity in the LiDAR's axes as seen from where the rig was at the
                                    picture's moment, plus age_s (N,) float32: how long before the picture each was measured
    <folder>/index.csv, meta.json   as Record data writes them; meta.json also says how the points were corrected (rd_export)

Nothing here goes near the normal dataset/ folder: the caller picks the folder (default: next to the program, in exports/).  The
folder's own name is made one the Annotator accepts (it refuses a session whose name has a space or any of  < > : " / \\ | ? *  because
the name becomes part of every picture's id); where the folder goes is left as given.
"""
import csv  # writes index.csv
import datetime  # time stamp for meta.json
import json  # writes meta.json
import os  # file paths and folders
import re  # cleans up the session's folder name
import shutil  # copies the camera pictures

# OpenCV: reads and writes pictures
import cv2
# numpy: arrays
import numpy as np

# Drawing helpers (the dimmed picture with coloured dots).
import rd_draw

# The columns of index.csv.
COLUMNS = ["idx", "time_unix", "image", "depth", "lidar", "lidar_points_total", "depth_pixels", "sharpness"]
# The description of the depth pictures that goes into meta.json.
DEPTH_PNG = "uint16 millimetres, z-depth along optical axis in the raw image pixel grid, 0=no data"      # what Record data writes for depth_png
# Characters the Annotator will not accept in a session's name, plus any white space.
_BAD_IN_NAME = re.compile(r'[<>:"/\\|?*\s]+')            # the characters OpenPara's Annotator refuses in a session's folder name, and white space


# The backfill settings as a plain dictionary with descriptive names, for meta.json.
def params_dict(p):
    # One entry per setting.
    return dict(back_s=p.back, fwd_s=p.fwd, camera_delay_s=p.delay, rotation_source=p.source,
                imu_axes_p_lidar_equals_A_p_imu=np.asarray(p.axes).tolist(), quaternion_inverted=bool(p.invert),
                pivot_behind_camera_m=p.pivot_back, velocity_camera_axes_mps=list(p.velocity), occlusion_filter=bool(p.occlusion),
                gyro_average_removed=bool(p.debias), depth_range_m=[p.rmin, p.rmax])


# Make the last part of a folder path a name the Annotator accepts.
def session_folder(path):
    """`path` with its last part made a name the Annotator accepts: runs of spaces and of  < > : " / \\ | ? *  become one _, and no _ . or space
    stays at either end ("my export: 1?" -> "my_export_1").  The folders above it are left alone (they may have spaces: only the name goes
    into the picture ids)."""
    # Split the path into the folders above and the final name.
    head, tail = os.path.split(os.path.normpath(path))
    # Replace each run of bad characters with one underscore and trim the ends ("export" if nothing is left).
    tail = _BAD_IN_NAME.sub("_", tail).strip("_. ") or "export"
    # Put the path back together.
    return os.path.join(head, tail)


# Give back a folder name that is not already in use.
def unique_folder(path):
    # The folder does not exist or is empty: use it as it is.
    if not os.path.exists(path) or not os.listdir(path):
        # That name is fine.
        return path
    # Otherwise try name_2, name_3 ...
    n = 2
    # ...until one is free.
    while os.path.exists(f"{path}_{n}"):
        n += 1
    # The free name.
    return f"{path}_{n}"


# Write the chosen pictures of a recording, each with its depth picture and LiDAR points, into a session folder.
def export_samples(bf, p, ks, folder, progress=None, cancelled=None, note=""):
    """Writes picture numbers `ks` (indices into the recording).  Returns dict(folder, written, skipped_no_image).
    progress(done, total) is called after each; cancelled() -> True stops early (what is written stays complete and readable)."""
    # The recording being exported.
    rec = bf.rec
    # The folder to write to, with a safe name that does not clash with an old export.
    folder = unique_folder(session_folder(folder))
    # The four sub-folders the Annotator expects...
    for sub in ("images", "depth", "depth_vis", "lidar"):
        # ...are made.
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    # Start from the recording's own settings.
    meta = dict(rec.meta)
    # Make sure every field the Pi's normal recorder writes is present.
    meta.setdefault("extrinsics_file", None)                 # every field Record data writes is here, even when an older recording lacks it
    # Say what the depth pictures contain.
    meta["depth_png"] = DEPTH_PNG
    # When the export was made.
    meta["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    # Say how the LiDAR points were gathered around each picture.
    meta["lidar_window_s"] = f"RD backfill: {p.back:g} s before and {p.fwd:g} s after each picture, moved to the picture's moment"
    # Not applicable to an export.
    meta["sample_rate_hz"] = None
    # A description of how the points were chosen...
    entry = dict(from_sample=1, mode="rd_backfill", note="points from a window around each picture, rotated into the picture's moment "
                                                          "(see rd_export)", back_s=p.back, fwd_s=p.fwd)
    # ...stored as the current sampling...
    meta["sampling"] = entry
    # ...and as the history of it.
    meta["sampling_history"] = [entry]
    # The nearest and farthest distance kept.
    meta["depth_range_m"] = [p.rmin, p.rmax]
    # The camera delay that was used.
    meta["camera_lag_s"] = p.delay
    # Everything about how this export was made: the settings, the source recording, the pictures and a caution.
    meta["rd_export"] = dict(params_dict(p), source_recording=rec.name, source_folder=os.path.abspath(rec.folder), note=note,
                             clock=rec.report.get("clock"), pictures=[int(k) for k in ks],
                             caution="points marked old (age_s) were measured while the rig was elsewhere and are placed by the "
                                     "IMU only: they are as good as the IMU, the settings above and the clock")
    # Write meta.json.
    with open(os.path.join(folder, "meta.json"), "w") as f:
        # Indented so it is easy to read.
        json.dump(meta, f, indent=2)
    # The lines of index.csv.
    rows = []
    # Pictures written so far.
    written = 0
    # Pictures skipped because the file was missing.
    skipped = 0
    # One chosen picture at a time.
    for n, k in enumerate(ks, 1):
        # The caller can ask to stop early...
        if cancelled and cancelled():
            # ...and what is written stays complete.
            break
        # Where the camera picture is.
        src = rec.image_path(k)
        # Read it.
        img = cv2.imread(src)
        # The picture file is missing or damaged.
        if img is None:
            # Count it...
            skipped += 1
            # ...and go on.
            continue
        # The picture's number in the export (1, 2, 3 ...).
        idx = written + 1
        # Its file name without the ending (000001).
        name = f"{idx:06d}"
        # Gather the LiDAR points around this picture, moved to the picture's moment, and the dots they make in the picture.
        comp, dots = bf.backfilled(k, p)
        # Turn the dots into a depth picture.
        depth = _depth(dots, rec.size, p)
        # Copy the camera picture unchanged.
        shutil.copyfile(src, os.path.join(folder, "images", name + ".jpg"))
        # Save the depth picture (16-bit PNG, millimetres).
        cv2.imwrite(os.path.join(folder, "depth", name + ".png"), depth)
        # Save a picture for looking at: the camera picture dimmed, with the dots in colour.
        cv2.imwrite(os.path.join(folder, "depth_vis", name + ".jpg"), rd_draw.depth_vis(img, depth, near=p.rmin if p.rmin > 0.5 else 0.5, far=6.0),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        # The points with their brightness as one table (x, y, z, brightness).
        pts4 = np.column_stack([comp.pts, comp.inten.astype(np.float32)]).astype(np.float32)
        # Save the points and how long before the picture each was measured.
        np.savez_compressed(os.path.join(folder, "lidar", name + ".npz"), points=pts4, age_s=comp.age.astype(np.float32))
        # The picture in grey.
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # A sharpness number: the variance of the picture's second derivative (blurry pictures score low).
        sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
        # One line for index.csv.
        rows.append([idx, f"{rec.f_t[k]:.4f}", f"images/{name}.jpg", f"depth/{name}.png", f"lidar/{name}.npz", len(pts4),
                     int((depth > 0).sum()), f"{sharp:.1f}"])
        # Count the picture.
        written += 1
        # If the caller wants progress...
        if progress:
            # ...tell it how far along we are.
            progress(n, len(ks))
    # Write index.csv.
    with open(os.path.join(folder, "index.csv"), "w", newline="") as f:
        # The CSV writer.
        w = csv.writer(f)
        # Header row.
        w.writerow(COLUMNS)
        # One row per picture.
        w.writerows(rows)
    # Where it was written, and how many pictures were written and skipped.
    return dict(folder=folder, written=written, skipped_no_image=skipped)


# Make the depth picture from the dots.
def _depth(dots, size, p):
    # Imported here, only when a depth picture is made.
    from rd_backfill import depth_map
    # Put each dot's distance (millimetres) at its pixel.
    return depth_map(dots.u, dots.v, dots.z, size, p.rmin, p.rmax)
