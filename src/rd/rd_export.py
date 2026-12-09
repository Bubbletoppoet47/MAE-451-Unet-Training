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
import csv
import datetime
import json
import os
import re
import shutil

import cv2
import numpy as np

import rd_draw

COLUMNS = ["idx", "time_unix", "image", "depth", "lidar", "lidar_points_total", "depth_pixels", "sharpness"]
DEPTH_PNG = "uint16 millimetres, z-depth along optical axis in the raw image pixel grid, 0=no data"      # what Record data writes for depth_png
_BAD_IN_NAME = re.compile(r'[<>:"/\\|?*\s]+')            # the characters OpenPara's Annotator refuses in a session's folder name, and white space


def params_dict(p):
    return dict(back_s=p.back, fwd_s=p.fwd, camera_delay_s=p.delay, rotation_source=p.source,
                imu_axes_p_lidar_equals_A_p_imu=np.asarray(p.axes).tolist(), quaternion_inverted=bool(p.invert),
                pivot_behind_camera_m=p.pivot_back, velocity_camera_axes_mps=list(p.velocity), occlusion_filter=bool(p.occlusion),
                gyro_average_removed=bool(p.debias), depth_range_m=[p.rmin, p.rmax])


def session_folder(path):
    """`path` with its last part made a name the Annotator accepts: runs of spaces and of  < > : " / \\ | ? *  become one _, and no _ . or space
    stays at either end ("my export: 1?" -> "my_export_1").  The folders above it are left alone (they may have spaces: only the name goes
    into the picture ids)."""
    head, tail = os.path.split(os.path.normpath(path))
    tail = _BAD_IN_NAME.sub("_", tail).strip("_. ") or "export"
    return os.path.join(head, tail)


def unique_folder(path):
    if not os.path.exists(path) or not os.listdir(path):
        return path
    n = 2
    while os.path.exists(f"{path}_{n}"):
        n += 1
    return f"{path}_{n}"


def export_samples(bf, p, ks, folder, progress=None, cancelled=None, note=""):
    """Writes picture numbers `ks` (indices into the recording).  Returns dict(folder, written, skipped_no_image).
    progress(done, total) is called after each; cancelled() -> True stops early (what is written stays complete and readable)."""
    rec = bf.rec
    folder = unique_folder(session_folder(folder))
    for sub in ("images", "depth", "depth_vis", "lidar"):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    meta = dict(rec.meta)
    meta.setdefault("extrinsics_file", None)                 # every field Record data writes is here, even when an older recording lacks it
    meta["depth_png"] = DEPTH_PNG
    meta["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    meta["lidar_window_s"] = f"RD backfill: {p.back:g} s before and {p.fwd:g} s after each picture, moved to the picture's moment"
    meta["sample_rate_hz"] = None
    entry = dict(from_sample=1, mode="rd_backfill", note="points from a window around each picture, rotated into the picture's moment "
                                                          "(see rd_export)", back_s=p.back, fwd_s=p.fwd)
    meta["sampling"] = entry
    meta["sampling_history"] = [entry]
    meta["depth_range_m"] = [p.rmin, p.rmax]
    meta["camera_lag_s"] = p.delay
    meta["rd_export"] = dict(params_dict(p), source_recording=rec.name, source_folder=os.path.abspath(rec.folder), note=note,
                             clock=rec.report.get("clock"), pictures=[int(k) for k in ks],
                             caution="points marked old (age_s) were measured while the rig was elsewhere and are placed by the "
                                     "IMU only: they are as good as the IMU, the settings above and the clock")
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    rows = []
    written = 0
    skipped = 0
    for n, k in enumerate(ks, 1):
        if cancelled and cancelled():
            break
        src = rec.image_path(k)
        img = cv2.imread(src)
        if img is None:
            skipped += 1
            continue
        idx = written + 1
        name = f"{idx:06d}"
        comp, dots = bf.backfilled(k, p)
        depth = _depth(dots, rec.size, p)
        shutil.copyfile(src, os.path.join(folder, "images", name + ".jpg"))
        cv2.imwrite(os.path.join(folder, "depth", name + ".png"), depth)
        cv2.imwrite(os.path.join(folder, "depth_vis", name + ".jpg"), rd_draw.depth_vis(img, depth, near=p.rmin if p.rmin > 0.5 else 0.5, far=6.0),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        pts4 = np.column_stack([comp.pts, comp.inten.astype(np.float32)]).astype(np.float32)
        np.savez_compressed(os.path.join(folder, "lidar", name + ".npz"), points=pts4, age_s=comp.age.astype(np.float32))
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
        rows.append([idx, f"{rec.f_t[k]:.4f}", f"images/{name}.jpg", f"depth/{name}.png", f"lidar/{name}.npz", len(pts4),
                     int((depth > 0).sum()), f"{sharp:.1f}"])
        written += 1
        if progress:
            progress(n, len(ks))
    with open(os.path.join(folder, "index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    return dict(folder=folder, written=written, skipped_no_image=skipped)


def _depth(dots, size, p):
    from rd_backfill import depth_map
    return depth_map(dots.u, dots.v, dots.z, size, p.rmin, p.rmax)
