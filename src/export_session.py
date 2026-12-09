"""export_session.py - turns raw R&D recordings into session folders (pictures + depth pictures + LiDAR points + index.csv + meta.json).

This is the scrubber's "Export the data set" without the window.  For each recording it
  1. opens it (the camera pictures, the LiDAR packets and the IMU packets with the Pi's clock),
  2. gets the settings that move every LiDAR dot to the moment of the picture: the camera delay, how the IMU is mounted, the turning point and the forward speed,
  3. writes every Nth picture with its backfilled LiDAR as a depth picture (16-bit PNG, millimetres, 0 = no dot) and the LiDAR points.

Where the settings come from (choose one):
  --auto              find them from the recording (rd_auto.py, the same search the scrubber runs when a recording opens).  The default.
  --settings FILE     read them from a settings file of the scrubber (rd_settings.json: delay, axes, invert, pivot, speed ...).
  --truth             use the values written in truth.json, which only the MADE-UP recordings have (made by make_made_up_recordings.py).

    python export_session.py RECORDING [RECORDING ...] --out sessions [--every N] [--auto | --settings FILE | --truth]
A folder that holds recordings (each with meta.json and frames.csv) is expanded to its recordings.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "rd"))

import numpy as np  # noqa: E402

import rd_auto  # noqa: E402
import rd_backfill as bfm  # noqa: E402
import rd_export  # noqa: E402
import rd_format as fmt  # noqa: E402
import rd_rot as rot  # noqa: E402
import rd_session  # noqa: E402

AXES = rot.axes_24()


def is_recording(folder):
    return os.path.isfile(os.path.join(folder, fmt.META_FILE)) and os.path.isfile(os.path.join(folder, fmt.FRAMES_CSV))


def find_recordings(paths):
    """Folders given directly that are recordings, plus the recordings inside folders that are not."""
    out = []
    for p in paths:
        p = os.path.abspath(p)
        if is_recording(p):
            out.append(p)
        elif os.path.isdir(p):
            out += [os.path.join(p, n) for n in sorted(os.listdir(p)) if is_recording(os.path.join(p, n))]
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def params_from_settings(path):
    """A bfm.Params from the scrubber's settings file (the names it saves: back, fwd, delay_ms, source, axes (0 to 23), invert, pivot, vx, vy, vz, rmin, rmax, occlusion, debias, hang)."""
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    axes = int(s.get("axes", 0))
    if not 0 <= axes < len(AXES):
        raise ValueError(f"{path}: axes must be 0 to {len(AXES) - 1}")
    return bfm.Params(back=float(s.get("back", 1.0)), fwd=float(s.get("fwd", 0.0)), delay=float(s.get("delay_ms", 0.0)) / 1000.0,
                      source="gyro" if int(s.get("source", 0)) == 1 else "quat", axes=AXES[axes], invert=bool(s.get("invert", False)),
                      pivot_back=float(s.get("pivot", 0.0)), velocity=(float(s.get("vx", 0.0)), float(s.get("vy", 0.0)), float(s.get("vz", 0.0))),
                      rmin=float(s.get("rmin", 0.15)), rmax=float(s.get("rmax", 10.0)), occlusion=bool(s.get("occlusion", True)),
                      debias=bool(s.get("debias", False)), today_hang=float(s.get("hang", 0.2)))


def params_from_truth(folder):
    """The values a made-up recording was made with (truth.json).  The simulated IMU is mounted as imu_axes says: p_lidar = S p_imu."""
    path = os.path.join(folder, "truth.json")
    if not os.path.isfile(path):
        raise ValueError(f"{folder} has no truth.json: --truth works only on made-up recordings")
    with open(path, encoding="utf-8") as f:
        t = json.load(f)
    S = np.array(t["imu_axes"], float)
    return bfm.Params(delay=float(t["cam_latency_s"]) + float(t["net_floor_s"]), axes=S, pivot_back=float(t["pivot_back_m"]), velocity=tuple(t["velocity"]))


def pictures_to_write(rec, every, first, last):
    n = rec.n_photos()
    lo = max(1, first or 1)
    hi = min(n, last or n)
    if every <= 0:
        every = max(1, round(rec.report["picture_rate"] / 3.0))            # the scrubber's default: about 3 pictures a second
    return list(range(lo - 1, hi, every)), every


def export_one(folder, out_root, how, settings_file, every, first, last, again=False, log=print):
    t0 = time.time()
    target = rd_export.session_folder(os.path.join(out_root, os.path.basename(os.path.normpath(folder))))
    if os.path.isfile(os.path.join(target, "index.csv")) and not again:
        log(f"  already exported to {target}: skipped (delete that folder, or use --again, to export it again)")
        return {"folder": target, "written": 0, "skipped_no_image": 0, "already": True}
    rec = rd_session.Recording.load(folder)
    bf = bfm.Backfiller(rec)
    base = params_from_settings(settings_file) if settings_file else bfm.Params()
    if how == "truth":
        p = params_from_truth(folder)
        log("  settings: the values the made-up recording was made with (truth.json)")
    elif how == "settings":
        p = base
        log(f"  settings: from {settings_file}")
    else:
        res = rd_auto.auto_setup(bf, base)
        p = res.params
        log("  settings found from the recording:")
        for line in res.lines():
            log("    " + line)
    ks, every = pictures_to_write(rec, every, first, last)
    name = os.path.basename(os.path.normpath(folder))
    r = rd_export.export_samples(bf, p, ks, os.path.join(out_root, name), note=f"export_session.py, settings by {how}, every {every} pictures")
    log(f"  {r['written']} pictures written to {r['folder']} (every {every}; {r['skipped_no_image']} had no picture file)  [{time.time() - t0:.0f} s]")
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="+", help="recording folders, or folders that hold recordings")
    ap.add_argument("--out", default="sessions", help="folder the session folders are written into (default: sessions)")
    ap.add_argument("--every", type=int, default=0, help="write every Nth picture (default 0 = about 3 pictures a second, as the scrubber does)")
    ap.add_argument("--first", type=int, default=0, help="first picture number to write (default 1)")
    ap.add_argument("--last", type=int, default=0, help="last picture number to write (default: the last)")
    ap.add_argument("--again", action="store_true", help="export a recording again even when its session folder exists (the new one is written beside it as <name>_2)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--auto", action="store_true", help="find the settings from each recording (default)")
    g.add_argument("--settings", metavar="FILE", help="use the settings in this scrubber settings file (rd/rd_settings.json is the one last saved on the PC)")
    g.add_argument("--truth", action="store_true", help="use truth.json (made-up recordings only)")
    a = ap.parse_args(argv)
    how = "truth" if a.truth else "settings" if a.settings else "auto"
    recs = find_recordings(a.recordings)
    if not recs:
        print("No recording found: a recording is a folder with meta.json, frames.csv, udp.bin and frames/.")
        return 2
    os.makedirs(a.out, exist_ok=True)
    print(f"{len(recs)} recording(s) -> {os.path.abspath(a.out)}   settings: {how}")
    done = 0
    for i, folder in enumerate(recs, 1):
        print(f"[{i}/{len(recs)}] {os.path.basename(folder)}")
        try:
            export_one(folder, a.out, how, a.settings, a.every, a.first, a.last, a.again)
            done += 1
        except Exception as e:                      # noqa: BLE001  one bad recording does not stop the others
            print(f"  FAILED: {type(e).__name__}: {e}")
    print(f"done: {done} of {len(recs)} exported")
    return 0 if done == len(recs) else 1


if __name__ == "__main__":
    sys.exit(main())
