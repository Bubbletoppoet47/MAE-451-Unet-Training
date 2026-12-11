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
import argparse  # command-line options
import json  # reads settings.json / truth.json
import os  # file paths and folders
import sys  # search path, exit code
import time  # times each export

# The folder this file is in.
HERE = os.path.dirname(os.path.abspath(__file__))
# Make the helper modules in the rd folder importable.
sys.path.insert(0, os.path.join(HERE, "rd"))

# numpy: arrays and matrices.
import numpy as np  # noqa: E402

# Finds the best settings from a recording by itself.
import rd_auto  # noqa: E402
# "Backfill": moves each LiDAR dot to the moment of the picture it belongs to.
import rd_backfill as bfm  # noqa: E402
# Writes the session folders.
import rd_export  # noqa: E402
# File names and layout of a recording.
import rd_format as fmt  # noqa: E402
# Rotation helpers (the 24 ways an IMU can be mounted).
import rd_rot as rot  # noqa: E402
# Opens a recording from its folder.
import rd_session  # noqa: E402

# The 24 possible mountings of the IMU, numbered 0 to 23.
AXES = rot.axes_24()


# A recording folder has a meta.json and a frames.csv.
def is_recording(folder):
    # True only if both are there.
    return os.path.isfile(os.path.join(folder, fmt.META_FILE)) and os.path.isfile(os.path.join(folder, fmt.FRAMES_CSV))


# Turn the folders the user gave into a list of recording folders.
def find_recordings(paths):
    """Folders given directly that are recordings, plus the recordings inside folders that are not."""
    # The recordings found so far.
    out = []
    # Each path may be a recording or a folder that holds recordings.
    for p in paths:
        # Full path, so the same folder is never listed twice.
        p = os.path.abspath(p)
        # The path is a recording: take it.
        if is_recording(p):
            out.append(p)
        # Otherwise look one level down, in name order.
        elif os.path.isdir(p):
            out += [os.path.join(p, n) for n in sorted(os.listdir(p)) if is_recording(os.path.join(p, n))]
    # Remove duplicates but keep the order.
    seen, uniq = set(), []
    # Walk the list once...
    for p in out:
        # ...and keep only the first time each folder appears.
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    # The recording folders, each once.
    return uniq


# Read the scrubber's settings file into the object the backfill code uses.
def params_from_settings(path):
    """A bfm.Params from the scrubber's settings file (the names it saves: back, fwd, delay_ms, source, axes (0 to 23), invert, pivot, vx, vy, vz, rmin, rmax, occlusion, debias, hang)."""
    # The settings file is JSON.
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    # Which of the 24 IMU mountings (0 to 23).
    axes = int(s.get("axes", 0))
    # Reject a number outside that range.
    if not 0 <= axes < len(AXES):
        raise ValueError(f"{path}: axes must be 0 to {len(AXES) - 1}")
    # Each setting from the file, with a default when the file leaves it out (delay is stored in ms, used in s).
    return bfm.Params(back=float(s.get("back", 1.0)), fwd=float(s.get("fwd", 0.0)), delay=float(s.get("delay_ms", 0.0)) / 1000.0,
                      source="gyro" if int(s.get("source", 0)) == 1 else "quat", axes=AXES[axes], invert=bool(s.get("invert", False)),
                      pivot_back=float(s.get("pivot", 0.0)), velocity=(float(s.get("vx", 0.0)), float(s.get("vy", 0.0)), float(s.get("vz", 0.0))),
                      rmin=float(s.get("rmin", 0.15)), rmax=float(s.get("rmax", 10.0)), occlusion=bool(s.get("occlusion", True)),
                      debias=bool(s.get("debias", False)), today_hang=float(s.get("hang", 0.2)))


# The values a made-up recording was created with.
def params_from_truth(folder):
    """The values a made-up recording was made with (truth.json).  The simulated IMU is mounted as imu_axes says: p_lidar = S p_imu."""
    # truth.json is written only by make_made_up_recordings.py.
    path = os.path.join(folder, "truth.json")
    # A real recording has none: say so.
    if not os.path.isfile(path):
        raise ValueError(f"{folder} has no truth.json: --truth works only on made-up recordings")
    # Read it.
    with open(path, encoding="utf-8") as f:
        t = json.load(f)
    # The simulated IMU mounting as a 3x3 matrix.
    S = np.array(t["imu_axes"], float)
    # Total delay = camera latency + network floor; the rest comes straight from the file.
    return bfm.Params(delay=float(t["cam_latency_s"]) + float(t["net_floor_s"]), axes=S, pivot_back=float(t["pivot_back_m"]), velocity=tuple(t["velocity"]))


# Which pictures of a recording to export.
def pictures_to_write(rec, every, first, last):
    # How many pictures the recording has.
    n = rec.n_photos()
    # First picture to write (1 if not given).
    lo = max(1, first or 1)
    # Last picture to write (the last one if not given).
    hi = min(n, last or n)
    # "Every Nth" not given:...
    if every <= 0:
        # ...use about three pictures a second, as the scrubber does.
        every = max(1, round(rec.report["picture_rate"] / 3.0))            # the scrubber's default: about 3 pictures a second
    # The picture indexes to write (counted from 0), and the step that was used.
    return list(range(lo - 1, hi, every)), every


# Export a single recording to a session folder.
def export_one(folder, out_root, how, settings_file, every, first, last, again=False, log=print):
    # Start the clock.
    t0 = time.time()
    # The session folder this recording will be written to.
    target = rd_export.session_folder(os.path.join(out_root, os.path.basename(os.path.normpath(folder))))
    # It was already exported and --again was not given...
    if os.path.isfile(os.path.join(target, "index.csv")) and not again:
        # ...so say so and leave it alone.
        log(f"  already exported to {target}: skipped (delete that folder, or use --again, to export it again)")
        # A result that shows nothing was written.
        return {"folder": target, "written": 0, "skipped_no_image": 0, "already": True}
    # Open the recording: pictures, LiDAR packets and IMU packets.
    rec = rd_session.Recording.load(folder)
    # The object that moves LiDAR dots to the moment of each picture.
    bf = bfm.Backfiller(rec)
    # Starting settings: from the settings file if one was given, else the defaults.
    base = params_from_settings(settings_file) if settings_file else bfm.Params()
    # Case 1: use the values the made-up recording was made with.
    if how == "truth":
        p = params_from_truth(folder)
        log("  settings: the values the made-up recording was made with (truth.json)")
    # Case 2: use the settings file as it is.
    elif how == "settings":
        p = base
        log(f"  settings: from {settings_file}")
    # Case 3 (the default): search for the settings in the recording itself.
    else:
        # The same automatic search the scrubber runs when it opens a recording.
        res = rd_auto.auto_setup(bf, base)
        # The settings it found.
        p = res.params
        # Show what it found.
        log("  settings found from the recording:")
        for line in res.lines():
            log("    " + line)
    # Which pictures to write.
    ks, every = pictures_to_write(rec, every, first, last)
    # The recording's name, used as the session's name.
    name = os.path.basename(os.path.normpath(folder))
    # Write the pictures, depth pictures and LiDAR points, using the chosen settings.
    r = rd_export.export_samples(bf, p, ks, os.path.join(out_root, name), note=f"export_session.py, settings by {how}, every {every} pictures")
    # Say how many pictures were written and how long it took.
    log(f"  {r['written']} pictures written to {r['folder']} (every {every}; {r['skipped_no_image']} had no picture file)  [{time.time() - t0:.0f} s]")
    # The export's result.
    return r


# Export every recording that was named.
def main(argv=None):
    # Command-line options; the docstring is the --help text.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # One or more recording folders, or folders that hold recordings.
    ap.add_argument("recordings", nargs="+", help="recording folders, or folders that hold recordings")
    # Folder the session folders go into.
    ap.add_argument("--out", default="sessions", help="folder the session folders are written into (default: sessions)")
    # Write every Nth picture.
    ap.add_argument("--every", type=int, default=0, help="write every Nth picture (default 0 = about 3 pictures a second, as the scrubber does)")
    # First picture number to write.
    ap.add_argument("--first", type=int, default=0, help="first picture number to write (default 1)")
    # Last picture number to write.
    ap.add_argument("--last", type=int, default=0, help="last picture number to write (default: the last)")
    # Export again even if the session folder already exists.
    ap.add_argument("--again", action="store_true", help="export a recording again even when its session folder exists (the new one is written beside it as <name>_2)")
    # Only one of the next three can be given.
    g = ap.add_mutually_exclusive_group()
    # Find the settings from each recording (the default).
    g.add_argument("--auto", action="store_true", help="find the settings from each recording (default)")
    # Use a scrubber settings file.
    g.add_argument("--settings", metavar="FILE", help="use the settings in this scrubber settings file (rd/rd_settings.json is the one last saved on the PC)")
    # Use truth.json (made-up recordings only).
    g.add_argument("--truth", action="store_true", help="use truth.json (made-up recordings only)")
    # Read the command line.
    a = ap.parse_args(argv)
    # Which of the three ways to get the settings was chosen.
    how = "truth" if a.truth else "settings" if a.settings else "auto"
    # Look for the recording folders.
    recs = find_recordings(a.recordings)
    # None found: say what a recording looks like and stop.
    if not recs:
        print("No recording found: a recording is a folder with meta.json, frames.csv, udp.bin and frames/.")
        # Exit code 2 = nothing to do.
        return 2
    # Make the output folder if needed.
    os.makedirs(a.out, exist_ok=True)
    # Say what is about to happen.
    print(f"{len(recs)} recording(s) -> {os.path.abspath(a.out)}   settings: {how}")
    # Counts the recordings exported successfully.
    done = 0
    # One recording at a time.
    for i, folder in enumerate(recs, 1):
        # Progress line.
        print(f"[{i}/{len(recs)}] {os.path.basename(folder)}")
        # Wrap each export so one bad recording does not stop the rest.
        try:
            # Do the export.
            export_one(folder, a.out, how, a.settings, a.every, a.first, a.last, a.again)
            # Count it.
            done += 1
        # Any error is reported and the loop moves on.
        except Exception as e:                      # noqa: BLE001  one bad recording does not stop the others
            # Say what went wrong.
            print(f"  FAILED: {type(e).__name__}: {e}")
    # Final count.
    print(f"done: {done} of {len(recs)} exported")
    # Exit code 0 when everything worked, 1 if any recording failed.
    return 0 if done == len(recs) else 1


# Only run when started as a program.
if __name__ == "__main__":
    # Pass main()'s result on as the exit code.
    sys.exit(main())
