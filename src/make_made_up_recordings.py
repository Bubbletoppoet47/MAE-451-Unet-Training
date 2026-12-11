"""make_made_up_recordings.py - small MADE-UP recordings in exactly the format the Pi recorder writes, so every later step can be tried without real data.

Each recording is a simulated room (a textured wall with a slab in front of it) seen by a camera that turns, swings or walks, with a simulated Unitree L2 LiDAR packet stream and
IMU packets, the Pi's clock, a camera that lags, packets that arrive late and out of step.  The folder holds what the recorder writes (meta.json, frames.csv, frames/*.jpg, udp.bin) and
one extra file, truth.json, with the values it was made with (the real recorder never writes that file).

NOT REAL DATA.  A network trained on these pictures learns nothing about real scenes; they only show that the chain of steps works.

    python make_made_up_recordings.py --out recordings [--count 8] [--seconds 6] [--fps 8]
"""
import argparse  # command-line options
import os  # file paths and folders
import sys  # search path, exit code

# The folder this file is in.
HERE = os.path.dirname(os.path.abspath(__file__))
# Make the simulator in the rd folder importable.
sys.path.insert(0, os.path.join(HERE, "rd"))

# The room-and-LiDAR simulator (imported after the path set-up above).
import rd_sim  # noqa: E402

# The three kinds of camera motion, used in turn.
KINDS = ("swing", "rotate", "walk")


# The settings of recording number i.
def config_for(i, seconds, fps):
    """Recording number i (0, 1, 2 ...): a different motion, room depth and noise each, the same every time it is made."""
    # Recording 0, 1, 2, 3 ... get swing, rotate, walk, swing ...
    kind = KINDS[i % len(KINDS)]
    # Each recording differs a little (room depth, turn size and speed, seed) but is the same every time it is made.
    return rd_sim.SimConfig(kind=kind, seconds=float(seconds), fps=float(fps), seed=1 + i, room_depth=3.0 + (i * 0.7) % 3.5,
                            yaw_amp_deg=24.0 + (i * 5) % 17, yaw_hz=0.30 + 0.05 * (i % 4), pitch_amp_deg=5.0 + (i % 3) * 2.0,
                            pivot_back_m=0.6 if kind == "swing" else 0.0, velocity=(0.0, 0.0, 1.2) if kind == "walk" else (0.0, 0.0, 0.0))


# The program: make --count recordings.
def main(argv=None):
    # Command-line options; the docstring is the --help text.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Folder the recordings go in.
    ap.add_argument("--out", default="recordings", help="folder the recordings are made in (default: recordings)")
    # How many recordings to make.
    ap.add_argument("--count", type=int, default=8, help="how many recordings (default 8: enough for the Filter test's folds and test group)")
    # Length of each recording.
    ap.add_argument("--seconds", type=float, default=6.0, help="length of each (default 6)")
    # Pictures per second.
    ap.add_argument("--fps", type=float, default=8.0, help="pictures a second (default 8, the recorder's own default)")
    # Read the command line.
    a = ap.parse_args(argv)
    # Make the output folder if needed.
    os.makedirs(a.out, exist_ok=True)
    # Counts the recordings made in this run.
    made = 0
    # One recording per number.
    for i in range(a.count):
        # made_up_01, made_up_02 ...
        folder = os.path.join(a.out, f"made_up_{i + 1:02d}")
        # An existing recording is left alone, so running this twice is safe.
        if os.path.exists(os.path.join(folder, "meta.json")):
            print(f"{folder} is already there")
            continue
        # Settings for this recording.
        cfg = config_for(i, a.seconds, a.fps)
        # Simulate it and write the files.
        rd_sim.make_recording(folder, cfg)
        # Say what was made.
        print(f"made {folder}  ({cfg.kind}, room {cfg.room_depth:.1f} m, {int(cfg.seconds * cfg.fps) - 3} pictures)")
        # Count it.
        made += 1
    # Final summary, with a reminder that this is not real data.
    print(f"done: {made} new made-up recording(s) in {os.path.abspath(a.out)}   (NOT REAL DATA)")
    # Exit code 0 = success.
    return 0


# Only run when started as a program.
if __name__ == "__main__":
    # Pass main()'s result on as the exit code.
    sys.exit(main())
