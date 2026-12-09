"""make_made_up_recordings.py - small MADE-UP recordings in exactly the format the Pi recorder writes, so every later step can be tried without real data.

Each recording is a simulated room (a textured wall with a slab in front of it) seen by a camera that turns, swings or walks, with a simulated Unitree L2 LiDAR packet stream and
IMU packets, the Pi's clock, a camera that lags, packets that arrive late and out of step.  The folder holds what the recorder writes (meta.json, frames.csv, frames/*.jpg, udp.bin) and
one extra file, truth.json, with the values it was made with (the real recorder never writes that file).

NOT REAL DATA.  A network trained on these pictures learns nothing about real scenes; they only show that the chain of steps works.

    python make_made_up_recordings.py --out recordings [--count 8] [--seconds 6] [--fps 8]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "rd"))

import rd_sim  # noqa: E402

KINDS = ("swing", "rotate", "walk")


def config_for(i, seconds, fps):
    """Recording number i (0, 1, 2 ...): a different motion, room depth and noise each, the same every time it is made."""
    kind = KINDS[i % len(KINDS)]
    return rd_sim.SimConfig(kind=kind, seconds=float(seconds), fps=float(fps), seed=1 + i, room_depth=3.0 + (i * 0.7) % 3.5,
                            yaw_amp_deg=24.0 + (i * 5) % 17, yaw_hz=0.30 + 0.05 * (i % 4), pitch_amp_deg=5.0 + (i % 3) * 2.0,
                            pivot_back_m=0.6 if kind == "swing" else 0.0, velocity=(0.0, 0.0, 1.2) if kind == "walk" else (0.0, 0.0, 0.0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="recordings", help="folder the recordings are made in (default: recordings)")
    ap.add_argument("--count", type=int, default=8, help="how many recordings (default 8: enough for the Filter test's folds and test group)")
    ap.add_argument("--seconds", type=float, default=6.0, help="length of each (default 6)")
    ap.add_argument("--fps", type=float, default=8.0, help="pictures a second (default 8, the recorder's own default)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    made = 0
    for i in range(a.count):
        folder = os.path.join(a.out, f"made_up_{i + 1:02d}")
        if os.path.exists(os.path.join(folder, "meta.json")):
            print(f"{folder} is already there")
            continue
        cfg = config_for(i, a.seconds, a.fps)
        rd_sim.make_recording(folder, cfg)
        print(f"made {folder}  ({cfg.kind}, room {cfg.room_depth:.1f} m, {int(cfg.seconds * cfg.fps) - 3} pictures)")
        made += 1
    print(f"done: {made} new made-up recording(s) in {os.path.abspath(a.out)}   (NOT REAL DATA)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
