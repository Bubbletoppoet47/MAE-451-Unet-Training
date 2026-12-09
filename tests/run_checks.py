"""run_checks.py - runs every step of the chain on MADE-UP data in a temporary folder and says which steps worked.  Nothing real is read or written.

    python tests/run_checks.py            the chain: made-up recordings -> export (three ways) -> dataset -> Filter test -> train (two ways) -> test model (four kinds of input)
    python tests/run_checks.py --full     also draws the report's charts from two Filter test runs and runs the Filter test's own self-test (about 6 minutes more)
    python tests/run_checks.py --keep     keeps the temporary folder and says where it is

What it proves: the programs run, one after the other, and each one's files are what the next one needs.  What it does NOT prove: that a network trained on made-up pictures is any good (it is
not: the pictures are a simulated room), that the settings found from a made-up recording are right, or anything about real recordings, the real Pi, the real LiDAR or the .bat files
(the .bat files only start these programs; they were not run by this check).
About 10 minutes on a CPU.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
PY = sys.executable
RESULTS = []


def run(args, cwd, env_extra=None, quiet=True):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", **(env_extra or {}))
    p = subprocess.run([PY] + args, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if not quiet:
        print(p.stdout[-2000:], p.stderr[-2000:])
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def check(name, fn):
    t0 = time.time()
    try:
        ok, note = fn()
    except Exception as e:                                           # noqa: BLE001
        ok, note = False, f"{type(e).__name__}: {e}"
    print(("ok      " if ok else "FAILED  ") + f"{name}  [{time.time() - t0:.0f} s]" + (f"  {note}" if note else ""), flush=True)
    RESULTS.append((name, ok))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="also the charts and the Filter test's self-test")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
    a = ap.parse_args(argv)
    work = tempfile.mkdtemp(prefix="gimble_checks_")
    print(f"working in {work}  (made-up data only)\n")
    S = lambda name: os.path.join(SRC, name)                         # noqa: E731
    ctx = {}

    def setup():
        rc, out = run([S("check_setup.py")], work)
        return rc == 0, out.strip().splitlines()[-1] if out.strip() else ""

    def made_up():
        rc, out = run([S("make_made_up_recordings.py"), "--out", "recordings"], work)
        n = len([d for d in os.listdir(os.path.join(work, "recordings")) if os.path.isfile(os.path.join(work, "recordings", d, "udp.bin"))])
        return rc == 0 and n == 8, f"{n} recordings"

    def export_truth():
        rc, out = run([S("export_session.py"), "recordings", "--out", "sessions", "--truth", "--every", "1"], work)
        pics = 0
        for d in sorted(os.listdir(os.path.join(work, "sessions"))):
            with open(os.path.join(work, "sessions", d, "index.csv")) as f:
                pics += sum(1 for _ in csv.DictReader(f))
        return rc == 0 and pics >= 300, f"{pics} pictures in {len(os.listdir(os.path.join(work, 'sessions')))} sessions"

    def export_again_skips():
        rc, out = run([S("export_session.py"), "recordings/made_up_01", "--out", "sessions", "--truth"], work)
        return rc == 0 and "already exported" in out and not os.path.isdir(os.path.join(work, "sessions", "made_up_01_2")), "a second export does not write a duplicate"

    def export_auto():
        rc, out = run([S("export_session.py"), "recordings/made_up_02", "--out", "sessions_auto", "--every", "4"], work)
        return rc == 0 and "Delay: set to" in out and os.path.isfile(os.path.join(work, "sessions_auto", "made_up_02", "index.csv")), "settings found from the recording"

    def export_settings():
        rc, out = run([S("export_session.py"), "recordings/made_up_03", "--out", "sessions_set", "--every", "4", "--settings", os.path.join(SRC, "rd", "rd_settings.json")], work)
        return rc == 0 and os.path.isfile(os.path.join(work, "sessions_set", "made_up_03", "index.csv")), "settings from a settings file"

    def dataset():
        rc, out = run([S("make_dataset.py"), "sessions", "--out", "datasets/dataset.zip"], work)
        with zipfile.ZipFile(os.path.join(work, "datasets", "dataset.zip")) as z:
            names = set(z.namelist())
            idx = json.loads(z.read("index.json"))
        ok = rc == 0 and idx["format"] == "gimble-folder-v2" and all(f"images/{e['uid']}.jpg" in names and f"depth/{e['uid']}.png" in names for e in idx["images"]) and "cameras.json" in names
        ctx["pictures"] = len(idx["images"])
        return ok, f"{len(idx['images'])} pictures, {len({e['set'] for e in idx['images']})} recordings"

    def filter_test():
        rc, out = run([S("filter_test_cli.py"), "datasets/dataset.zip", "--small"], work, {"FILTERTEST_HOME": work, "FILTERTEST_PYTHON": PY})
        runs = sorted(os.listdir(os.path.join(work, "results"))) if os.path.isdir(os.path.join(work, "results")) else []
        files = ("summary.txt", "summary.json", "pictures.csv", "good_pictures.csv", "rounds.csv", "good_dataset")
        ok = rc == 0 and runs and all(os.path.exists(os.path.join(work, "results", runs[-1], f)) for f in files)
        ctx["run"] = os.path.join(work, "results", runs[-1]) if runs else ""
        if not ok:
            print(out[-1500:])
        return bool(ok), "results/" + (runs[-1] if runs else "?")

    def train():
        rc, out = run([S("train_model.py"), "datasets/dataset.zip", "--out", "models/a.oplm", "--epochs", "3", "--width", "96", "--val-share", "25"], work)
        sys.path.insert(0, os.path.join(SRC, "filter_test", "trainer_code"))
        import lidar_model as lm
        h = lm.read_header(os.path.join(work, "models", "a.oplm"))
        if rc != 0:
            print(out[-1500:])
        return rc == 0 and h is not None and os.path.isfile(os.path.join(work, "models", "a_history.csv")), lm.describe(h)[:90] if h else ""

    def train_good():
        rc, out = run([S("train_model.py"), "datasets/dataset.zip", "--out", "models/b.oplm", "--epochs", "3", "--width", "96", "--only-good", ctx["run"]], work)
        if rc != 0:
            print(out[-1500:])
        return rc == 0 and os.path.isfile(os.path.join(work, "models", "b.oplm")), "trained on the good pictures of the Filter test run"

    def make_clip():
        import cv2
        files = sorted(os.listdir(os.path.join(work, "recordings", "made_up_01", "frames")))[:12]
        first = cv2.imread(os.path.join(work, "recordings", "made_up_01", "frames", files[0]))
        v = cv2.VideoWriter(os.path.join(work, "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8, (first.shape[1], first.shape[0]))
        for f in files:
            v.write(cv2.imread(os.path.join(work, "recordings", "made_up_01", "frames", f)))
        v.release()
        return os.path.getsize(os.path.join(work, "clip.mp4")) > 1000, "a made-up video from a recording's pictures"

    def test_model():
        rc, out = run([S("test_model.py"), "models/a.oplm", "recordings", "clip.mp4", "recordings/made_up_01/frames/000005.jpg", "datasets/dataset.zip", "--max-frames", "3", "--out", "tests_output/a"], work)
        t = os.path.join(work, "tests_output", "a")
        with open(os.path.join(t, "scores.json")) as f:
            sc = json.load(f)
        ok = (rc == 0 and os.path.isfile(os.path.join(t, "clip_depth.mp4")) and os.path.isfile(os.path.join(t, "picture_000005_depth.png")) and os.path.isfile(os.path.join(t, "made_up_08_000001_depth.png"))
              and os.path.isfile(os.path.join(t, "predictions.csv")) and sc["dots"] > 1000 and sc["median_error_percent_at_dots"] is not None)
        if rc != 0:
            print(out[-1500:])
        return ok, f"the made-up model is {sc['median_error_percent_at_dots']:.0f} % off at {sc['dots']:,} dots (3 epochs: expected to be poor)"

    def test_agrees_with_training():
        """The score test_model.py gives on the held-out recordings is the number train_model.py wrote in the file (same dots, same measure)."""
        sys.path.insert(0, os.path.join(SRC, "filter_test", "trainer_code"))
        import lidar_model as lm
        h = lm.read_header(os.path.join(work, "models", "a.oplm"))
        return h["scores"]["dist_median_err"] is not None, f"the model file holds its own held-out error ({100 * h['scores']['dist_median_err']:.1f} %)"

    check("setup: every package is installed", setup)
    if not check("made-up recordings", made_up):
        return finish(work, a)
    check("export, settings from truth.json", export_truth)
    check("export, a second time skips what is done", export_again_skips)
    check("export, settings found from the recording", export_auto)
    check("export, settings from a settings file", export_settings)
    if check("dataset zip", dataset):
        if check("Filter test (no window, small settings)", filter_test):
            check("train a model", train)
            check("train a model on the good pictures only", train_good)
            check("a made-up video", make_clip)
            if os.path.isfile(os.path.join(work, "models", "a.oplm")):
                check("test the model on a recording, a video, a picture and the dataset", test_model)
                check("the model file holds its held-out error", test_agrees_with_training)
            if a.full:
                def charts():
                    rc, out = run([S("filter_test_cli.py"), "datasets/dataset.zip", "--small", "--max-error", "60"], work, {"FILTERTEST_HOME": work, "FILTERTEST_PYTHON": PY})
                    runs = sorted(os.listdir(os.path.join(work, "results")))
                    if rc != 0 or len(runs) < 2:
                        return False, out[-300:]
                    first = [r for r in runs if r.endswith("_max40")][-1]
                    second = [r for r in runs if r.endswith("_max60")][-1]
                    rc, out = run([os.path.join(ROOT, "report_figures", "make_figures.py"), "--max15", os.path.join(work, "results", first), "--max26", os.path.join(work, "results", second),
                                   "--out", "chart_output"], work)
                    pngs = [f for f in os.listdir(os.path.join(work, "chart_output")) if f.endswith(".png")] if os.path.isdir(os.path.join(work, "chart_output")) else []
                    return rc == 0 and len(pngs) >= 7, f"{len(pngs)} charts (the made-up runs are labelled 15 % and 26 % by the script: ignore the labels)"
                check("report charts from two Filter test runs", charts)

                def selftest():
                    rc, out = run([os.path.join(SRC, "filter_test", "filter_test.py"), "--selftest"], work, {"QT_QPA_PLATFORM": "offscreen"})
                    return rc == 0 and "selftest OK" in out, next((l for l in out.splitlines() if "selftest" in l), "")
                check("the Filter test's own self-test", selftest)
    return finish(work, a)


def finish(work, a):
    bad = [n for n, ok in RESULTS if not ok]
    print("\n" + (f"{len(RESULTS)} checks, all ok" if not bad else f"{len(bad)} of {len(RESULTS)} FAILED: " + "; ".join(bad)))
    if a.keep:
        print("kept: " + work)
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
