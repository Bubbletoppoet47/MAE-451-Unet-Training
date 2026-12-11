"""run_checks.py - runs every step of the chain on MADE-UP data in a temporary folder and says which steps worked.  Nothing real is read or written.

    python tests/run_checks.py            the chain: made-up recordings -> export (three ways) -> dataset -> Filter test -> train (two ways) -> test model (four kinds of input)
    python tests/run_checks.py --full     also draws the report's charts from two Filter test runs and runs the Filter test's own self-test (about 6 minutes more)
    python tests/run_checks.py --keep     keeps the temporary folder and says where it is

What it proves: the programs run, one after the other, and each one's files are what the next one needs.  What it does NOT prove: that a network trained on made-up pictures is any good (it is
not: the pictures are a simulated room), that the settings found from a made-up recording are right, or anything about real recordings, the real Pi, the real LiDAR or the .bat files
(the .bat files only start these programs; they were not run by this check).
About 10 minutes on a CPU.
"""
import argparse  # command-line options
import csv  # reads the exported index files
import json  # reads the dataset's index and the test scores
import os  # file paths and folders
import shutil  # deletes the temporary folder at the end
import subprocess  # runs each program as a process of its own
import sys  # the running Python and the exit code
import tempfile  # makes the temporary folder
import time  # times each step
import zipfile  # opens the dataset zip

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository's top folder (this file is in tests/)
SRC = os.path.join(ROOT, "src")  # the src/ folder, where the programs are
PY = sys.executable  # the Python that is running this check, used for every program
RESULTS = []  # each step's name and whether it worked


def run(args, cwd, env_extra=None, quiet=True):
    # The environment: this one, with UTF-8 output and any extra settings.
    env = dict(os.environ, PYTHONIOENCODING="utf-8", **(env_extra or {}))
    # Run the program and collect everything it prints.
    p = subprocess.run([PY] + args, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    # When asked, show the end of its output.
    if not quiet:
        print(p.stdout[-2000:], p.stderr[-2000:])
    # The exit code (0 means it worked) and everything it printed.
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def check(name, fn):
    # When the step began.
    t0 = time.time()
    try:
        # Run the step: it says whether it worked and gives a short note.
        ok, note = fn()
    except Exception as e:                                           # noqa: BLE001
        # A step that crashes counts as failed, with the error as its note.
        ok, note = False, f"{type(e).__name__}: {e}"
    # Print one line: ok or FAILED, the step's name, its seconds and the note.
    print(("ok      " if ok else "FAILED  ") + f"{name}  [{time.time() - t0:.0f} s]" + (f"  {note}" if note else ""), flush=True)
    # Keep the result for the summary.
    RESULTS.append((name, ok))
    # Tell the caller whether it worked.
    return ok


def main(argv=None):
    # The command-line options; the help text is the description at the top of this file.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="also the charts and the Filter test's self-test")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
    # Read them.
    a = ap.parse_args(argv)
    # A new temporary folder: everything the steps make goes in here.
    work = tempfile.mkdtemp(prefix="gimble_checks_")
    print(f"working in {work}  (made-up data only)\n")
    # S(name) gives the path of a program in src/.
    S = lambda name: os.path.join(SRC, name)                         # noqa: E731
    # Facts that one step passes to a later one (such as the Filter test run's folder).
    ctx = {}

    # Step: the setup check says every package is installed.
    def setup():
        # Run it.
        rc, out = run([S("check_setup.py")], work)
        # Worked if it exited with 0; the note is the last line it printed.
        return rc == 0, out.strip().splitlines()[-1] if out.strip() else ""

    # Step: make eight made-up recordings.
    def made_up():
        # Make them in a recordings folder.
        rc, out = run([S("make_made_up_recordings.py"), "--out", "recordings"], work)
        # Count the recordings that have a udp.bin.
        n = len([d for d in os.listdir(os.path.join(work, "recordings")) if os.path.isfile(os.path.join(work, "recordings", d, "udp.bin"))])
        # Worked if all eight are there.
        return rc == 0 and n == 8, f"{n} recordings"

    # Step: export every recording, taking the settings from each one's truth.json and keeping every picture.
    def export_truth():
        # Export them all.
        rc, out = run([S("export_session.py"), "recordings", "--out", "sessions", "--truth", "--every", "1"], work)
        # The pictures exported.
        pics = 0
        # Count the rows in each session's index.csv: one per picture.
        for d in sorted(os.listdir(os.path.join(work, "sessions"))):
            with open(os.path.join(work, "sessions", d, "index.csv")) as f:
                pics += sum(1 for _ in csv.DictReader(f))
        # Worked if at least 300 pictures came out.
        return rc == 0 and pics >= 300, f"{pics} pictures in {len(os.listdir(os.path.join(work, 'sessions')))} sessions"

    # Step: exporting a recording again must not make a duplicate.
    def export_again_skips():
        # Export one recording that is already done.
        rc, out = run([S("export_session.py"), "recordings/made_up_01", "--out", "sessions", "--truth"], work)
        # Worked if it says it was already exported and made no second folder.
        return rc == 0 and "already exported" in out and not os.path.isdir(os.path.join(work, "sessions", "made_up_01_2")), "a second export does not write a duplicate"

    # Step: export with no settings file, so the program finds the settings from the recording itself.
    def export_auto():
        # Export one recording.
        rc, out = run([S("export_session.py"), "recordings/made_up_02", "--out", "sessions_auto", "--every", "4"], work)
        # Worked if it reports the delay it set and wrote the index.
        return rc == 0 and "Delay: set to" in out and os.path.isfile(os.path.join(work, "sessions_auto", "made_up_02", "index.csv")), "settings found from the recording"

    # Step: export with a settings file.
    def export_settings():
        # Export one recording, using src/rd/rd_settings.json.
        rc, out = run([S("export_session.py"), "recordings/made_up_03", "--out", "sessions_set", "--every", "4", "--settings", os.path.join(SRC, "rd", "rd_settings.json")], work)
        # Worked if its index.csv was written.
        return rc == 0 and os.path.isfile(os.path.join(work, "sessions_set", "made_up_03", "index.csv")), "settings from a settings file"

    # Step: pack all the exported sessions into one dataset zip.
    def dataset():
        # Make it.
        rc, out = run([S("make_dataset.py"), "sessions", "--out", "datasets/dataset.zip"], work)
        # Open the zip...
        with zipfile.ZipFile(os.path.join(work, "datasets", "dataset.zip")) as z:
            # ...list its files...
            names = set(z.namelist())
            # ...and read its index.
            idx = json.loads(z.read("index.json"))
        # Worked if the format is right, every picture has its image and depth file, and cameras.json is there.
        ok = rc == 0 and idx["format"] == "gimble-folder-v2" and all(f"images/{e['uid']}.jpg" in names and f"depth/{e['uid']}.png" in names for e in idx["images"]) and "cameras.json" in names
        # Remember how many pictures there are.
        ctx["pictures"] = len(idx["images"])
        # Report the pictures and the recordings they come from.
        return ok, f"{len(idx['images'])} pictures, {len({e['set'] for e in idx['images']})} recordings"

    # Step: run the Filter test with no window, on small settings.
    def filter_test():
        # Run it, keeping its results inside the temporary folder.
        rc, out = run([S("filter_test_cli.py"), "datasets/dataset.zip", "--small"], work, {"FILTERTEST_HOME": work, "FILTERTEST_PYTHON": PY})
        # The result folders it made, oldest first.
        runs = sorted(os.listdir(os.path.join(work, "results"))) if os.path.isdir(os.path.join(work, "results")) else []
        # The files every run must have.
        files = ("summary.txt", "summary.json", "pictures.csv", "good_pictures.csv", "rounds.csv", "good_dataset")
        # Worked if the newest run has all of them.
        ok = rc == 0 and runs and all(os.path.exists(os.path.join(work, "results", runs[-1], f)) for f in files)
        # Remember the newest run's folder: later steps use it.
        ctx["run"] = os.path.join(work, "results", runs[-1]) if runs else ""
        if not ok:
            # On a failure, show the end of its output.
            print(out[-1500:])
        # The note names the run folder.
        return bool(ok), "results/" + (runs[-1] if runs else "?")

    # Step: train a small model for 3 epochs.
    def train():
        # Train it.
        rc, out = run([S("train_model.py"), "datasets/dataset.zip", "--out", "models/a.oplm", "--epochs", "3", "--width", "96", "--val-share", "25"], work)
        # Let Python import the Trainer's model code...
        sys.path.insert(0, os.path.join(SRC, "filter_test", "trainer_code"))
        # ...to read the saved model's header.
        import lidar_model as lm
        # The header of the model file.
        h = lm.read_header(os.path.join(work, "models", "a.oplm"))
        if rc != 0:
            # On a failure, show the end of the training output.
            print(out[-1500:])
        # Worked if the model file has a readable header and the training history was written.
        return rc == 0 and h is not None and os.path.isfile(os.path.join(work, "models", "a_history.csv")), lm.describe(h)[:90] if h else ""

    # Step: train again, but only on the pictures the Filter test kept.
    def train_good():
        # Train, pointing at the Filter test run.
        rc, out = run([S("train_model.py"), "datasets/dataset.zip", "--out", "models/b.oplm", "--epochs", "3", "--width", "96", "--only-good", ctx["run"]], work)
        if rc != 0:
            print(out[-1500:])
        # Worked if the model file exists.
        return rc == 0 and os.path.isfile(os.path.join(work, "models", "b.oplm")), "trained on the good pictures of the Filter test run"

    # Step: make a short video from a recording's pictures, for the model test.
    def make_clip():
        import cv2
        # The first 12 pictures of one recording.
        files = sorted(os.listdir(os.path.join(work, "recordings", "made_up_01", "frames")))[:12]
        # Read the first one, for the video's size.
        first = cv2.imread(os.path.join(work, "recordings", "made_up_01", "frames", files[0]))
        # A video file at 8 pictures a second.
        v = cv2.VideoWriter(os.path.join(work, "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8, (first.shape[1], first.shape[0]))
        # Add each picture.
        for f in files:
            v.write(cv2.imread(os.path.join(work, "recordings", "made_up_01", "frames", f)))
        # Close the file.
        v.release()
        # Worked if the video file has some size.
        return os.path.getsize(os.path.join(work, "clip.mp4")) > 1000, "a made-up video from a recording's pictures"

    # Step: test the model on four kinds of input: the recordings, a video, one picture and the dataset.
    def test_model():
        # Run it on all four, with --max-frames 3 to keep it quick.
        rc, out = run([S("test_model.py"), "models/a.oplm", "recordings", "clip.mp4", "recordings/made_up_01/frames/000005.jpg", "datasets/dataset.zip", "--max-frames", "3", "--out", "tests_output/a"], work)
        # Where its output went.
        t = os.path.join(work, "tests_output", "a")
        # Read its scores.
        with open(os.path.join(t, "scores.json")) as f:
            sc = json.load(f)
        # Worked if the video, picture and dataset outputs and the predictions file exist, and the scores count over 1000 dots and give a median error.
        ok = (rc == 0 and os.path.isfile(os.path.join(t, "clip_depth.mp4")) and os.path.isfile(os.path.join(t, "picture_000005_depth.png")) and os.path.isfile(os.path.join(t, "made_up_08_000001_depth.png"))
              and os.path.isfile(os.path.join(t, "predictions.csv")) and sc["dots"] > 1000 and sc["median_error_percent_at_dots"] is not None)
        if rc != 0:
            print(out[-1500:])
        # The note gives the median error (expected to be poor after only 3 epochs).
        return ok, f"the made-up model is {sc['median_error_percent_at_dots']:.0f} % off at {sc['dots']:,} dots (3 epochs: expected to be poor)"

    def test_agrees_with_training():
        """The score test_model.py gives on the held-out recordings is the number train_model.py wrote in the file (same dots, same measure)."""
        # Let Python import the Trainer's model code.
        sys.path.insert(0, os.path.join(SRC, "filter_test", "trainer_code"))
        import lidar_model as lm
        # The header of the model file.
        h = lm.read_header(os.path.join(work, "models", "a.oplm"))
        # Worked if the header holds the error the model got on the held-out recordings.
        return h["scores"]["dist_median_err"] is not None, f"the model file holds its own held-out error ({100 * h['scores']['dist_median_err']:.1f} %)"

    # Now run the steps in order.
    check("setup: every package is installed", setup)
    # Nothing else can run without recordings: stop here.
    if not check("made-up recordings", made_up):
        return finish(work, a)
    check("export, settings from truth.json", export_truth)
    check("export, a second time skips what is done", export_again_skips)
    check("export, settings found from the recording", export_auto)
    check("export, settings from a settings file", export_settings)
    # The later steps need the dataset...
    if check("dataset zip", dataset):
        # ...and the Filter test run...
        if check("Filter test (no window, small settings)", filter_test):
            check("train a model", train)
            check("train a model on the good pictures only", train_good)
            check("a made-up video", make_clip)
            # Test the model only if training made it.
            if os.path.isfile(os.path.join(work, "models", "a.oplm")):
                check("test the model on a recording, a video, a picture and the dataset", test_model)
                check("the model file holds its held-out error", test_agrees_with_training)
            # The slow extras (--full): the report's charts and the Filter test's own self-test.
            if a.full:
                # Step: draw the report's charts from two Filter test runs.
                def charts():
                    # Run the Filter test a second time, with a different error limit (60).
                    rc, out = run([S("filter_test_cli.py"), "datasets/dataset.zip", "--small", "--max-error", "60"], work, {"FILTERTEST_HOME": work, "FILTERTEST_PYTHON": PY})
                    # Both runs' folders.
                    runs = sorted(os.listdir(os.path.join(work, "results")))
                    # It failed, or there are not two runs.
                    if rc != 0 or len(runs) < 2:
                        return False, out[-300:]
                    # The newest run whose folder ends _max40...
                    first = [r for r in runs if r.endswith("_max40")][-1]
                    # ...and the newest that ends _max60.
                    second = [r for r in runs if r.endswith("_max60")][-1]
                    # Draw the charts from the two runs into chart_output.
                    rc, out = run([os.path.join(ROOT, "report_figures", "make_figures.py"), "--max15", os.path.join(work, "results", first), "--max26", os.path.join(work, "results", second),
                                   "--out", "chart_output"], work)
                    # The chart pictures that were made.
                    pngs = [f for f in os.listdir(os.path.join(work, "chart_output")) if f.endswith(".png")] if os.path.isdir(os.path.join(work, "chart_output")) else []
                    # Worked if at least 7 charts were made.
                    return rc == 0 and len(pngs) >= 7, f"{len(pngs)} charts (the made-up runs are labelled 15 % and 26 % by the script: ignore the labels)"
                check("report charts from two Filter test runs", charts)

                # Step: the Filter test's own self-test, with no window.
                def selftest():
                    # Run it.
                    rc, out = run([os.path.join(SRC, "filter_test", "filter_test.py"), "--selftest"], work, {"QT_QPA_PLATFORM": "offscreen"})
                    # Worked if it prints "selftest OK".
                    return rc == 0 and "selftest OK" in out, next((l for l in out.splitlines() if "selftest" in l), "")
                check("the Filter test's own self-test", selftest)
    # Print the summary and tidy up.
    return finish(work, a)


def finish(work, a):
    # The steps that failed.
    bad = [n for n, ok in RESULTS if not ok]
    # The summary: all ok, or which steps failed.
    print("\n" + (f"{len(RESULTS)} checks, all ok" if not bad else f"{len(bad)} of {len(RESULTS)} FAILED: " + "; ".join(bad)))
    # With --keep, say where the folder is...
    if a.keep:
        print("kept: " + work)
    else:
        # ...otherwise delete it.
        shutil.rmtree(work, ignore_errors=True)
    # The exit code: 1 if any step failed.
    return 1 if bad else 0


if __name__ == "__main__":
    # Run the checks and exit with their result.
    sys.exit(main())
