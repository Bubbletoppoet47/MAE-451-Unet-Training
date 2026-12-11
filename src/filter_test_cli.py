"""filter_test_cli.py - the Filter test without the window: the same program (ft_run.py), the same results folder, started from the command line.

    python filter_test_cli.py datasets/dataset.zip --max-error 15
    python filter_test_cli.py datasets/dataset.zip --max-error 26 --folds 5 --rounds 2 --repeats 3 --epochs 50
    python filter_test_cli.py datasets/dataset.zip --small            (the made-up data: a few hundred pictures)

The settings that are not given are the window's defaults (filter_test/ft_core.py DEFAULTS): 5 folds, 2 rounds, 3 repeats of the final check, 3,000 training and 400 validation pictures
per network, 50 epochs, a Speck, 15 % of the pictures (whole recordings) kept as the test group, seed 1.  --trial uses one picture in 20, 3 folds, 1 repeat, 10 epochs.
It reads the dataset where it is.  Results go to  results/<date>_max<error>/  (summary.txt, summary.json, pictures.csv, rounds.csv, ... good_dataset/); the kept jobs to  work/.
Both folders are made in the folder this is started from, or in FILTERTEST_HOME.
"""
import argparse  # command-line options
import os  # file paths, environment variables
import sys  # search path, exit code
import time  # time stamp for the results folder name

# The folder this file is in, and the Filter test folder next to it.
HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.join(HERE, "filter_test")
# Make the Trainer's code and the Filter test code importable, once each.
for _p in (os.path.join(FT, "trainer_code"), FT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Settings, dataset reading and picture groups shared with the window.
import ft_core as fc  # noqa: E402
# The part that actually runs the Filter test (the window uses the same one).
import ft_run as fr  # noqa: E402


# Read the options, then run the Filter test without a window.
def main(argv=None):
    # Command-line options; the docstring is the --help text.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # The one required argument: the dataset zip (or an Annotator project folder).
    ap.add_argument("dataset", help="a dataset zip (make_dataset.py) or an Annotator project folder")
    # A picture counts as good when its median error is at or under this per cent.
    ap.add_argument("--max-error", type=float, default=None, help="a picture is good when its median error over its LiDAR dots is at or under this, per cent (default 26; 40 with --small)")
    # One whole-number option for each of these settings; the default shown is the window's default.
    for k in ("folds", "rounds", "repeats", "train_pictures", "val_pictures", "epochs", "seed", "batch", "imgsz", "cores"):
        # "train_pictures" becomes --train-pictures.
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=None, help=f"default {fc.DEFAULTS[k]}")
    # Share of the recordings kept apart as the final test group.
    ap.add_argument("--test-share", type=float, default=None, help=f"share of the pictures kept as the test group, per cent (default {fc.DEFAULTS['test_share']:g})")
    # Quick look at real data: far fewer pictures and epochs.
    ap.add_argument("--trial", action="store_true", help="a quick look at real data: one picture in 20, 3 folds, 1 repeat, 10 epochs")
    # Settings sized for the few hundred made-up pictures.
    ap.add_argument("--small", action="store_true", help="for a few hundred pictures (the made-up data): 3 folds, 1 repeat, 150 training and 40 validation pictures, 8 epochs, 96 pixels wide, a test group of 25 per cent, maximum error 40 per cent")
    # Skip writing the good pictures out as a new dataset.
    ap.add_argument("--no-export", action="store_true", help="do not write the good set as a dataset")
    # The Python that has PyTorch; it can differ from the one running this file.
    ap.add_argument("--python", default=os.environ.get("FILTERTEST_PYTHON", ""), help="the python.exe that has PyTorch (default: this one if it has, else a search)")
    # Where the results go.
    ap.add_argument("--out", default="", help="results folder (default: results/<date>_max<error>)")
    # Read the command line.
    a = ap.parse_args(argv)

    # The settings that were asked for; anything not set here gets the window's default later.
    s = {"max_error": 26.0, "export": not a.no_export}
    # --small: the made-up-data settings.
    if a.small:
        s.update({"max_error": 40.0, "folds": 3, "rounds": 2, "repeats": 1, "train_pictures": 150, "val_pictures": 40, "epochs": 8, "imgsz": 96, "test_share": 25.0, "cores": 2})
    # An explicit --max-error beats the --small value.
    if a.max_error is not None:
        s["max_error"] = a.max_error
    # --trial: use only one picture in 20 and a short run.
    if a.trial:
        s.update({"every": 20, "folds": 3, "repeats": 1, "train_pictures": 600, "val_pictures": 100, "epochs": 10})
    # Copy over each whole-number option that was actually given.
    for k in ("folds", "rounds", "repeats", "train_pictures", "val_pictures", "epochs", "seed", "batch", "imgsz", "cores"):
        # None means "not given", so the default stays.
        if getattr(a, k) is not None:
            s[k] = getattr(a, k)
    # Same for the test-group share.
    if a.test_share is not None:
        s["test_share"] = a.test_share
    # Fill in the defaults and keep every value in its allowed range.
    s = fc.clean_settings(s)

    # Read the dataset's index (the list of pictures).
    ds = fc.open_dataset(a.dataset)
    # Say what was found.
    print(ds["text"])
    # Keep every Nth picture if --trial asked for it.
    rows = fc.thin_rows(ds["rows"], s["every"])
    # Split the recordings into folds and a test group now, just to find out early if there are too few recordings.
    fc.make_groups(rows, s)                                              # says why when there are too few recordings
    # Find a Python that has PyTorch and say whether it has a GPU.
    info = fr.find_training_python(a.python or sys.executable, say=print)
    # No such Python: stop and say why.
    if not info.get("ok"):
        print("No Python with PyTorch was found: " + str(info.get("error")))
        # Exit code 2 = could not start.
        return 2
    # Say which Python and which device will do the training.
    print(f"training with {info['python']} (PyTorch {info['torch']}, " + (f"GPU {info['gpu']}" if info.get("cuda") else "no GPU: this will be slow") + ")")
    # Folder for results/ and work/: FILTERTEST_HOME if set, otherwise where the program was started.
    home = os.path.abspath(os.environ.get("FILTERTEST_HOME") or os.getcwd())
    # The results folder: results/<date>_max<error>, with _trial added for a quick run.
    out = a.out or os.path.join(home, "results", time.strftime("%Y%m%d_%H%M%S") + f"_max{s['max_error']:g}" + ("_trial" if s["every"] > 1 else ""))
    # Make it.
    os.makedirs(out, exist_ok=True)
    # Save the settings used, next to the results.
    fc.write_json(os.path.join(out, "settings.json"), s)
    # The object that starts one training job at a time in its own process, keeping its files in work/.
    launcher = fr.Launcher(os.path.join(home, "work"), info["python"], sites=info.get("sites"))
    # The Filter test itself: pictures, settings, results folder, how to start a job, where to print progress.
    runner = fr.Runner(rows, s, out, launcher.run, log=lambda t: print(t, flush=True), dataset_text=ds["text"])
    # Run everything (can take hours on real data).
    summary = runner.run()
    # Say where the results are.
    print(f"results in {out}")
    # Exit code 0 when it finished, 1 when it did not.
    return 0 if summary else 1


# Only run when started as a program.
if __name__ == "__main__":
    # Pass main()'s result on as the exit code.
    sys.exit(main())
