"""filter_test_cli.py - the Filter test without the window: the same program (ft_run.py), the same results folder, started from the command line.

    python filter_test_cli.py datasets/dataset.zip --max-error 15
    python filter_test_cli.py datasets/dataset.zip --max-error 26 --folds 5 --rounds 2 --repeats 3 --epochs 50
    python filter_test_cli.py datasets/dataset.zip --small            (the made-up data: a few hundred pictures)

The settings that are not given are the window's defaults (filter_test/ft_core.py DEFAULTS): 5 folds, 2 rounds, 3 repeats of the final check, 3,000 training and 400 validation pictures
per network, 50 epochs, a Speck, 15 % of the pictures (whole recordings) kept as the test group, seed 1.  --trial uses one picture in 20, 3 folds, 1 repeat, 10 epochs.
It reads the dataset where it is.  Results go to  results/<date>_max<error>/  (summary.txt, summary.json, pictures.csv, rounds.csv, ... good_dataset/); the kept jobs to  work/.
Both folders are made in the folder this is started from, or in FILTERTEST_HOME.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.join(HERE, "filter_test")
for _p in (os.path.join(FT, "trainer_code"), FT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ft_core as fc  # noqa: E402
import ft_run as fr  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="a dataset zip (make_dataset.py) or an Annotator project folder")
    ap.add_argument("--max-error", type=float, default=None, help="a picture is good when its median error over its LiDAR dots is at or under this, per cent (default 26; 40 with --small)")
    for k in ("folds", "rounds", "repeats", "train_pictures", "val_pictures", "epochs", "seed", "batch", "imgsz", "cores"):
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=None, help=f"default {fc.DEFAULTS[k]}")
    ap.add_argument("--test-share", type=float, default=None, help=f"share of the pictures kept as the test group, per cent (default {fc.DEFAULTS['test_share']:g})")
    ap.add_argument("--trial", action="store_true", help="a quick look at real data: one picture in 20, 3 folds, 1 repeat, 10 epochs")
    ap.add_argument("--small", action="store_true", help="for a few hundred pictures (the made-up data): 3 folds, 1 repeat, 150 training and 40 validation pictures, 8 epochs, 96 pixels wide, a test group of 25 per cent, maximum error 40 per cent")
    ap.add_argument("--no-export", action="store_true", help="do not write the good set as a dataset")
    ap.add_argument("--python", default=os.environ.get("FILTERTEST_PYTHON", ""), help="the python.exe that has PyTorch (default: this one if it has, else a search)")
    ap.add_argument("--out", default="", help="results folder (default: results/<date>_max<error>)")
    a = ap.parse_args(argv)

    s = {"max_error": 26.0, "export": not a.no_export}
    if a.small:
        s.update({"max_error": 40.0, "folds": 3, "rounds": 2, "repeats": 1, "train_pictures": 150, "val_pictures": 40, "epochs": 8, "imgsz": 96, "test_share": 25.0, "cores": 2})
    if a.max_error is not None:
        s["max_error"] = a.max_error
    if a.trial:
        s.update({"every": 20, "folds": 3, "repeats": 1, "train_pictures": 600, "val_pictures": 100, "epochs": 10})
    for k in ("folds", "rounds", "repeats", "train_pictures", "val_pictures", "epochs", "seed", "batch", "imgsz", "cores"):
        if getattr(a, k) is not None:
            s[k] = getattr(a, k)
    if a.test_share is not None:
        s["test_share"] = a.test_share
    s = fc.clean_settings(s)

    ds = fc.open_dataset(a.dataset)
    print(ds["text"])
    rows = fc.thin_rows(ds["rows"], s["every"])
    fc.make_groups(rows, s)                                              # says why when there are too few recordings
    info = fr.find_training_python(a.python or sys.executable, say=print)
    if not info.get("ok"):
        print("No Python with PyTorch was found: " + str(info.get("error")))
        return 2
    print(f"training with {info['python']} (PyTorch {info['torch']}, " + (f"GPU {info['gpu']}" if info.get("cuda") else "no GPU: this will be slow") + ")")
    home = os.path.abspath(os.environ.get("FILTERTEST_HOME") or os.getcwd())
    out = a.out or os.path.join(home, "results", time.strftime("%Y%m%d_%H%M%S") + f"_max{s['max_error']:g}" + ("_trial" if s["every"] > 1 else ""))
    os.makedirs(out, exist_ok=True)
    fc.write_json(os.path.join(out, "settings.json"), s)
    launcher = fr.Launcher(os.path.join(home, "work"), info["python"], sites=info.get("sites"))
    runner = fr.Runner(rows, s, out, launcher.run, log=lambda t: print(t, flush=True), dataset_text=ds["text"])
    summary = runner.run()
    print(f"results in {out}")
    return 0 if summary else 1


if __name__ == "__main__":
    sys.exit(main())
