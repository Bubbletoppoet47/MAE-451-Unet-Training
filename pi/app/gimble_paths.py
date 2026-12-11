"""
gimble_paths.py - the one place that says where things are on the Gimble drive.

    Gimble_Pi/
        Gimble.desktop, Record data.desktop, Test model.desktop, Record RD data.desktop     double-click to start
        Calibrate Camera.desktop      double-click to calibrate the lens and the LiDAR alignment (the only way in to calibration)
        app/                 the programs (this folder)
        settings/            camera and LiDAR calibration, the target layout, the dot range
        model/               the model Test model runs: gimble_model.onnx + gimble_model.json   (OpenPara sends it here)
        dataset/             recordings of Record data (camera + LiDAR), one folder per session
        test_videos/         videos recorded in Test model, with the predictions drawn in, and a table of them
        calibration_data/    what the calibration captured
        logs/                gimble_log.txt

Every program asks here, so nothing else has a folder name written into it.
"""
import os  # file paths
import shutil  # copies a file
import sys  # stops a program with a message

APP = os.path.dirname(os.path.abspath(__file__))  # the app/ folder, where this file is
ROOT = os.path.dirname(APP) if os.path.basename(APP).lower() == "app" else APP  # the drive's main folder: one up from app/ (or app/ itself if it is not called app)
SETTINGS = os.path.join(ROOT, "settings")  # calibration and settings files
MODEL = os.path.join(ROOT, "model")  # the model that Test model runs
MODEL_FILE = os.path.join(MODEL, "gimble_model.onnx")  # the model file itself (ONNX)
DATASET = os.path.join(ROOT, "dataset")  # Record data recordings, one folder per session
TEST_VIDEOS = os.path.join(ROOT, "test_videos")  # videos recorded in Test model
CALIBRATION = os.path.join(ROOT, "calibration_data")  # what the calibration captured
LOGS = os.path.join(ROOT, "logs")  # the log folder
LOG_FILE = os.path.join(LOGS, "gimble_log.txt")  # the log file
VERSION_FILE = os.path.join(APP, "VERSION")  # a small file that holds the app's version


def version():
    try:
        with open(VERSION_FILE, encoding="utf-8") as f:
            # The version text, without spaces round it.
            return f.read().strip()
    except OSError:
        # There is no VERSION file: a question mark.
        return "?"


def setting(name):
    """The path of a settings / calibration file: settings/<name>.  A file that still lies in the main folder from before the tidy-up
    is copied over the first time, so a calibration is never lost by the move."""
    # Where the file is now (settings/) and where it used to be (the main folder).
    new, old = os.path.join(SETTINGS, name), os.path.join(ROOT, name)
    # Only the old copy exists: copy it across.
    if not os.path.exists(new) and os.path.exists(old):
        try:
            # Make settings/ if it is not there.
            os.makedirs(SETTINGS, exist_ok=True)
            # Copy it, keeping its dates.
            shutil.copy2(old, new)
        except OSError:
            # It could not be copied: keep using the old one.
            return old
    # The path inside settings/.
    return new


def ensure():
    """Makes the folders the programs write to (never the recordings: those are made when one starts)."""
    # The two folders that programs write to.
    for d in (SETTINGS, LOGS):
        try:
            # Make it if it is not there.
            os.makedirs(d, exist_ok=True)
        except OSError:
            # It could not be made: carry on.
            pass


# ---- Calibration (the lens and the LiDAR alignment) is started from ONE place: Calibrate Camera.desktop (gimble_calibrate.py).
# That program starts the calibration programs with this variable set; every other program of the drive (the start screen,
# Record data, Test model, Record RD data) has no way into calibration, and the calibration programs refuse to start without it.
CALIBRATION_ENV = "GIMBLE_CALIBRATION"  # the name of the variable that Calibrate Camera sets
CALIBRATION_TOKEN = "launcher"  # the value the variable must have
CALIBRATION_REFUSAL = "Calibration is started from 'Calibrate Camera' on the drive (double-click Calibrate Camera.desktop)."  # what a program says when it was not started by Calibrate Camera


def calibration_allowed(env=None):
    """True only inside a program that Calibrate Camera started."""
    # Use the environment given (for tests), else the real one; true only when the variable has the right value.
    return (os.environ if env is None else env).get(CALIBRATION_ENV) == CALIBRATION_TOKEN


def require_calibration_launcher(program):
    """For the top of a calibration program's `if __name__ == "__main__"`: stops it with a plain sentence when it was not started by Calibrate Camera."""
    # It was not started by Calibrate Camera.
    if not calibration_allowed():
        # Stop with a plain sentence.
        sys.exit(f"{program}: {CALIBRATION_REFUSAL}")


# Make the folders as soon as this file is loaded.
ensure()
