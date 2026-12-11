"""filter_test.py - does filtering the LiDAR pictures by a Speck's own error give a better network?  (a standalone test; nothing here is part of OpenPara)

Choose the dataset (the Annotator's dataset zip, or an Annotator project folder; it is read WHERE IT IS, nothing is unzipped or copied), set the maximum error, press Run.
The test then
    1. sets a few whole recordings aside as the TEST GROUP (never trained on, never filtered with);
    2. deals the other recordings into FOLDS;
    3. trains, for each fold, a brand new Speck on the other folds and grades every picture of the fold it never saw (the median relative error over the picture's LiDAR dots);
    4. keeps the pictures at or under the maximum error as the GOOD SET, and repeats (round 2 trains on the good pictures of the other folds) until the set stops growing;
    5. splits the good set into good training and good validation by whole recordings, and writes it as a dataset the Trainer can import;
    6. trains model A on random pictures and model B on the good ones (the same number of pictures, from the same recordings, several times) and scores both on the test group.
What it found is shown on the Result screen and written to the results folder (summary.txt, pictures.csv, good_pictures.csv, rounds.csv, good_dataset).

The networks are trained in a second program (ft_worker.py) that runs in a Python that has PyTorch; the window itself only needs PyQt6 and numpy.
Run it with "Filter test.bat".   python filter_test.py --selftest   checks it on a made-up dataset.
"""
import json
import os  # paths and folders
import sys  # the command line, and the exit code
import time  # the clock, and time stamps for result folders
import traceback  # the full text of an error

# This file's folder.
HERE = os.path.dirname(os.path.abspath(__file__))
# Make this folder and trainer_code importable.
for _p in (HERE, os.path.join(HERE, "trainer_code")):
    # Only once each.
    if _p not in sys.path:
        # At the front of the search path.
        sys.path.insert(0, _p)

import ft_core as fc  # noqa: E402
import ft_run as fr  # noqa: E402
import ft_setup  # noqa: E402

# Load the window toolkit, PyQt6, if it is installed.
try:
    from PyQt6.QtCore import QThread, Qt, QTimer, pyqtSignal  # threads, signals and a timer
    from PyQt6.QtGui import QFontDatabase  # the system's fixed-width font
    # The window parts used below: buttons, boxes, labels, layouts and so on.
    from PyQt6.QtWidgets import (QApplication, QCheckBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
                                 QProgressBar, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget)
    # No error: PyQt6 loaded.
    QT_ERROR = ""
except Exception as _e:                                                      # noqa: BLE001
    # Keep the reason, to show later.
    QT_ERROR = f"{type(_e).__name__}: {_e}"
    QMainWindow = QThread = QWidget = object                                  # so that the file can still be imported and the engine checked

    def pyqtSignal(*a, **k):                                                 # noqa: D103
        # A stand-in for pyqtSignal that does nothing.
        return None

HOME = os.path.abspath(os.environ.get("FILTERTEST_HOME") or HERE)       # where the settings, the kept jobs and the results go (the repo's Filter test.bat sets it to the repo folder)
SETTINGS = os.path.join(HOME, "filter_test_settings.json")  # the saved window settings
WORK = os.path.join(HOME, "work")                 # the kept results of single jobs: a job that was done is not done again
RESULTS = os.path.join(HOME, "results")           # one folder for each run
TRIAL = {"every": 20, "folds": 3, "repeats": 1, "train_pictures": 600, "val_pictures": 100, "epochs": 10}       # what "Trial run" changes


def elide(text, n=110):
    # Make sure it is text.
    text = str(text)
    # Short text stays as it is; long text keeps its start and its end with ... between.
    return text if len(text) <= n else text[:n // 2 - 1] + " ... " + text[-(n // 2 - 3):]


def job_count(s):
    """The number of networks a run trains: the range look is not one of them."""
    # Rounds times folds, plus two networks for each repeat of the final check.
    return s["rounds"] * s["folds"] + 2 * s["repeats"]


# ---------------------------------------------------------------------------------------------------------------------- threads
class OpenThread(QThread):
    """Opens the dataset (reads the list of pictures) without freezing the window."""
    # Sent when the list of pictures has been read.
    done = pyqtSignal(object)
    # Sent with a message if it cannot be read.
    failed = pyqtSignal(str)

    def __init__(self, path):
        # Set up the thread.
        super().__init__()
        # What to open.
        self.path = path

    # Runs in the background thread.
    def run(self):
        # Read the dataset.
        try:
            # Read the list of pictures and send it to the window.
            self.done.emit(fc.open_dataset(self.path))
        except Exception as e:                                               # noqa: BLE001
            # Send a short message: plain for expected errors, with the error type for the others.
            self.failed.emit(str(e) if isinstance(e, (ValueError, OSError)) else f"{type(e).__name__}: {e}")


class PythonThread(QThread):
    """Looks for the Python that has PyTorch.  `first` is sent as soon as one works (the search then goes on looking for one with a GPU); `done` ends it."""
    # Sent as soon as a working Python is found.
    first = pyqtSignal(object)
    # Sent when the search ends.
    done = pyqtSignal(object)

    def __init__(self, chosen):
        # Set up the thread.
        super().__init__()
        # The Python the person chose (maybe none).
        self.chosen = chosen
        # Set when the search should end.
        self._stop = False

    # Ask the search to end.
    def request_stop(self):
        # Remember the request.
        self._stop = True

    # Runs in the background thread.
    def run(self):
        # Look for a Python.
        try:
            # Look for a Python with PyTorch; the search ends when asked to.
            res = fr.find_training_python(self.chosen, first=self.first.emit, cancel=lambda: self._stop)
        except Exception as e:                                               # noqa: BLE001
            # On an error, make an answer that says no Python works.
            res = {"python": "", "ok": False, "torch": "", "cuda": False, "gpu": "", "error": f"{type(e).__name__}: {e}", "sites": [], "who": "", "notes": []}
        # A search that was stopped says nothing.
        if not self._stop:
            # Send the answer.
            self.done.emit(res)


class SetupThread(QThread):
    """Downloads PyTorch into the program's own folder (the first start only)."""
    # A progress message.
    log = pyqtSignal(str)
    # Sent when PyTorch is in place.
    done = pyqtSignal(object)
    # Sent with a message if it failed.
    failed = pyqtSignal(str)
    # Sent if the person stopped it.
    cancelled = pyqtSignal()

    def __init__(self):
        # Set up the thread.
        super().__init__()
        # Set when the download should end.
        self._stop = False

    # Ask the download to end.
    def request_stop(self):
        # Remember the request.
        self._stop = True

    # Runs in the background thread.
    def run(self):
        # Download PyTorch.
        try:
            # The NVIDIA card's name, if there is one.
            gpu = ft_setup.nvidia_gpu()
            # The GPU build if there is a card, otherwise the CPU build.
            kind = "cuda" if gpu else "cpu"
            # Tell the person what is about to happen and how big the download is.
            self.log.emit(f"PyTorch is not on this computer yet.  Getting it into {ft_setup.packages_dir()}  (" + (f"an NVIDIA GPU was found: {gpu}; " if gpu else "no NVIDIA GPU was found; ")
                          + ft_setup.DOWNLOAD_TEXT[kind] + ", first start only).")
            # Download and unpack PyTorch, reporting progress, and send the result.
            self.done.emit(ft_setup.install_torch(kind, progress=lambda t: self.log.emit(t), stop=lambda: self._stop))
        # The person stopped it.
        except ft_setup.Cancelled:
            # Say so.
            self.cancelled.emit()
        except Exception as e:                                               # noqa: BLE001
            # Send the message (with the error details for unexpected errors).
            self.failed.emit(str(e) if isinstance(e, ft_setup.SetupError) else f"{type(e).__name__}: {e}\n\n{traceback.format_exc(limit=6)}")


class RunThread(QThread):
    """The whole test, off the window's thread."""
    # A line for the log.
    log = pyqtSignal(str)
    # Text, jobs done and jobs in all.
    progress = pyqtSignal(str, int, int)
    # Text, and how far the current job has got (0 to 1).
    detail = pyqtSignal(str, float)
    # The summary and the results folder.
    done = pyqtSignal(object, str)
    # A message.
    failed = pyqtSignal(str)
    # The run was stopped.
    stopped = pyqtSignal()

    def __init__(self, rows, settings, python, out_dir, dataset_text, sites=None):
        # Set up the thread.
        super().__init__()
        # Keep everything the run needs.
        self.rows, self.settings, self.python, self.out_dir, self.dataset_text = rows, settings, python, out_dir, dataset_text
        self.sites = list(sites or [])                                        # OpenPara's PyTorch folders when that is the PyTorch in use
        # Set when the person presses Stop.
        self._stop = False
        # The log file, once the run has opened it.
        self._log_file = None

    # Ask the run to end.
    def request_stop(self):
        # Remember the request.
        self._stop = True

    # Write a line to the log file and show it in the window.
    def _say(self, text):
        # If the log file is open...
        if self._log_file:
            # ...write the line to it.
            try:
                # The line.
                self._log_file.write(text + "\n")
                # Flush it, so the file is up to date.
                self._log_file.flush()
            # A file that cannot be written...
            except OSError:
                # ...is ignored.
                pass
        # Show the line in the window.
        self.log.emit(text)

    # Turn a progress event from the worker into progress text.
    def _event(self, label, ev):
        # What kind of event it is.
        kind = ev.get("event")
        # Training: the first 70 percent of the job's share of the bar.
        if kind == "epoch":
            # Show the epoch.
            self.detail.emit(f"{label}: training, epoch {ev.get('epoch')}/{ev.get('epochs')}", 0.7 * float(ev.get("epoch", 0)) / max(1, int(ev.get("epochs") or 1)))
        # Grading has begun: the bar stays at 70 percent.
        elif kind == "stage" and ev.get("name") == "score":
            # Say how many pictures.
            self.detail.emit(f"{label}: grading {ev.get('pictures'):,} pictures", 0.7)
        # Grading: the last 30 percent fills as pictures are scored.
        elif kind == "progress":
            # Show how many pictures are done.
            self.detail.emit(f"{label}: grading, {ev.get('done'):,} of {ev.get('total'):,} pictures", 0.7 + 0.3 * float(ev.get("done", 0)) / max(1, int(ev.get("total") or 1)))
        # A plain message from the worker...
        elif kind == "log":
            # ...goes to the log.
            self._say("    " + str(ev.get("text", "")))

    # Runs in the background thread.
    def run(self):
        # Do the whole test.
        try:
            # Make the results folder.
            os.makedirs(self.out_dir, exist_ok=True)
            # Open the log file.
            self._log_file = open(os.path.join(self.out_dir, "log.txt"), "w", encoding="utf-8")
            # Save the settings used.
            fc.write_json(os.path.join(self.out_dir, "settings.json"), self.settings)
            # The launcher that starts the worker for each job; its events come to _event.
            launcher = fr.Launcher(WORK, self.python, on_event=self._event, stop=lambda: self._stop, sites=self.sites)
            # The runner that carries out the whole test, reporting to the log and the progress bar.
            runner = fr.Runner(self.rows, self.settings, self.out_dir, launcher.run, log=self._say, progress=lambda text, d, t: self.progress.emit(text, int(d), int(t)),
                               stop=lambda: self._stop, dataset_text=self.dataset_text)
            # Do the test.
            summary = runner.run()
            # Tell the window it is finished.
            self.done.emit(summary, self.out_dir)
        # The person stopped it.
        except fr.Stopped:
            # Say what is kept.
            self._say("Stopped.  What was finished is kept: run again with the same settings and it goes on from there.")
            # Tell the window.
            self.stopped.emit()
        except Exception as e:                                               # noqa: BLE001
            # Log the error.
            self._say("FAILED: " + str(e))
            # Send it to the window (with details for unexpected errors).
            self.failed.emit(str(e) if isinstance(e, (ValueError, RuntimeError)) else f"{type(e).__name__}: {e}\n\n{traceback.format_exc(limit=6)}")
        # Whatever happened...
        finally:
            # ...if the log file was opened...
            if self._log_file:
                # ...close it.
                self._log_file.close()


# ---------------------------------------------------------------------------------------------------------------------- the window
# The program's window.
class MainWindow(QMainWindow):
    def __init__(self, autoload=True, persist=True):
        """autoload: open the dataset used last time; persist: remember the settings when the window closes (both off for checks)."""
        # Set up the window.
        super().__init__()
        # Whether to remember the settings when the window closes.
        self.persist = bool(persist)
        # The window's title.
        self.setWindowTitle("Filter test - does keeping only the pictures a Speck gets right give a better network?")
        # Its starting size.
        self.resize(1100, 760)
        # Allow files and folders to be dropped on it.
        self.setAcceptDrops(True)
        # The dataset that is open (none yet).
        self.dataset = None
        # What the search found about the Python that will train.
        self.python_info = None
        self._python_serial = 0                                              # (which look for a Python is the current one: an older one's answers are dropped)
        # The background threads: none running yet.
        self.thread_run = self.thread_open = self.thread_python = self.thread_setup = None
        # Whether the download of PyTorch was already tried.
        self._setup_tried = False
        # The results folder of the current or last run.
        self.out_dir = ""
        # The text on the progress bar.
        self._detail = ""
        # How far the current job has got (0 to 1).
        self._within = 0.0
        # Jobs done, and jobs in all.
        self._done = self._total = 0
        # When the run started.
        self._t0 = 0.0
        # The saved settings (none for checks).
        self.settings = self._read_settings() if autoload else {}
        # Build the window's parts.
        self._build()
        # Put the saved settings into the boxes.
        self._apply_settings()
        # Start looking for a Python with PyTorch.
        self._find_python()
        # Switch the buttons on or off.
        self._update_state()
        # Pick up where the last session ended.
        if autoload:
            # The dataset used last time.
            path = self.settings.get("dataset") or ""
            # It is still there...
            if path and os.path.exists(path):
                # ...so open it again.
                self.open_dataset(path)
            # It has gone...
            elif path:
                # ...so say so.
                self.lbl_data.setText(elide(path) + "   (not found: choose the dataset again)")
            # The results folder of the last run.
            last = self.settings.get("last_results") or ""
            # If it has a summary...
            if last and os.path.isfile(os.path.join(last, "summary.txt")):
                # ...show it.
                self.show_result(last)

    @staticmethod
    def _joined(thread):
        """A thread's answer reaches the window a moment before the thread is quite finished; wait for that moment, so that the buttons are set by what is true."""
        # The thread is still finishing...
        if thread is not None and thread.isRunning():
            # ...wait up to 5 seconds for it.
            thread.wait(5000)

    # ------------------------------------------------------------------------------------------------------------------ settings file
    def _read_settings(self):
        # The saved settings file (nothing if it is missing).
        d = fc.read_json(SETTINGS)
        # Use it only if it is a dictionary.
        return d if isinstance(d, dict) else {}

    def _save_settings(self):
        # Start from what was loaded, so unknown entries are kept.
        d = dict(self.settings)
        # Put in the current values of the boxes, the window size and the last results folder.
        d.update({"dataset": self.dataset["path"] if self.dataset else d.get("dataset", ""), "max_error": self.sp_error.value(), "trial": self.chk_trial.isChecked(), "export": self.chk_export.isChecked(),
                  "folds": self.sp_folds.value(), "rounds": self.sp_rounds.value(), "repeats": self.sp_repeats.value(), "train_pictures": self.sp_train.value(), "val_pictures": self.sp_val.value(),
                  "epochs": self.sp_epochs.value(), "test_share": self.sp_test.value(), "seed": self.sp_seed.value(), "python": self.ed_python.text().strip(), "size": [self.width(), self.height()],
                  "last_results": self.out_dir or d.get("last_results", "")})
        # Save the file.
        fc.write_json(SETTINGS, d)

    def _apply_settings(self):
        # The saved settings, made safe.
        s = fc.clean_settings(self.settings)
        # Restore the window size.
        try:
            # The saved size.
            w, h = self.settings.get("size") or (0, 0)
            # Use it only if it is a sensible size.
            if 800 <= int(w) <= 6000 and 600 <= int(h) <= 4000:
                # Resize the window.
                self.resize(int(w), int(h))
        # A broken size...
        except (TypeError, ValueError):
            # ...is ignored.
            pass
        # Put each saved setting into its box.
        self.sp_error.setValue(s["max_error"])
        self.chk_trial.setChecked(bool(self.settings.get("trial", False)))
        # Writing the good set is on unless the person turned it off.
        self.chk_export.setChecked(bool(s["export"]) if "export" in self.settings else True)
        # The same for the other boxes.
        self.sp_folds.setValue(s["folds"])
        self.sp_rounds.setValue(s["rounds"])
        self.sp_repeats.setValue(s["repeats"])
        self.sp_train.setValue(s["train_pictures"])
        self.sp_val.setValue(s["val_pictures"])
        self.sp_epochs.setValue(s["epochs"])
        self.sp_test.setValue(s["test_share"])
        self.sp_seed.setValue(s["seed"])
        self.ed_python.setText(s["python"])

    def current_settings(self):
        """The settings as the window has them now (a trial run changes some of them)."""
        # Read the boxes.
        s = {"max_error": self.sp_error.value(), "export": self.chk_export.isChecked(), "folds": self.sp_folds.value(), "rounds": self.sp_rounds.value(), "repeats": self.sp_repeats.value(),
             "train_pictures": self.sp_train.value(), "val_pictures": self.sp_val.value(), "epochs": self.sp_epochs.value(), "test_share": self.sp_test.value(), "seed": self.sp_seed.value(),
             "python": self.ed_python.text().strip()}
        # A trial run...
        if self.chk_trial.isChecked():
            # ...replaces some of them with the small trial values.
            s.update(TRIAL)
        # The settings, made safe.
        return fc.clean_settings(s)

    # ------------------------------------------------------------------------------------------------------------------ building the window
    # Make a whole-number box with a range, a hint, a start value and text before and after.
    def _spin(self, lo, hi, tip, value=0, prefix="", suffix=""):
        # The box.
        w = QSpinBox()
        # Its smallest and largest number.
        w.setRange(lo, hi)
        # Its starting number.
        w.setValue(value)
        # Text before the number.
        w.setPrefix(prefix)
        # Text after it.
        w.setSuffix(suffix)
        # The hint shown when the mouse rests on it.
        w.setToolTip(tip)
        # Update the estimate whenever the number changes.
        w.valueChanged.connect(self._update_estimate)
        # The box.
        return w

    # Make all the parts of the window.
    def _build(self):
        # The main area...
        central = QWidget()
        # ...of the window...
        self.setCentralWidget(central)
        # ...with its parts stacked top to bottom.
        root = QVBoxLayout(central)
        # The top box holds the dataset and the settings.
        box = QGroupBox()
        # Laid out as a grid of rows and columns.
        g = QGridLayout(box)
        # Shows which dataset is open.
        self.lbl_data = QLabel("(no dataset chosen)")
        # Long text wraps.
        self.lbl_data.setWordWrap(True)
        # A button to choose a dataset zip...
        b_zip = QPushButton("Use a dataset zip...")
        # (its hint)
        b_zip.setToolTip("The Annotator's dataset zip (index.json, images and depth inside).  It is read where it is: nothing is unzipped.")
        # (what it does)
        b_zip.clicked.connect(self.choose_zip)
        # ...and one to choose an Annotator project.
        b_proj = QPushButton("Use an Annotator project...")
        # (its hint)
        b_proj.setToolTip("An Annotator project folder (the .annotator folder with manifest.json).  It is read where it is: nothing is copied.")
        # (what it does)
        b_proj.clicked.connect(self.choose_project)
        # Shows how many pictures the dataset has.
        self.lbl_info = QLabel("")
        # Long text wraps.
        self.lbl_info.setWordWrap(True)
        # Put them in the grid: row, column, then rows and columns spanned.
        g.addWidget(QLabel("Dataset"), 0, 0)
        g.addWidget(self.lbl_data, 0, 1, 1, 3)
        g.addWidget(b_zip, 0, 4)
        g.addWidget(b_proj, 0, 5)
        g.addWidget(self.lbl_info, 1, 1, 1, 5)
        # The box for the maximum error.
        self.sp_error = QDoubleSpinBox()
        # Its range comes from the settings limits.
        self.sp_error.setRange(*fc.LIMITS["max_error"])
        # One decimal place.
        self.sp_error.setDecimals(1)
        # The arrows change it by 1.
        self.sp_error.setSingleStep(1.0)
        # It starts at the default.
        self.sp_error.setValue(fc.DEFAULTS["max_error"])
        # A percent sign after the number...
        self.sp_error.setSuffix(" %")
        # ...and a label before it.
        self.sp_error.setPrefix("Maximum error ")
        # Its hint.
        self.sp_error.setToolTip("A picture counts as good when its own error is at or under this: the median, over the picture's LiDAR dots, of how far off the network was (the Trainer's \"% off\").")
        # The tick box for a trial run.
        self.chk_trial = QCheckBox("Trial run (one picture in 20, small and quick)")
        # Its hint.
        self.chk_trial.setToolTip("Uses one picture in 20 of every recording, 3 folds, 1 repeat, 600 training pictures and 10 epochs, just to see that everything works on your data.\n"
                                  "Those networks are barely trained, so few pictures will be under the maximum error: raise it (60 % or more) for a trial.")
        # Update the estimate when it is ticked.
        self.chk_trial.toggled.connect(self._update_estimate)
        # The tick box for writing the good set as a dataset.
        self.chk_export = QCheckBox("Write the good set as a dataset the Trainer can import")
        # Its hint.
        self.chk_export.setToolTip("Copies the good pictures (and their depth) into the results folder, as one folder for each recording.  It needs as much disk space as the good pictures take.")
        # A button that shows or hides the other settings.
        self.btn_more = QPushButton("More settings")
        # It stays pressed while the settings are shown.
        self.btn_more.setCheckable(True)
        # Show or hide them.
        self.btn_more.toggled.connect(self._toggle_more)
        # The settings row: the maximum error, the trial box, the More button, and below them the export box.
        g.addWidget(QLabel("Settings"), 2, 0)
        g.addWidget(self.sp_error, 2, 1)
        g.addWidget(self.chk_trial, 2, 2, 1, 2)
        g.addWidget(self.btn_more, 2, 5)
        g.addWidget(self.chk_export, 3, 1, 1, 4)
        # the other settings, out of the way
        # The panel of other settings.
        self.more = QWidget()
        # Laid out as a grid.
        m = QGridLayout(self.more)
        # No margin around it.
        m.setContentsMargins(0, 0, 0, 0)
        # Folds: how many groups of recordings.
        self.sp_folds = self._spin(2, 20, "How many groups of whole recordings the pictures are dealt into.  Each picture is graded by a network that was trained on the other groups.", 5, "Folds ")
        # Rounds: how many times the good set is made again.
        self.sp_rounds = self._spin(1, 10, "How many times the good set is made again from networks trained on the good pictures (it stops early when the set stops changing).", 2, "Rounds ")
        # Repeats: how many networks of each kind in the final check.
        self.sp_repeats = self._spin(1, 10, "How many networks of each kind (A: random pictures, B: good pictures) are trained for the final check.", 3, "Repeats ")
        # How many pictures one network trains on.
        self.sp_train = self._spin(8, 100000, "How many pictures one network trains on (the Speck run in the Trainer used about 3,000).", 3000, "Train on ", " pictures")
        # How many pictures it chooses its best epoch on.
        self.sp_val = self._spin(4, 20000, "How many pictures one network uses to choose its best epoch.", 400, "Choose the best epoch on ", " pictures")
        # Epochs of one network.
        self.sp_epochs = self._spin(1, 1000, "Epochs of one network.", 50, "", " epochs")
        # The share of the pictures set aside as the test group.
        self.sp_test = QDoubleSpinBox()
        # Its range comes from the settings limits.
        self.sp_test.setRange(*fc.LIMITS["test_share"])
        # Whole percents.
        self.sp_test.setDecimals(0)
        # It starts at the default.
        self.sp_test.setValue(fc.DEFAULTS["test_share"])
        # A label before the number...
        self.sp_test.setPrefix("Test group ")
        # ...and text after it.
        self.sp_test.setSuffix(" % of the pictures")
        # Its hint.
        self.sp_test.setToolTip("Whole recordings set aside for the final check.  Nothing is trained or filtered with them.")
        # The seed for the random choices.
        self.sp_seed = QSpinBox()
        # Its range.
        self.sp_seed.setRange(0, 999999)
        # It starts at 1.
        self.sp_seed.setValue(1)
        # A label before the number.
        self.sp_seed.setPrefix("Seed ")
        # Its hint.
        self.sp_seed.setToolTip("Changes which recordings are in the test group and the folds, and which pictures are picked.")
        # A text box for the path of the Python that has PyTorch.
        self.ed_python = QLineEdit()
        # Grey text shown while it is empty.
        self.ed_python.setPlaceholderText("(looked for by itself)")
        # Its hint.
        self.ed_python.setToolTip("The python.exe that has PyTorch, when the program does not find it by itself.")
        # Look for a Python again when the person finishes editing it.
        self.ed_python.editingFinished.connect(self._find_python)
        # A button to browse for it.
        b_py = QPushButton("Choose...")
        # What it does.
        b_py.clicked.connect(self.choose_python)
        # Place the six number boxes in two rows of three.
        for k, w in enumerate((self.sp_folds, self.sp_rounds, self.sp_repeats, self.sp_train, self.sp_val, self.sp_epochs)):
            # Row and column from the number.
            m.addWidget(w, k // 3, k % 3)
        # The test group and seed boxes go on the third row...
        m.addWidget(self.sp_test, 2, 0)
        m.addWidget(self.sp_seed, 2, 1)
        # ...and the Python box and its button on the fourth.
        m.addWidget(QLabel("Python with PyTorch"), 3, 0)
        m.addWidget(self.ed_python, 3, 1, 1, 2)
        m.addWidget(b_py, 3, 3)
        # The panel is hidden until the person asks for it.
        self.more.setVisible(False)
        # Put it in the main grid.
        g.addWidget(self.more, 4, 0, 1, 6)
        # Shows how many networks will be trained and how many pictures are used.
        self.lbl_estimate = QLabel("")
        # Long text wraps.
        self.lbl_estimate.setWordWrap(True)
        # Shows which Python will train.
        self.lbl_python = QLabel("Looking for a Python with PyTorch ...")
        # Long text wraps.
        self.lbl_python.setWordWrap(True)
        # A button to download PyTorch again; hidden until it is needed.
        self.btn_setup = QPushButton("Get PyTorch again")
        # Its hint.
        self.btn_setup.setToolTip("Downloads PyTorch into this program's own folder (the \"packages\" folder next to it).  It needs an internet connection.")
        # Download it, even if that was tried before.
        self.btn_setup.clicked.connect(lambda: self._start_setup(force=True))
        # Hidden for now.
        self.btn_setup.setVisible(False)
        # The estimate, the Python line and the download button go on the next two rows.
        g.addWidget(self.lbl_estimate, 5, 1, 1, 5)
        g.addWidget(self.lbl_python, 6, 1, 1, 4)
        g.addWidget(self.btn_setup, 6, 5)
        # The Run button...
        self.btn_run = QPushButton("Run")
        # ...in bold.
        self.btn_run.setStyleSheet("font-weight: bold;")
        # What it does.
        self.btn_run.clicked.connect(self.run)
        # The Stop button.
        self.btn_stop = QPushButton("Stop")
        # Its hint.
        self.btn_stop.setToolTip("Stops after the network that is training now is abandoned.  What was finished is kept; run again with the same settings to go on.")
        # What it does.
        self.btn_stop.clicked.connect(self.stop)
        # The progress bar...
        self.progress = QProgressBar()
        # ...runs from 0 to 1000 (tenths of a percent).
        self.progress.setRange(0, 1000)
        # It shows text on top.
        self.progress.setTextVisible(True)
        # No text to start with.
        self.progress.setFormat("")
        # Run, the bar and Stop go on the last row.
        g.addWidget(self.btn_run, 7, 0)
        g.addWidget(self.progress, 7, 1, 1, 4)
        g.addWidget(self.btn_stop, 7, 5)
        # The two middle columns take the spare width.
        g.setColumnStretch(1, 1)
        g.setColumnStretch(2, 1)
        # Add the settings box to the window.
        root.addWidget(box)
        # Two tabs below it: the log and the result.
        self.tabs = QTabWidget()
        # A fixed-width font, so columns line up.
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        # The log text area...
        self.txt_log = QPlainTextEdit()
        # ...which the person cannot type in...
        self.txt_log.setReadOnly(True)
        # ...and which keeps only the last 5000 lines...
        self.txt_log.setMaximumBlockCount(5000)
        # ...in the fixed-width font.
        self.txt_log.setFont(mono)
        # The result text area.
        self.txt_result = QPlainTextEdit()
        # Read only.
        self.txt_result.setReadOnly(True)
        # Fixed-width font.
        self.txt_result.setFont(mono)
        # Long lines are not wrapped.
        self.txt_result.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        # What it says before a run has finished.
        self.txt_result.setPlainText("The result appears here when a run is finished.")
        # The Result tab: two buttons above the text.
        result = QWidget()
        # Stacked top to bottom.
        rl = QVBoxLayout(result)
        # No margin.
        rl.setContentsMargins(0, 0, 0, 0)
        # A row for the buttons.
        row = QHBoxLayout()
        # A button for the results folder...
        self.btn_folder = QPushButton("Open the results folder")
        # (what it does)
        self.btn_folder.clicked.connect(self.open_results_folder)
        # ...and one for the good dataset folder.
        self.btn_good = QPushButton("Open the good dataset folder")
        # (what it does)
        self.btn_good.clicked.connect(self.open_good_folder)
        # Put them in the row...
        row.addWidget(self.btn_folder)
        row.addWidget(self.btn_good)
        # ...pushed to the left.
        row.addStretch(1)
        # Add the row...
        rl.addLayout(row)
        # ...and the text, which takes the rest of the tab.
        rl.addWidget(self.txt_result, 1)
        # Add the two tabs.
        self.tabs.addTab(self.txt_log, "Progress")
        self.tabs.addTab(result, "Result")
        # The tabs take the rest of the window.
        root.addWidget(self.tabs, 1)
        # A status line at the bottom.
        self.lbl_status = QLabel("Choose the dataset (or drop the zip or the project folder on this window), set the maximum error, and press Run.")
        # Long text wraps.
        self.lbl_status.setWordWrap(True)
        # Add it to the window.
        root.addWidget(self.lbl_status)
        # A timer...
        self.timer = QTimer(self)
        # ...that ticks every second...
        self.timer.setInterval(1000)
        # ...to update the running time.
        self.timer.timeout.connect(self._tick)

    # Show or hide the other settings.
    def _toggle_more(self, on):
        # Show or hide the panel.
        self.more.setVisible(bool(on))
        # The button says what it will do next.
        self.btn_more.setText("Fewer settings" if on else "More settings")

    # ------------------------------------------------------------------------------------------------------------------ the dataset
    # Called when something is dragged over the window.
    def dragEnterEvent(self, e):
        # Files or folders...
        if e.mimeData().hasUrls():
            # ...are welcome.
            e.acceptProposedAction()

    # Called when something is dropped on the window.
    def dropEvent(self, e):
        # Each dropped item.
        for u in e.mimeData().urls():
            # Its path.
            p = u.toLocalFile()
            # A folder or a zip counts as a dataset.
            if p and (os.path.isdir(p) or p.lower().endswith(".zip")):
                # Open it.
                self.open_dataset(p)
                # Only the first one is used.
                return

    # Let the person pick a dataset zip.
    def choose_zip(self):
        # Start in the folder of the current dataset, or of the last one used.
        start = os.path.dirname(self.dataset["path"]) if self.dataset else (self.settings.get("dataset") and os.path.dirname(self.settings["dataset"])) or ""
        # Show the file chooser.
        path, _ = QFileDialog.getOpenFileName(self, "Choose the dataset zip", start, "Dataset zip (*.zip);;All files (*)")
        # The person chose one.
        if path:
            # Open it.
            self.open_dataset(path)

    # Let the person pick an Annotator project folder.
    def choose_project(self):
        # Start in the folder that holds the current dataset.
        start = os.path.dirname(self.dataset["path"]) if self.dataset else ""
        # Show the folder chooser.
        path = QFileDialog.getExistingDirectory(self, "Choose the Annotator project folder", start)
        # The person chose one.
        if path:
            # Open it.
            self.open_dataset(path)

    # Start reading a dataset.
    def open_dataset(self, path):
        # Not while a run is going.
        if self.running():
            # Leave.
            return
        # Forget the old dataset.
        self.dataset = None
        # Show the new path.
        self.lbl_data.setText(elide(path))
        # Say that the list is being read.
        self.lbl_info.setText("Reading the list of pictures ...")
        # Explain that the pictures themselves are not read.
        self.lbl_status.setText("Opening the dataset: only its list is read, not the pictures.")
        # Switch Run off until the list is read.
        self._update_state()
        # Read it in a background thread, so the window does not freeze.
        self.thread_open = OpenThread(path)
        # When it has been read...
        self.thread_open.done.connect(self._dataset_opened)
        # ...or if it fails...
        self.thread_open.failed.connect(self._dataset_failed)
        # Start reading.
        self.thread_open.start()

    # The list was read.
    def _dataset_opened(self, ds):
        # Wait for the thread to finish.
        self._joined(self.thread_open)
        # Keep the dataset.
        self.dataset = ds
        # Show its path.
        self.lbl_data.setText(elide(ds["path"]))
        # Show its summary line.
        self.lbl_info.setText(ds["text"])
        # Say it is ready.
        self.lbl_status.setText("Ready.  Press Run.")
        # Switch Run on if everything else is ready too.
        self._update_state()

    # The dataset could not be read.
    def _dataset_failed(self, text):
        # Wait for the thread to finish.
        self._joined(self.thread_open)
        # There is no dataset.
        self.dataset = None
        # Clear the line.
        self.lbl_info.setText("")
        # Say why.
        self.lbl_status.setText("This dataset cannot be used: " + text)
        # Switch the buttons.
        self._update_state()

    # ------------------------------------------------------------------------------------------------------------------ the Python that trains
    # Let the person pick the Python that has PyTorch.
    def choose_python(self):
        # Show the file chooser.
        path, _ = QFileDialog.getOpenFileName(self, "Choose the python.exe that has PyTorch", "", "Python (python.exe python);;All files (*)")
        # The person chose one.
        if path:
            # Put it in the box...
            self.ed_python.setText(path)
            # ...and check it.
            self._find_python()

    # Start looking for the Python that will train.
    def _find_python(self):
        # Not while PyTorch is being downloaded.
        if self.setting_up():
            # Leave.
            return
        if self.thread_python and self.thread_python.isRunning():                # an older look is still going: end it first
            # End the older search...
            self.thread_python.request_stop()
            # ...and wait up to 15 seconds for it.
            self.thread_python.wait(15000)
        # Forget what was found before.
        self.python_info = None
        # Say that the search is on.
        self.lbl_python.setText("Looking for a Python with PyTorch ...  (OpenPara's own PyTorch is tried first; the first check of a freshly downloaded one can take a few minutes while Windows looks at its files)")
        # Hide the download button.
        self.btn_setup.setVisible(False)
        # Switch the buttons.
        self._update_state()
        # Number this search...
        self._python_serial += 1
        # ...so answers from older searches can be told apart.
        n = self._python_serial
        # Search in a background thread, starting with the Python in the box.
        self.thread_python = PythonThread(self.ed_python.text().strip())
        # When a working Python turns up (if this is still the newest search)...
        self.thread_python.first.connect(lambda info, n=n: self._python_first(info) if n == self._python_serial else None)
        # ...and when the search ends.
        self.thread_python.done.connect(lambda info, n=n: self._python_found(info) if n == self._python_serial else None)
        # Start searching.
        self.thread_python.start()

    @staticmethod
    def _python_text(info):
        """Which Python trains, with which PyTorch."""
        # Whose PyTorch it is, if that is known.
        src = f" from {info['who']}" if info.get("who") else ""
        # The sentence: the Python, the PyTorch version, and the GPU or a warning.
        return (f"Training with {info['python']}  (PyTorch {info['torch']}{src}, " + (f"GPU: {info['gpu']}" if info.get("cuda") else "no GPU found: it will be slow") + ")")

    def _python_first(self, info):
        """A Python that works was found; the search goes on for one with a GPU, but Run need not wait for it."""
        # Ignore it if PyTorch is being downloaded, it does not work, or one was already accepted.
        if self.setting_up() or not info.get("ok") or self.python_info:
            # Leave.
            return
        # Use this one for now.
        self.python_info = info
        # Show it, and say the search goes on.
        self.lbl_python.setText(self._python_text(info) + "  Still looking for one that can use the GPU ...")
        # Not during a run...
        if not self.running():
            # ...say Ready if a dataset is open.
            self.lbl_status.setText("Ready.  Press Run." if self.dataset else "Choose the dataset (or drop the zip or the project folder on this window), set the maximum error, and press Run.")
        # Switch Run on if it can be.
        self._update_state()

    def _python_found(self, info):
        # Wait for the thread to finish.
        self._joined(self.thread_python)
        # A run is going with the first Python found: it keeps it.
        if self.running() and self.python_info and self.python_info.get("ok"):
            self.lbl_python.setText(self._python_text(self.python_info))         # a run is going with the first one found: it keeps it
            # Leave.
            return
        # The search ended with this answer.
        self.python_info = info
        # The Python typed in the box.
        chosen = self.ed_python.text().strip()
        own_ok = (not chosen) or ft_setup.is_own_python(chosen)           # PyTorch is only downloaded for the Python that runs this window, never for one the person chose
        # Notes on a PyTorch that would not start, as a sentence (if there are any).
        notes = "  " + ("; ".join(n[0].upper() + n[1:] for n in info["notes"]) + ".") if info.get("notes") else ""
        # The usual button text.
        self.btn_setup.setText("Get PyTorch again")
        # A Python with PyTorch works.
        if info.get("ok"):
            # Say which one, and add the notes.
            text = self._python_text(info) + notes
            # Offer the GPU build if there is an NVIDIA card this PyTorch cannot use, the Python is this program's own, and nothing was downloaded yet.
            offer = bool(info.get("nvidia")) and not info.get("cuda") and own_ok and not ft_setup.has_packages()
            # Offered...
            if offer:
                # ...say what the button will do...
                text += f"  This computer has an NVIDIA GPU ({info['nvidia']}) that this PyTorch cannot use: \"Get PyTorch for the GPU\" downloads one that can (about 3 GB)."
                # ...and name the button for it.
                self.btn_setup.setText("Get PyTorch for the GPU")
            # Show the text.
            self.lbl_python.setText(text)
            # Show the button only if it is offered.
            self.btn_setup.setVisible(offer and not self.setting_up())
            # Not during a run...
            if not self.running():
                # ...say Ready if a dataset is open.
                self.lbl_status.setText("Ready.  Press Run." if self.dataset else "Choose the dataset (or drop the zip or the project folder on this window), set the maximum error, and press Run.")
        # Nothing works yet: download PyTorch by itself, once.
        elif own_ok and not self._setup_tried and not self.setting_up() and not ft_setup.has_packages():
            # Start the download.
            self._start_setup()
            # Leave; the check runs again when it is done.
            return
        # The downloaded PyTorch is there but would not start.
        elif own_ok and ft_setup.has_packages():
            # What went wrong.
            err = info.get("error", "")
            # On Windows a missing DLL usually means the Visual C++ Redistributable is missing.
            hint = ("  On Windows this usually means the Microsoft Visual C++ Redistributable is missing: install it from https://aka.ms/vs/17/release/vc_redist.x64.exe and start this again."
                    if any(w in err for w in ("DLL", "WinError", "dll")) else "")
            # Say that it could not be started, with the reason and the hint.
            self.lbl_python.setText("PyTorch is in this program's packages folder but could not be started" + (f" ({elide(err, 160)})" if err else "") + "." + hint +
                                    "  Closing the program and starting it again sometimes fixes it; \"Get PyTorch again\" downloads it afresh.")
            # Offer to download it again.
            self.btn_setup.setVisible(not self.setting_up())
        # There is no Python with PyTorch at all.
        else:
            # Say so, and what to do.
            self.lbl_python.setText("No Python with PyTorch was found" + (f" ({elide(info.get('error', ''), 120)})" if info.get("error") else "") + ".  " +
                                    ("Press \"Get PyTorch again\" to download it into this folder." if own_ok else "Choose another python.exe under More settings, or clear the box so the program gets its own."))
            # Offer the download only for the Python that runs this window.
            self.btn_setup.setVisible(own_ok and not self.setting_up())
        # Switch the buttons.
        self._update_state()

    # ------------------------------------------------------------------------------------------------------------------ getting PyTorch (the first start only)
    def setting_up(self):
        # Is PyTorch being downloaded?
        return bool(self.thread_setup and self.thread_setup.isRunning())

    def _start_setup(self, force=False):
        # Not twice, and not during a run.
        if self.setting_up() or self.running():
            # Leave.
            return
        # Remember that it was tried.
        self._setup_tried = True
        # Forget the Python that was found.
        self.python_info = None
        # Hide the download button.
        self.btn_setup.setVisible(False)
        # Show the Progress tab.
        self.tabs.setCurrentIndex(0)
        # Say what is happening.
        self.lbl_python.setText("Getting PyTorch into this program's own folder (first start only; this needs an internet connection and takes a few minutes) ...")
        # A bar with no end, since the download time is not known.
        self.progress.setRange(0, 0)
        # No text on it.
        self.progress.setFormat("")
        # Download in a background thread.
        self.thread_setup = SetupThread()
        # Its messages go to the log...
        self.thread_setup.log.connect(self._setup_log)
        # ...and its end, failure or cancellation to the matching methods.
        self.thread_setup.done.connect(self._setup_done)
        self.thread_setup.failed.connect(self._setup_failed)
        self.thread_setup.cancelled.connect(self._setup_cancelled)
        # Start downloading.
        self.thread_setup.start()
        # Switch the buttons.
        self._update_state()

    def _setup_log(self, text):
        # Add the message to the log...
        self.txt_log.appendPlainText(text)
        # ...and show it in the status line.
        self.lbl_status.setText(elide(text, 160))

    def _setup_end(self):
        # Put the progress bar back to normal.
        self.progress.setRange(0, 1000)
        # Empty.
        self.progress.setValue(0)
        # No text.
        self.progress.setFormat("")

    def _setup_done(self, res):
        # Wait for the thread to finish.
        self._joined(self.thread_setup)
        # Reset the progress bar.
        self._setup_end()
        # Say that it is in place.
        self.txt_log.appendPlainText("PyTorch is in place.  Checking it ...")
        # Check that the new PyTorch works.
        self._find_python()

    def _setup_failed(self, text):
        # Wait for the thread to finish.
        self._joined(self.thread_setup)
        # Reset the progress bar.
        self._setup_end()
        # Put the message in the log.
        self.txt_log.appendPlainText("Getting PyTorch failed: " + text)
        # Show the first line of it.
        self.lbl_python.setText("PyTorch could not be downloaded: " + text.split("\n")[0][:200])
        # Say what to do.
        self.lbl_status.setText("PyTorch could not be downloaded.  Press \"Get PyTorch again\" when this computer is online.")
        # Offer to try again.
        self.btn_setup.setVisible(True)
        # Switch the buttons.
        self._update_state()
        # Show the whole message in a box.
        QMessageBox.warning(self, "Filter test", "PyTorch could not be downloaded into this program's folder.\n\n" + text)

    def _setup_cancelled(self):
        # Wait for the thread to finish.
        self._joined(self.thread_setup)
        # Reset the progress bar.
        self._setup_end()
        # Say it was stopped.
        self.txt_log.appendPlainText("Getting PyTorch was stopped.")
        # (and in the Python line)
        self.lbl_python.setText("Getting PyTorch was stopped.")
        # Offer to try again.
        self.btn_setup.setVisible(True)
        # Switch the buttons.
        self._update_state()

    # ------------------------------------------------------------------------------------------------------------------ state
    def running(self):
        # Is a run going?
        return bool(self.thread_run and self.thread_run.isRunning())

    def _update_state(self):
        # Is a run going?
        busy = self.running()
        # Is PyTorch being downloaded?
        setting_up = self.setting_up()
        # Is a dataset being read?
        opening = bool(self.thread_open and self.thread_open.isRunning())
        # Run is allowed only with a dataset, a working Python, and nothing else going on.
        ready = bool(self.dataset) and bool(self.python_info and self.python_info.get("ok")) and not busy and not opening and not setting_up
        # Switch Run on or off.
        self.btn_run.setEnabled(ready)
        # Stop works during a run or a download.
        self.btn_stop.setEnabled(busy or setting_up)
        # The settings cannot be changed during a run.
        for w in (self.sp_error, self.chk_trial, self.chk_export, self.more):
            # Off while busy.
            w.setEnabled(not busy)
        # Refresh the estimate text.
        self._update_estimate()

    def _update_estimate(self, *_):
        # The settings as they are now.
        s = self.current_settings()
        # How many networks will be trained.
        n = job_count(s)
        # The estimate sentence.
        text = (f"{n} networks to train at most ({s['rounds']} rounds of {s['folds']} folds, then {2 * s['repeats']} for the final check), each for up to {s['epochs']} epochs on {s['train_pictures']:,} pictures. "
                "The first one shows how long they take; the time left is shown after it.")
        # With a dataset open...
        if self.dataset:
            # ...the pictures a trial run would keep (all of them otherwise)...
            rows = fc.thin_rows(self.dataset["rows"], s["every"])
            # ...of which these can be used.
            ok = sum(1 for r in rows if r["ok"])
            # Put that in front of the sentence.
            text = f"{ok:,} pictures are used" + (" (a trial: one in " + str(s["every"]) + ")" if s["every"] > 1 else "") + ".  " + text
        # Show it.
        self.lbl_estimate.setText(text)

    # ------------------------------------------------------------------------------------------------------------------ running
    def run(self):
        # Nothing to run, or already running.
        if self.running() or not self.dataset:
            # Leave.
            return
        # There is no working Python yet.
        if not (self.python_info and self.python_info.get("ok")):
            # Tell the person what to do.
            QMessageBox.warning(self, "Filter test", "No Python with PyTorch was found yet.  Open More settings and choose the python.exe that has it.")
            # Leave.
            return
        # The settings for this run.
        s = self.current_settings()
        # The pictures to use.
        rows = fc.thin_rows(self.dataset["rows"], s["every"])
        # Check that the recordings can be split into groups.
        try:
            # (the groups are made again inside the run)
            fc.make_groups(rows, s)
        # They cannot...
        except ValueError as e:
            # ...so say why.
            QMessageBox.warning(self, "Filter test", str(e))
            # Leave.
            return
        # A new results folder, named by the time and the maximum error.
        self.out_dir = os.path.join(RESULTS, time.strftime("%Y%m%d_%H%M%S") + f"_max{s['max_error']:g}" + ("_trial" if s["every"] > 1 else ""))
        # The dataset's description, with a note if it is a trial.
        text = self.dataset["text"] + (f" (a trial: one picture in {s['every']})" if s["every"] > 1 else "")
        # Empty the log.
        self.txt_log.clear()
        # Show the Progress tab.
        self.tabs.setCurrentIndex(0)
        # Reset the progress: one job for the range, plus the networks.
        self._done, self._total, self._within, self._detail = 0, 1 + job_count(s), 0.0, ""
        # Start the clock.
        self._t0 = time.time()
        # Run the test in a background thread.
        self.thread_run = RunThread(rows, s, self.python_info["python"], self.out_dir, text, self.python_info.get("sites"))
        # Connect its messages to the window.
        self.thread_run.log.connect(self._log)
        self.thread_run.progress.connect(self._progress)
        self.thread_run.detail.connect(self._detail_changed)
        self.thread_run.done.connect(self._finished)
        self.thread_run.failed.connect(self._failed)
        self.thread_run.stopped.connect(self._was_stopped)
        # Start the run.
        self.thread_run.start()
        # Start the running-time timer.
        self.timer.start()
        # Say where the results go.
        self.lbl_status.setText("Running.  Results go to " + self.out_dir)
        # Save the settings.
        self._save_settings() if self.persist else None
        # Switch the settings boxes off.
        self._update_state()

    def stop(self):
        # Stop the run...
        if self.running():
            # Ask it to end.
            self.thread_run.request_stop()
            # Press it only once.
            self.btn_stop.setEnabled(False)
            # Say so.
            self.lbl_status.setText("Stopping ...")
        # ...or the download.
        elif self.setting_up():
            # Ask it to end.
            self.thread_setup.request_stop()
            # Press it only once.
            self.btn_stop.setEnabled(False)
            # Say so.
            self.lbl_status.setText("Stopping the download ...")

    def _log(self, text):
        # Add the line to the log.
        self.txt_log.appendPlainText(text)

    def _progress(self, text, done, total):
        # Note the jobs done and the total; the current job starts at 0.
        self._done, self._total, self._within = done, max(1, total), 0.0
        # Note the text.
        self._detail = text
        # Redraw the bar.
        self._paint_progress()

    def _detail_changed(self, text, within):
        # Note the text and how far the current job has got.
        self._detail, self._within = text, within
        # Redraw the bar.
        self._paint_progress()

    def _paint_progress(self):
        # How far along the whole run is, 0 to 1: finished jobs plus part of the current one.
        frac = min(1.0, (self._done + self._within) / max(1, self._total))
        # The bar, in tenths of a percent.
        self.progress.setValue(int(round(1000 * frac)))
        # The text on the bar: the percent and what is going on.
        self.progress.setFormat(f"{100 * frac:.0f} %   {elide(self._detail, 80)}")

    def _tick(self):
        # While a run is going...
        if self.running():
            # ...show how long it has been running.
            self.lbl_status.setText(f"Running for {fc.hms(time.time() - self._t0)}.  Results go to {self.out_dir}")

    def _end(self):
        # Wait for the thread to finish.
        self._joined(self.thread_run)
        # Stop the timer.
        self.timer.stop()
        # Switch the buttons back.
        self._update_state()
        # Remember the settings.
        if self.persist:
            # Save them.
            self._save_settings()

    def _finished(self, summary, out_dir):
        # Fill the bar...
        self.progress.setValue(1000)
        # ...and say it is done.
        self.progress.setFormat("100 %   done")
        # Tidy up.
        self._end()
        # Show the result text.
        self.show_result(out_dir)
        # Switch to the Result tab.
        self.tabs.setCurrentIndex(1)
        # Say how long it took and where the results are.
        self.lbl_status.setText(f"Done in {fc.hms(time.time() - self._t0)}.  The results are in {out_dir}")

    def _failed(self, text):
        # Say it on the bar.
        self.progress.setFormat("stopped by an error")
        # Tidy up.
        self._end()
        # Show the first line of the message.
        self.lbl_status.setText("The run stopped: " + text.split("\n")[0])
        # Show the whole message in a box.
        QMessageBox.warning(self, "Filter test", text)

    def _was_stopped(self):
        # Say it on the bar.
        self.progress.setFormat("stopped")
        # Tidy up.
        self._end()
        # Say what is kept.
        self.lbl_status.setText("Stopped.  What was finished is kept: press Run again with the same settings and it goes on from there.")

    # ------------------------------------------------------------------------------------------------------------------ the result
    def show_result(self, folder):
        # Read the summary file.
        try:
            # Open it...
            with open(os.path.join(folder, "summary.txt"), encoding="utf-8") as f:
                # ...and show it.
                self.txt_result.setPlainText(f.read())
            # This is now the current results folder.
            self.out_dir = folder
        # It cannot be read...
        except OSError:
            # ...so say so.
            self.txt_result.setPlainText("The result of the last run cannot be read: " + folder)

    def _open_folder(self, path):
        # The folder is not there...
        if not path or not os.path.isdir(path):
            # ...so say so.
            self.lbl_status.setText("That folder is not there yet.")
            # Leave.
            return
        # Ask the system to open it.
        try:
            # On Windows...
            if hasattr(os, "startfile"):
                os.startfile(path)                                           # noqa: S606  (Windows)
            # Elsewhere...
            else:
                # (starts another program)
                import subprocess
                # ...ask the system to open the folder.
                subprocess.Popen(["xdg-open", path])
        # It did not work...
        except OSError as e:
            # ...so say why.
            self.lbl_status.setText(f"Cannot open {path}: {e}")

    def open_results_folder(self):
        # The current results folder, or else the main results folder.
        self._open_folder(self.out_dir or RESULTS)

    def open_good_folder(self):
        # The good dataset folder inside the current results.
        self._open_folder(os.path.join(self.out_dir, "good_dataset") if self.out_dir else "")

    def closeEvent(self, e):
        # A run is going: ask first.
        if self.running():
            # Ask whether to stop it and close.
            if QMessageBox.question(self, "Filter test", "A run is going.  Stop it and close?") != QMessageBox.StandardButton.Yes:
                # No: keep the window open.
                e.ignore()
                # Leave.
                return
            # Yes: stop the run...
            self.thread_run.request_stop()
            # ...and wait up to a minute for it.
            self.thread_run.wait(60000)
        # A download is going...
        if self.setting_up():
            # ...stop it...
            self.thread_setup.request_stop()
            # ...and wait up to 30 seconds.
            self.thread_setup.wait(30000)
        # A search for a Python is going...
        if self.thread_python and self.thread_python.isRunning():
            # ...stop it.
            self.thread_python.request_stop()
        # Wait up to 5 seconds for the other threads.
        for t in (self.thread_open, self.thread_python):
            # (only if they are running)
            if t and t.isRunning():
                # (wait)
                t.wait(5000)
        # Remember the settings.
        if self.persist:
            # Save them.
            self._save_settings()
        # Close the window.
        e.accept()


# ---------------------------------------------------------------------------------------------------------------------- the self-test
def selftest():
    """Makes up a small dataset (a zip and a project folder), checks that both are read, that the groups never mix, and, when a Python with PyTorch is found, runs the whole test on it."""
    # (deletes the temporary folder)
    import shutil
    # (makes it)
    import tempfile
    # (makes up the datasets)
    import ft_synth as fs
    # A temporary folder for everything the check makes.
    tmp = tempfile.mkdtemp(prefix="filter_test_selftest_")
    # The checks that failed.
    bad = []

    # Print ok or FAILED for one check, and remember the failures.
    def check(ok, what):
        # (the line)
        print(("ok      " if ok else "FAILED  ") + what, flush=True)
        # A failure...
        if not ok:
            # ...is remembered.
            bad.append(what)
    # Run the checks.
    try:
        # Check 1: a made-up dataset zip is read where it is.
        z = os.path.join(tmp, "made_up.zip")
        # Make it (the answer says which pictures are bad).
        truth = fs.make_zip(z)
        # Read it.
        ds = fc.open_dataset(z)
        # All its pictures are found and usable.
        check(len(ds["rows"]) == sum(truth["recordings"].values()) and all(r["ok"] for r in ds["rows"]), f"the zip is read in place: {ds['text']}")
        # Check 2: the same pictures as a project folder.
        proj = os.path.join(tmp, "made_up.annotator")
        # Make it.
        fs.make_project(proj)
        # Read it.
        pd = fc.open_dataset(proj)
        # It has the same number of pictures.
        check(len(pd["rows"]) == len(ds["rows"]), f"the project folder is read in place: {pd['text']}")
        # Check 3: split the recordings into groups.
        g = fc.make_groups(ds["rows"], {"folds": 3, "test_share": 20})
        # All the recordings that are in folds.
        names = [n for f in g["folds"] for n in f]
        # Each recording is in exactly one place: the test group or one fold.
        check(not (set(names) & set(g["test"])) and len(names) == len(set(names)) and set(names) | set(g["test"]) == set(g["sizes"]), "the test group and the folds hold each recording once")
        # Check 4: a trial keeps a part of every recording.
        thin = fc.thin_rows(ds["rows"], 4)
        # (some, but not all)
        check(0 < len(thin) < len(ds["rows"]), "a trial run keeps a part of every recording")
        # Look for a Python with PyTorch.
        info = fr.find_training_python("")
        # Report what was found; not finding one is not a failure.
        check(True, "Python with PyTorch: " + (f"{info['python']} (PyTorch {info['torch']})" if info.get("ok") else "none found, so the training part is not checked"))
        # Check 5, only with PyTorch: run the whole test on the made-up data.
        if info.get("ok"):
            # Small settings, so that it finishes quickly.
            S = {"folds": 3, "rounds": 2, "repeats": 1, "train_pictures": 150, "val_pictures": 40, "epochs": 15, "batch": 8, "imgsz": 96, "test_share": 20, "max_error": 40, "cores": 2, "export": True}
            # The launcher for the worker.
            L = fr.Launcher(os.path.join(tmp, "work"), info["python"], sites=info.get("sites"))
            # The results folder.
            out = os.path.join(tmp, "results")
            # The runner.
            R = fr.Runner(ds["rows"], S, out, L.run, log=lambda t: None, dataset_text=ds["text"])
            # Run the test.
            R.run()
            # The files that should exist afterwards.
            files = ("summary.txt", "summary.json", "pictures.csv", "good_pictures.csv", "rounds.csv", "good_dataset")
            # They were all written.
            check(all(os.path.exists(os.path.join(out, f)) for f in files), "the result files are written")
            # The good set holds almost none of the made-up bad pictures.
            check(not any(i in truth["bad"] for i in R.good) or sum(1 for i in R.good if i in truth["bad"]) <= max(2, len(R.good) // 20),
                  f"the good set holds almost none of the made-up bad pictures ({sum(1 for i in R.good if i in truth['bad'])} of {len(R.good)})")
        # Check 6, only with PyQt6: the window.
        if not QT_ERROR:
            # Draw the window in memory, with no screen.
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            # The Qt application.
            app = QApplication.instance() or QApplication([])
            # A window that neither loads nor saves settings.
            w = MainWindow(autoload=False, persist=False)
            # Show it.
            w.show()
            # Open the zip in it.
            w.open_dataset(z)
            # Wait up to 20 seconds for it to be read.
            w.thread_open.wait(20000)
            # Let the window handle the answer.
            app.processEvents()
            # The dataset is open and the maximum error starts at 26 percent.
            check(w.dataset is not None and w.sp_error.value() == 26.0, "the window opens a zip and starts with a maximum error of 26 %")
            # Close the window.
            w.close()
        # No PyQt6...
        else:
            # ...so the window is not checked.
            check(True, "PyQt6 is not here, so the window is not checked (" + QT_ERROR + ")")
    except Exception:                                                        # noqa: BLE001
        # Show the error.
        traceback.print_exc()
        # Count it as a failure.
        bad.append("an error")
    # Whatever happened...
    finally:
        # ...delete the temporary folder.
        shutil.rmtree(tmp, ignore_errors=True)
    # The overall result.
    print("filter test selftest " + ("FAILED: " + "; ".join(bad) if bad else "OK"))
    # Exit code 1 if anything failed.
    return 1 if bad else 0


def main(argv):
    # Asked for the checks...
    if "--selftest" in argv:
        # ...run them instead of the window.
        return selftest()
    # There is no PyQt6.
    if QT_ERROR:
        # Say so.
        print("This program needs PyQt6 (" + QT_ERROR + ").  The Python that comes with OpenPara has it.")
        # Exit code 2: cannot start.
        return 2
    # The Qt application.
    app = QApplication(sys.argv)
    # The window.
    win = MainWindow()
    # Show it.
    win.show()
    # Any dataset paths given on the command line.
    paths = [a for a in argv if not a.startswith("-") and os.path.exists(a)]
    # If there is one...
    if paths:
        # ...open the first.
        win.open_dataset(paths[0])
    # Run the window until it is closed.
    return app.exec()


# Only run when started as a program.
if __name__ == "__main__":
    # Pass main()'s result on as the exit code.
    sys.exit(main(sys.argv[1:]))
