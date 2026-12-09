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
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "trainer_code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ft_core as fc  # noqa: E402
import ft_run as fr  # noqa: E402
import ft_setup  # noqa: E402

try:
    from PyQt6.QtCore import QThread, Qt, QTimer, pyqtSignal
    from PyQt6.QtGui import QFontDatabase
    from PyQt6.QtWidgets import (QApplication, QCheckBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
                                 QProgressBar, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget)
    QT_ERROR = ""
except Exception as _e:                                                      # noqa: BLE001
    QT_ERROR = f"{type(_e).__name__}: {_e}"
    QMainWindow = QThread = QWidget = object                                  # so that the file can still be imported and the engine checked

    def pyqtSignal(*a, **k):                                                 # noqa: D103
        return None

HOME = os.path.abspath(os.environ.get("FILTERTEST_HOME") or HERE)       # where the settings, the kept jobs and the results go (the repo's Filter test.bat sets it to the repo folder)
SETTINGS = os.path.join(HOME, "filter_test_settings.json")
WORK = os.path.join(HOME, "work")                 # the kept results of single jobs: a job that was done is not done again
RESULTS = os.path.join(HOME, "results")           # one folder for each run
TRIAL = {"every": 20, "folds": 3, "repeats": 1, "train_pictures": 600, "val_pictures": 100, "epochs": 10}       # what "Trial run" changes


def elide(text, n=110):
    text = str(text)
    return text if len(text) <= n else text[:n // 2 - 1] + " ... " + text[-(n // 2 - 3):]


def job_count(s):
    """The number of networks a run trains: the range look is not one of them."""
    return s["rounds"] * s["folds"] + 2 * s["repeats"]


# ---------------------------------------------------------------------------------------------------------------------- threads
class OpenThread(QThread):
    """Opens the dataset (reads the list of pictures) without freezing the window."""
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            self.done.emit(fc.open_dataset(self.path))
        except Exception as e:                                               # noqa: BLE001
            self.failed.emit(str(e) if isinstance(e, (ValueError, OSError)) else f"{type(e).__name__}: {e}")


class PythonThread(QThread):
    """Looks for the Python that has PyTorch.  `first` is sent as soon as one works (the search then goes on looking for one with a GPU); `done` ends it."""
    first = pyqtSignal(object)
    done = pyqtSignal(object)

    def __init__(self, chosen):
        super().__init__()
        self.chosen = chosen
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        try:
            res = fr.find_training_python(self.chosen, first=self.first.emit, cancel=lambda: self._stop)
        except Exception as e:                                               # noqa: BLE001
            res = {"python": "", "ok": False, "torch": "", "cuda": False, "gpu": "", "error": f"{type(e).__name__}: {e}", "sites": [], "who": "", "notes": []}
        if not self._stop:
            self.done.emit(res)


class SetupThread(QThread):
    """Downloads PyTorch into the program's own folder (the first start only)."""
    log = pyqtSignal(str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        try:
            gpu = ft_setup.nvidia_gpu()
            kind = "cuda" if gpu else "cpu"
            self.log.emit(f"PyTorch is not on this computer yet.  Getting it into {ft_setup.packages_dir()}  (" + (f"an NVIDIA GPU was found: {gpu}; " if gpu else "no NVIDIA GPU was found; ")
                          + ft_setup.DOWNLOAD_TEXT[kind] + ", first start only).")
            self.done.emit(ft_setup.install_torch(kind, progress=lambda t: self.log.emit(t), stop=lambda: self._stop))
        except ft_setup.Cancelled:
            self.cancelled.emit()
        except Exception as e:                                               # noqa: BLE001
            self.failed.emit(str(e) if isinstance(e, ft_setup.SetupError) else f"{type(e).__name__}: {e}\n\n{traceback.format_exc(limit=6)}")


class RunThread(QThread):
    """The whole test, off the window's thread."""
    log = pyqtSignal(str)
    progress = pyqtSignal(str, int, int)
    detail = pyqtSignal(str, float)
    done = pyqtSignal(object, str)
    failed = pyqtSignal(str)
    stopped = pyqtSignal()

    def __init__(self, rows, settings, python, out_dir, dataset_text, sites=None):
        super().__init__()
        self.rows, self.settings, self.python, self.out_dir, self.dataset_text = rows, settings, python, out_dir, dataset_text
        self.sites = list(sites or [])                                        # OpenPara's PyTorch folders when that is the PyTorch in use
        self._stop = False
        self._log_file = None

    def request_stop(self):
        self._stop = True

    def _say(self, text):
        if self._log_file:
            try:
                self._log_file.write(text + "\n")
                self._log_file.flush()
            except OSError:
                pass
        self.log.emit(text)

    def _event(self, label, ev):
        kind = ev.get("event")
        if kind == "epoch":
            self.detail.emit(f"{label}: training, epoch {ev.get('epoch')}/{ev.get('epochs')}", 0.7 * float(ev.get("epoch", 0)) / max(1, int(ev.get("epochs") or 1)))
        elif kind == "stage" and ev.get("name") == "score":
            self.detail.emit(f"{label}: grading {ev.get('pictures'):,} pictures", 0.7)
        elif kind == "progress":
            self.detail.emit(f"{label}: grading, {ev.get('done'):,} of {ev.get('total'):,} pictures", 0.7 + 0.3 * float(ev.get("done", 0)) / max(1, int(ev.get("total") or 1)))
        elif kind == "log":
            self._say("    " + str(ev.get("text", "")))

    def run(self):
        try:
            os.makedirs(self.out_dir, exist_ok=True)
            self._log_file = open(os.path.join(self.out_dir, "log.txt"), "w", encoding="utf-8")
            fc.write_json(os.path.join(self.out_dir, "settings.json"), self.settings)
            launcher = fr.Launcher(WORK, self.python, on_event=self._event, stop=lambda: self._stop, sites=self.sites)
            runner = fr.Runner(self.rows, self.settings, self.out_dir, launcher.run, log=self._say, progress=lambda text, d, t: self.progress.emit(text, int(d), int(t)),
                               stop=lambda: self._stop, dataset_text=self.dataset_text)
            summary = runner.run()
            self.done.emit(summary, self.out_dir)
        except fr.Stopped:
            self._say("Stopped.  What was finished is kept: run again with the same settings and it goes on from there.")
            self.stopped.emit()
        except Exception as e:                                               # noqa: BLE001
            self._say("FAILED: " + str(e))
            self.failed.emit(str(e) if isinstance(e, (ValueError, RuntimeError)) else f"{type(e).__name__}: {e}\n\n{traceback.format_exc(limit=6)}")
        finally:
            if self._log_file:
                self._log_file.close()


# ---------------------------------------------------------------------------------------------------------------------- the window
class MainWindow(QMainWindow):
    def __init__(self, autoload=True, persist=True):
        """autoload: open the dataset used last time; persist: remember the settings when the window closes (both off for checks)."""
        super().__init__()
        self.persist = bool(persist)
        self.setWindowTitle("Filter test - does keeping only the pictures a Speck gets right give a better network?")
        self.resize(1100, 760)
        self.setAcceptDrops(True)
        self.dataset = None
        self.python_info = None
        self._python_serial = 0                                              # (which look for a Python is the current one: an older one's answers are dropped)
        self.thread_run = self.thread_open = self.thread_python = self.thread_setup = None
        self._setup_tried = False
        self.out_dir = ""
        self._detail = ""
        self._within = 0.0
        self._done = self._total = 0
        self._t0 = 0.0
        self.settings = self._read_settings() if autoload else {}
        self._build()
        self._apply_settings()
        self._find_python()
        self._update_state()
        if autoload:
            path = self.settings.get("dataset") or ""
            if path and os.path.exists(path):
                self.open_dataset(path)
            elif path:
                self.lbl_data.setText(elide(path) + "   (not found: choose the dataset again)")
            last = self.settings.get("last_results") or ""
            if last and os.path.isfile(os.path.join(last, "summary.txt")):
                self.show_result(last)

    @staticmethod
    def _joined(thread):
        """A thread's answer reaches the window a moment before the thread is quite finished; wait for that moment, so that the buttons are set by what is true."""
        if thread is not None and thread.isRunning():
            thread.wait(5000)

    # ------------------------------------------------------------------------------------------------------------------ settings file
    def _read_settings(self):
        d = fc.read_json(SETTINGS)
        return d if isinstance(d, dict) else {}

    def _save_settings(self):
        d = dict(self.settings)
        d.update({"dataset": self.dataset["path"] if self.dataset else d.get("dataset", ""), "max_error": self.sp_error.value(), "trial": self.chk_trial.isChecked(), "export": self.chk_export.isChecked(),
                  "folds": self.sp_folds.value(), "rounds": self.sp_rounds.value(), "repeats": self.sp_repeats.value(), "train_pictures": self.sp_train.value(), "val_pictures": self.sp_val.value(),
                  "epochs": self.sp_epochs.value(), "test_share": self.sp_test.value(), "seed": self.sp_seed.value(), "python": self.ed_python.text().strip(), "size": [self.width(), self.height()],
                  "last_results": self.out_dir or d.get("last_results", "")})
        fc.write_json(SETTINGS, d)

    def _apply_settings(self):
        s = fc.clean_settings(self.settings)
        try:
            w, h = self.settings.get("size") or (0, 0)
            if 800 <= int(w) <= 6000 and 600 <= int(h) <= 4000:
                self.resize(int(w), int(h))
        except (TypeError, ValueError):
            pass
        self.sp_error.setValue(s["max_error"])
        self.chk_trial.setChecked(bool(self.settings.get("trial", False)))
        self.chk_export.setChecked(bool(s["export"]) if "export" in self.settings else True)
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
        s = {"max_error": self.sp_error.value(), "export": self.chk_export.isChecked(), "folds": self.sp_folds.value(), "rounds": self.sp_rounds.value(), "repeats": self.sp_repeats.value(),
             "train_pictures": self.sp_train.value(), "val_pictures": self.sp_val.value(), "epochs": self.sp_epochs.value(), "test_share": self.sp_test.value(), "seed": self.sp_seed.value(),
             "python": self.ed_python.text().strip()}
        if self.chk_trial.isChecked():
            s.update(TRIAL)
        return fc.clean_settings(s)

    # ------------------------------------------------------------------------------------------------------------------ building the window
    def _spin(self, lo, hi, tip, value=0, prefix="", suffix=""):
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setValue(value)
        w.setPrefix(prefix)
        w.setSuffix(suffix)
        w.setToolTip(tip)
        w.valueChanged.connect(self._update_estimate)
        return w

    def _build(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        box = QGroupBox()
        g = QGridLayout(box)
        self.lbl_data = QLabel("(no dataset chosen)")
        self.lbl_data.setWordWrap(True)
        b_zip = QPushButton("Use a dataset zip...")
        b_zip.setToolTip("The Annotator's dataset zip (index.json, images and depth inside).  It is read where it is: nothing is unzipped.")
        b_zip.clicked.connect(self.choose_zip)
        b_proj = QPushButton("Use an Annotator project...")
        b_proj.setToolTip("An Annotator project folder (the .annotator folder with manifest.json).  It is read where it is: nothing is copied.")
        b_proj.clicked.connect(self.choose_project)
        self.lbl_info = QLabel("")
        self.lbl_info.setWordWrap(True)
        g.addWidget(QLabel("Dataset"), 0, 0)
        g.addWidget(self.lbl_data, 0, 1, 1, 3)
        g.addWidget(b_zip, 0, 4)
        g.addWidget(b_proj, 0, 5)
        g.addWidget(self.lbl_info, 1, 1, 1, 5)
        self.sp_error = QDoubleSpinBox()
        self.sp_error.setRange(*fc.LIMITS["max_error"])
        self.sp_error.setDecimals(1)
        self.sp_error.setSingleStep(1.0)
        self.sp_error.setValue(fc.DEFAULTS["max_error"])
        self.sp_error.setSuffix(" %")
        self.sp_error.setPrefix("Maximum error ")
        self.sp_error.setToolTip("A picture counts as good when its own error is at or under this: the median, over the picture's LiDAR dots, of how far off the network was (the Trainer's \"% off\").")
        self.chk_trial = QCheckBox("Trial run (one picture in 20, small and quick)")
        self.chk_trial.setToolTip("Uses one picture in 20 of every recording, 3 folds, 1 repeat, 600 training pictures and 10 epochs, just to see that everything works on your data.\n"
                                  "Those networks are barely trained, so few pictures will be under the maximum error: raise it (60 % or more) for a trial.")
        self.chk_trial.toggled.connect(self._update_estimate)
        self.chk_export = QCheckBox("Write the good set as a dataset the Trainer can import")
        self.chk_export.setToolTip("Copies the good pictures (and their depth) into the results folder, as one folder for each recording.  It needs as much disk space as the good pictures take.")
        self.btn_more = QPushButton("More settings")
        self.btn_more.setCheckable(True)
        self.btn_more.toggled.connect(self._toggle_more)
        g.addWidget(QLabel("Settings"), 2, 0)
        g.addWidget(self.sp_error, 2, 1)
        g.addWidget(self.chk_trial, 2, 2, 1, 2)
        g.addWidget(self.btn_more, 2, 5)
        g.addWidget(self.chk_export, 3, 1, 1, 4)
        # the other settings, out of the way
        self.more = QWidget()
        m = QGridLayout(self.more)
        m.setContentsMargins(0, 0, 0, 0)
        self.sp_folds = self._spin(2, 20, "How many groups of whole recordings the pictures are dealt into.  Each picture is graded by a network that was trained on the other groups.", 5, "Folds ")
        self.sp_rounds = self._spin(1, 10, "How many times the good set is made again from networks trained on the good pictures (it stops early when the set stops changing).", 2, "Rounds ")
        self.sp_repeats = self._spin(1, 10, "How many networks of each kind (A: random pictures, B: good pictures) are trained for the final check.", 3, "Repeats ")
        self.sp_train = self._spin(8, 100000, "How many pictures one network trains on (the Speck run in the Trainer used about 3,000).", 3000, "Train on ", " pictures")
        self.sp_val = self._spin(4, 20000, "How many pictures one network uses to choose its best epoch.", 400, "Choose the best epoch on ", " pictures")
        self.sp_epochs = self._spin(1, 1000, "Epochs of one network.", 50, "", " epochs")
        self.sp_test = QDoubleSpinBox()
        self.sp_test.setRange(*fc.LIMITS["test_share"])
        self.sp_test.setDecimals(0)
        self.sp_test.setValue(fc.DEFAULTS["test_share"])
        self.sp_test.setPrefix("Test group ")
        self.sp_test.setSuffix(" % of the pictures")
        self.sp_test.setToolTip("Whole recordings set aside for the final check.  Nothing is trained or filtered with them.")
        self.sp_seed = QSpinBox()
        self.sp_seed.setRange(0, 999999)
        self.sp_seed.setValue(1)
        self.sp_seed.setPrefix("Seed ")
        self.sp_seed.setToolTip("Changes which recordings are in the test group and the folds, and which pictures are picked.")
        self.ed_python = QLineEdit()
        self.ed_python.setPlaceholderText("(looked for by itself)")
        self.ed_python.setToolTip("The python.exe that has PyTorch, when the program does not find it by itself.")
        self.ed_python.editingFinished.connect(self._find_python)
        b_py = QPushButton("Choose...")
        b_py.clicked.connect(self.choose_python)
        for k, w in enumerate((self.sp_folds, self.sp_rounds, self.sp_repeats, self.sp_train, self.sp_val, self.sp_epochs)):
            m.addWidget(w, k // 3, k % 3)
        m.addWidget(self.sp_test, 2, 0)
        m.addWidget(self.sp_seed, 2, 1)
        m.addWidget(QLabel("Python with PyTorch"), 3, 0)
        m.addWidget(self.ed_python, 3, 1, 1, 2)
        m.addWidget(b_py, 3, 3)
        self.more.setVisible(False)
        g.addWidget(self.more, 4, 0, 1, 6)
        self.lbl_estimate = QLabel("")
        self.lbl_estimate.setWordWrap(True)
        self.lbl_python = QLabel("Looking for a Python with PyTorch ...")
        self.lbl_python.setWordWrap(True)
        self.btn_setup = QPushButton("Get PyTorch again")
        self.btn_setup.setToolTip("Downloads PyTorch into this program's own folder (the \"packages\" folder next to it).  It needs an internet connection.")
        self.btn_setup.clicked.connect(lambda: self._start_setup(force=True))
        self.btn_setup.setVisible(False)
        g.addWidget(self.lbl_estimate, 5, 1, 1, 5)
        g.addWidget(self.lbl_python, 6, 1, 1, 4)
        g.addWidget(self.btn_setup, 6, 5)
        self.btn_run = QPushButton("Run")
        self.btn_run.setStyleSheet("font-weight: bold;")
        self.btn_run.clicked.connect(self.run)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setToolTip("Stops after the network that is training now is abandoned.  What was finished is kept; run again with the same settings to go on.")
        self.btn_stop.clicked.connect(self.stop)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(True)
        self.progress.setFormat("")
        g.addWidget(self.btn_run, 7, 0)
        g.addWidget(self.progress, 7, 1, 1, 4)
        g.addWidget(self.btn_stop, 7, 5)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(2, 1)
        root.addWidget(box)
        self.tabs = QTabWidget()
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(5000)
        self.txt_log.setFont(mono)
        self.txt_result = QPlainTextEdit()
        self.txt_result.setReadOnly(True)
        self.txt_result.setFont(mono)
        self.txt_result.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.txt_result.setPlainText("The result appears here when a run is finished.")
        result = QWidget()
        rl = QVBoxLayout(result)
        rl.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.btn_folder = QPushButton("Open the results folder")
        self.btn_folder.clicked.connect(self.open_results_folder)
        self.btn_good = QPushButton("Open the good dataset folder")
        self.btn_good.clicked.connect(self.open_good_folder)
        row.addWidget(self.btn_folder)
        row.addWidget(self.btn_good)
        row.addStretch(1)
        rl.addLayout(row)
        rl.addWidget(self.txt_result, 1)
        self.tabs.addTab(self.txt_log, "Progress")
        self.tabs.addTab(result, "Result")
        root.addWidget(self.tabs, 1)
        self.lbl_status = QLabel("Choose the dataset (or drop the zip or the project folder on this window), set the maximum error, and press Run.")
        self.lbl_status.setWordWrap(True)
        root.addWidget(self.lbl_status)
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._tick)

    def _toggle_more(self, on):
        self.more.setVisible(bool(on))
        self.btn_more.setText("Fewer settings" if on else "More settings")

    # ------------------------------------------------------------------------------------------------------------------ the dataset
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p and (os.path.isdir(p) or p.lower().endswith(".zip")):
                self.open_dataset(p)
                return

    def choose_zip(self):
        start = os.path.dirname(self.dataset["path"]) if self.dataset else (self.settings.get("dataset") and os.path.dirname(self.settings["dataset"])) or ""
        path, _ = QFileDialog.getOpenFileName(self, "Choose the dataset zip", start, "Dataset zip (*.zip);;All files (*)")
        if path:
            self.open_dataset(path)

    def choose_project(self):
        start = os.path.dirname(self.dataset["path"]) if self.dataset else ""
        path = QFileDialog.getExistingDirectory(self, "Choose the Annotator project folder", start)
        if path:
            self.open_dataset(path)

    def open_dataset(self, path):
        if self.running():
            return
        self.dataset = None
        self.lbl_data.setText(elide(path))
        self.lbl_info.setText("Reading the list of pictures ...")
        self.lbl_status.setText("Opening the dataset: only its list is read, not the pictures.")
        self._update_state()
        self.thread_open = OpenThread(path)
        self.thread_open.done.connect(self._dataset_opened)
        self.thread_open.failed.connect(self._dataset_failed)
        self.thread_open.start()

    def _dataset_opened(self, ds):
        self._joined(self.thread_open)
        self.dataset = ds
        self.lbl_data.setText(elide(ds["path"]))
        self.lbl_info.setText(ds["text"])
        self.lbl_status.setText("Ready.  Press Run.")
        self._update_state()

    def _dataset_failed(self, text):
        self._joined(self.thread_open)
        self.dataset = None
        self.lbl_info.setText("")
        self.lbl_status.setText("This dataset cannot be used: " + text)
        self._update_state()

    # ------------------------------------------------------------------------------------------------------------------ the Python that trains
    def choose_python(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose the python.exe that has PyTorch", "", "Python (python.exe python);;All files (*)")
        if path:
            self.ed_python.setText(path)
            self._find_python()

    def _find_python(self):
        if self.setting_up():
            return
        if self.thread_python and self.thread_python.isRunning():                # an older look is still going: end it first
            self.thread_python.request_stop()
            self.thread_python.wait(15000)
        self.python_info = None
        self.lbl_python.setText("Looking for a Python with PyTorch ...  (OpenPara's own PyTorch is tried first; the first check of a freshly downloaded one can take a few minutes while Windows looks at its files)")
        self.btn_setup.setVisible(False)
        self._update_state()
        self._python_serial += 1
        n = self._python_serial
        self.thread_python = PythonThread(self.ed_python.text().strip())
        self.thread_python.first.connect(lambda info, n=n: self._python_first(info) if n == self._python_serial else None)
        self.thread_python.done.connect(lambda info, n=n: self._python_found(info) if n == self._python_serial else None)
        self.thread_python.start()

    @staticmethod
    def _python_text(info):
        """Which Python trains, with which PyTorch."""
        src = f" from {info['who']}" if info.get("who") else ""
        return (f"Training with {info['python']}  (PyTorch {info['torch']}{src}, " + (f"GPU: {info['gpu']}" if info.get("cuda") else "no GPU found: it will be slow") + ")")

    def _python_first(self, info):
        """A Python that works was found; the search goes on for one with a GPU, but Run need not wait for it."""
        if self.setting_up() or not info.get("ok") or self.python_info:
            return
        self.python_info = info
        self.lbl_python.setText(self._python_text(info) + "  Still looking for one that can use the GPU ...")
        if not self.running():
            self.lbl_status.setText("Ready.  Press Run." if self.dataset else "Choose the dataset (or drop the zip or the project folder on this window), set the maximum error, and press Run.")
        self._update_state()

    def _python_found(self, info):
        self._joined(self.thread_python)
        if self.running() and self.python_info and self.python_info.get("ok"):
            self.lbl_python.setText(self._python_text(self.python_info))         # a run is going with the first one found: it keeps it
            return
        self.python_info = info
        chosen = self.ed_python.text().strip()
        own_ok = (not chosen) or ft_setup.is_own_python(chosen)           # PyTorch is only downloaded for the Python that runs this window, never for one the person chose
        notes = "  " + ("; ".join(n[0].upper() + n[1:] for n in info["notes"]) + ".") if info.get("notes") else ""
        self.btn_setup.setText("Get PyTorch again")
        if info.get("ok"):
            text = self._python_text(info) + notes
            offer = bool(info.get("nvidia")) and not info.get("cuda") and own_ok and not ft_setup.has_packages()
            if offer:
                text += f"  This computer has an NVIDIA GPU ({info['nvidia']}) that this PyTorch cannot use: \"Get PyTorch for the GPU\" downloads one that can (about 3 GB)."
                self.btn_setup.setText("Get PyTorch for the GPU")
            self.lbl_python.setText(text)
            self.btn_setup.setVisible(offer and not self.setting_up())
            if not self.running():
                self.lbl_status.setText("Ready.  Press Run." if self.dataset else "Choose the dataset (or drop the zip or the project folder on this window), set the maximum error, and press Run.")
        elif own_ok and not self._setup_tried and not self.setting_up() and not ft_setup.has_packages():
            self._start_setup()
            return
        elif own_ok and ft_setup.has_packages():
            err = info.get("error", "")
            hint = ("  On Windows this usually means the Microsoft Visual C++ Redistributable is missing: install it from https://aka.ms/vs/17/release/vc_redist.x64.exe and start this again."
                    if any(w in err for w in ("DLL", "WinError", "dll")) else "")
            self.lbl_python.setText("PyTorch is in this program's packages folder but could not be started" + (f" ({elide(err, 160)})" if err else "") + "." + hint +
                                    "  Closing the program and starting it again sometimes fixes it; \"Get PyTorch again\" downloads it afresh.")
            self.btn_setup.setVisible(not self.setting_up())
        else:
            self.lbl_python.setText("No Python with PyTorch was found" + (f" ({elide(info.get('error', ''), 120)})" if info.get("error") else "") + ".  " +
                                    ("Press \"Get PyTorch again\" to download it into this folder." if own_ok else "Choose another python.exe under More settings, or clear the box so the program gets its own."))
            self.btn_setup.setVisible(own_ok and not self.setting_up())
        self._update_state()

    # ------------------------------------------------------------------------------------------------------------------ getting PyTorch (the first start only)
    def setting_up(self):
        return bool(self.thread_setup and self.thread_setup.isRunning())

    def _start_setup(self, force=False):
        if self.setting_up() or self.running():
            return
        self._setup_tried = True
        self.python_info = None
        self.btn_setup.setVisible(False)
        self.tabs.setCurrentIndex(0)
        self.lbl_python.setText("Getting PyTorch into this program's own folder (first start only; this needs an internet connection and takes a few minutes) ...")
        self.progress.setRange(0, 0)
        self.progress.setFormat("")
        self.thread_setup = SetupThread()
        self.thread_setup.log.connect(self._setup_log)
        self.thread_setup.done.connect(self._setup_done)
        self.thread_setup.failed.connect(self._setup_failed)
        self.thread_setup.cancelled.connect(self._setup_cancelled)
        self.thread_setup.start()
        self._update_state()

    def _setup_log(self, text):
        self.txt_log.appendPlainText(text)
        self.lbl_status.setText(elide(text, 160))

    def _setup_end(self):
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFormat("")

    def _setup_done(self, res):
        self._joined(self.thread_setup)
        self._setup_end()
        self.txt_log.appendPlainText("PyTorch is in place.  Checking it ...")
        self._find_python()

    def _setup_failed(self, text):
        self._joined(self.thread_setup)
        self._setup_end()
        self.txt_log.appendPlainText("Getting PyTorch failed: " + text)
        self.lbl_python.setText("PyTorch could not be downloaded: " + text.split("\n")[0][:200])
        self.lbl_status.setText("PyTorch could not be downloaded.  Press \"Get PyTorch again\" when this computer is online.")
        self.btn_setup.setVisible(True)
        self._update_state()
        QMessageBox.warning(self, "Filter test", "PyTorch could not be downloaded into this program's folder.\n\n" + text)

    def _setup_cancelled(self):
        self._joined(self.thread_setup)
        self._setup_end()
        self.txt_log.appendPlainText("Getting PyTorch was stopped.")
        self.lbl_python.setText("Getting PyTorch was stopped.")
        self.btn_setup.setVisible(True)
        self._update_state()

    # ------------------------------------------------------------------------------------------------------------------ state
    def running(self):
        return bool(self.thread_run and self.thread_run.isRunning())

    def _update_state(self):
        busy = self.running()
        setting_up = self.setting_up()
        opening = bool(self.thread_open and self.thread_open.isRunning())
        ready = bool(self.dataset) and bool(self.python_info and self.python_info.get("ok")) and not busy and not opening and not setting_up
        self.btn_run.setEnabled(ready)
        self.btn_stop.setEnabled(busy or setting_up)
        for w in (self.sp_error, self.chk_trial, self.chk_export, self.more):
            w.setEnabled(not busy)
        self._update_estimate()

    def _update_estimate(self, *_):
        s = self.current_settings()
        n = job_count(s)
        text = (f"{n} networks to train at most ({s['rounds']} rounds of {s['folds']} folds, then {2 * s['repeats']} for the final check), each for up to {s['epochs']} epochs on {s['train_pictures']:,} pictures. "
                "The first one shows how long they take; the time left is shown after it.")
        if self.dataset:
            rows = fc.thin_rows(self.dataset["rows"], s["every"])
            ok = sum(1 for r in rows if r["ok"])
            text = f"{ok:,} pictures are used" + (" (a trial: one in " + str(s["every"]) + ")" if s["every"] > 1 else "") + ".  " + text
        self.lbl_estimate.setText(text)

    # ------------------------------------------------------------------------------------------------------------------ running
    def run(self):
        if self.running() or not self.dataset:
            return
        if not (self.python_info and self.python_info.get("ok")):
            QMessageBox.warning(self, "Filter test", "No Python with PyTorch was found yet.  Open More settings and choose the python.exe that has it.")
            return
        s = self.current_settings()
        rows = fc.thin_rows(self.dataset["rows"], s["every"])
        try:
            fc.make_groups(rows, s)
        except ValueError as e:
            QMessageBox.warning(self, "Filter test", str(e))
            return
        self.out_dir = os.path.join(RESULTS, time.strftime("%Y%m%d_%H%M%S") + f"_max{s['max_error']:g}" + ("_trial" if s["every"] > 1 else ""))
        text = self.dataset["text"] + (f" (a trial: one picture in {s['every']})" if s["every"] > 1 else "")
        self.txt_log.clear()
        self.tabs.setCurrentIndex(0)
        self._done, self._total, self._within, self._detail = 0, 1 + job_count(s), 0.0, ""
        self._t0 = time.time()
        self.thread_run = RunThread(rows, s, self.python_info["python"], self.out_dir, text, self.python_info.get("sites"))
        self.thread_run.log.connect(self._log)
        self.thread_run.progress.connect(self._progress)
        self.thread_run.detail.connect(self._detail_changed)
        self.thread_run.done.connect(self._finished)
        self.thread_run.failed.connect(self._failed)
        self.thread_run.stopped.connect(self._was_stopped)
        self.thread_run.start()
        self.timer.start()
        self.lbl_status.setText("Running.  Results go to " + self.out_dir)
        self._save_settings() if self.persist else None
        self._update_state()

    def stop(self):
        if self.running():
            self.thread_run.request_stop()
            self.btn_stop.setEnabled(False)
            self.lbl_status.setText("Stopping ...")
        elif self.setting_up():
            self.thread_setup.request_stop()
            self.btn_stop.setEnabled(False)
            self.lbl_status.setText("Stopping the download ...")

    def _log(self, text):
        self.txt_log.appendPlainText(text)

    def _progress(self, text, done, total):
        self._done, self._total, self._within = done, max(1, total), 0.0
        self._detail = text
        self._paint_progress()

    def _detail_changed(self, text, within):
        self._detail, self._within = text, within
        self._paint_progress()

    def _paint_progress(self):
        frac = min(1.0, (self._done + self._within) / max(1, self._total))
        self.progress.setValue(int(round(1000 * frac)))
        self.progress.setFormat(f"{100 * frac:.0f} %   {elide(self._detail, 80)}")

    def _tick(self):
        if self.running():
            self.lbl_status.setText(f"Running for {fc.hms(time.time() - self._t0)}.  Results go to {self.out_dir}")

    def _end(self):
        self._joined(self.thread_run)
        self.timer.stop()
        self._update_state()
        if self.persist:
            self._save_settings()

    def _finished(self, summary, out_dir):
        self.progress.setValue(1000)
        self.progress.setFormat("100 %   done")
        self._end()
        self.show_result(out_dir)
        self.tabs.setCurrentIndex(1)
        self.lbl_status.setText(f"Done in {fc.hms(time.time() - self._t0)}.  The results are in {out_dir}")

    def _failed(self, text):
        self.progress.setFormat("stopped by an error")
        self._end()
        self.lbl_status.setText("The run stopped: " + text.split("\n")[0])
        QMessageBox.warning(self, "Filter test", text)

    def _was_stopped(self):
        self.progress.setFormat("stopped")
        self._end()
        self.lbl_status.setText("Stopped.  What was finished is kept: press Run again with the same settings and it goes on from there.")

    # ------------------------------------------------------------------------------------------------------------------ the result
    def show_result(self, folder):
        try:
            with open(os.path.join(folder, "summary.txt"), encoding="utf-8") as f:
                self.txt_result.setPlainText(f.read())
            self.out_dir = folder
        except OSError:
            self.txt_result.setPlainText("The result of the last run cannot be read: " + folder)

    def _open_folder(self, path):
        if not path or not os.path.isdir(path):
            self.lbl_status.setText("That folder is not there yet.")
            return
        try:
            if hasattr(os, "startfile"):
                os.startfile(path)                                           # noqa: S606  (Windows)
            else:
                import subprocess
                subprocess.Popen(["xdg-open", path])
        except OSError as e:
            self.lbl_status.setText(f"Cannot open {path}: {e}")

    def open_results_folder(self):
        self._open_folder(self.out_dir or RESULTS)

    def open_good_folder(self):
        self._open_folder(os.path.join(self.out_dir, "good_dataset") if self.out_dir else "")

    def closeEvent(self, e):
        if self.running():
            if QMessageBox.question(self, "Filter test", "A run is going.  Stop it and close?") != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.thread_run.request_stop()
            self.thread_run.wait(60000)
        if self.setting_up():
            self.thread_setup.request_stop()
            self.thread_setup.wait(30000)
        if self.thread_python and self.thread_python.isRunning():
            self.thread_python.request_stop()
        for t in (self.thread_open, self.thread_python):
            if t and t.isRunning():
                t.wait(5000)
        if self.persist:
            self._save_settings()
        e.accept()


# ---------------------------------------------------------------------------------------------------------------------- the self-test
def selftest():
    """Makes up a small dataset (a zip and a project folder), checks that both are read, that the groups never mix, and, when a Python with PyTorch is found, runs the whole test on it."""
    import shutil
    import tempfile
    import ft_synth as fs
    tmp = tempfile.mkdtemp(prefix="filter_test_selftest_")
    bad = []

    def check(ok, what):
        print(("ok      " if ok else "FAILED  ") + what, flush=True)
        if not ok:
            bad.append(what)
    try:
        z = os.path.join(tmp, "made_up.zip")
        truth = fs.make_zip(z)
        ds = fc.open_dataset(z)
        check(len(ds["rows"]) == sum(truth["recordings"].values()) and all(r["ok"] for r in ds["rows"]), f"the zip is read in place: {ds['text']}")
        proj = os.path.join(tmp, "made_up.annotator")
        fs.make_project(proj)
        pd = fc.open_dataset(proj)
        check(len(pd["rows"]) == len(ds["rows"]), f"the project folder is read in place: {pd['text']}")
        g = fc.make_groups(ds["rows"], {"folds": 3, "test_share": 20})
        names = [n for f in g["folds"] for n in f]
        check(not (set(names) & set(g["test"])) and len(names) == len(set(names)) and set(names) | set(g["test"]) == set(g["sizes"]), "the test group and the folds hold each recording once")
        thin = fc.thin_rows(ds["rows"], 4)
        check(0 < len(thin) < len(ds["rows"]), "a trial run keeps a part of every recording")
        info = fr.find_training_python("")
        check(True, "Python with PyTorch: " + (f"{info['python']} (PyTorch {info['torch']})" if info.get("ok") else "none found, so the training part is not checked"))
        if info.get("ok"):
            S = {"folds": 3, "rounds": 2, "repeats": 1, "train_pictures": 150, "val_pictures": 40, "epochs": 15, "batch": 8, "imgsz": 96, "test_share": 20, "max_error": 40, "cores": 2, "export": True}
            L = fr.Launcher(os.path.join(tmp, "work"), info["python"], sites=info.get("sites"))
            out = os.path.join(tmp, "results")
            R = fr.Runner(ds["rows"], S, out, L.run, log=lambda t: None, dataset_text=ds["text"])
            R.run()
            files = ("summary.txt", "summary.json", "pictures.csv", "good_pictures.csv", "rounds.csv", "good_dataset")
            check(all(os.path.exists(os.path.join(out, f)) for f in files), "the result files are written")
            check(not any(i in truth["bad"] for i in R.good) or sum(1 for i in R.good if i in truth["bad"]) <= max(2, len(R.good) // 20),
                  f"the good set holds almost none of the made-up bad pictures ({sum(1 for i in R.good if i in truth['bad'])} of {len(R.good)})")
        if not QT_ERROR:
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            app = QApplication.instance() or QApplication([])
            w = MainWindow(autoload=False, persist=False)
            w.show()
            w.open_dataset(z)
            w.thread_open.wait(20000)
            app.processEvents()
            check(w.dataset is not None and w.sp_error.value() == 26.0, "the window opens a zip and starts with a maximum error of 26 %")
            w.close()
        else:
            check(True, "PyQt6 is not here, so the window is not checked (" + QT_ERROR + ")")
    except Exception:                                                        # noqa: BLE001
        traceback.print_exc()
        bad.append("an error")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("filter test selftest " + ("FAILED: " + "; ".join(bad) if bad else "OK"))
    return 1 if bad else 0


def main(argv):
    if "--selftest" in argv:
        return selftest()
    if QT_ERROR:
        print("This program needs PyQt6 (" + QT_ERROR + ").  The Python that comes with OpenPara has it.")
        return 2
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    paths = [a for a in argv if not a.startswith("-") and os.path.exists(a)]
    if paths:
        win.open_dataset(paths[0])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
