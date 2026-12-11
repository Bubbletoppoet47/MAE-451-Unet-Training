"""ft_run.py - the filter test: grade every picture with models that never saw its recording, keep the good ones, and check that the good ones train a better model.

    Runner(rows, settings, results_dir, run_task, ...).run()

`rows` are the pictures (ft_core.open_dataset), `run_task(spec)` trains and scores one network (Launcher.run: it starts ft_worker.py in the Python that has PyTorch; a test can give its own).
Everything here is plain Python and numpy.  What it does, in order (see ft_core's docstring for the idea):

    range      one look at the dots, so every network answers over the same range
    rounds     round 1: fold k is graded by a new network trained on random pictures of the other folds;  round 2 and on: trained on the GOOD pictures of the other folds; a picture is good
               when its own error (the median over its dots) is at or under the maximum error;  it stops when the good set stops changing
    split      the good set into good training and good validation, by whole recording
    check      A = networks trained on random pictures, B = networks trained on the good pictures (the same number, from the same recordings), both scored on the TEST GROUP, which nothing
               else ever touched.  This is the number that says whether filtering helps.
    files      summary.txt / summary.json, pictures.csv, accepted.csv, rounds.csv, and the good set written as a dataset the Trainer can import

A model that was already trained for the same pictures and settings is not trained again (Launcher keeps each result), so a run that was stopped goes on where it was.
"""
import json  # reads the worker's progress lines and the probe's answer
import os  # file paths and folders
import subprocess  # starts the worker and the probe
import sys  # the running Python
import threading  # a helper thread that watches for Stop
import time  # measures how long things take

import numpy as np  # numpy: averages and sorting

import ft_core as fc  # the data side: settings, groups, numbers
import ft_setup  # finding and setting up PyTorch

# This file's folder.
HERE = os.path.dirname(os.path.abspath(__file__))
# The worker program that trains and scores one network.
WORKER = os.path.join(HERE, "ft_worker.py")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # on Windows, no console window pops up


class Stopped(Exception):
    """The person pressed Stop."""


# ---------------------------------------------------------------- the Python with PyTorch
# The little program the probe runs: it reports whether numpy, Pillow and PyTorch can be imported, the PyTorch version, and whether there is a GPU.
_PROBE = (ft_setup.SITE_HOOK + "import json\ntry:\n    import numpy, PIL, torch\n    c = torch.cuda.is_available()\n"
          "    print(json.dumps({'ok': True, 'torch': torch.__version__, 'cuda': bool(c), 'gpu': torch.cuda.get_device_name(0) if c else ''}))\n"
          "except Exception as e:\n    print(json.dumps({'ok': False, 'error': type(e).__name__ + ': ' + str(e)}))\n")


def probe_python(exe, timeout=300, sites=None, who="", cancel=None):
    """What a Python can do for the network: {"python", "ok", "torch", "cuda", "gpu", "error", "sites", "who"}.
    sites: PyTorch folders of OpenPara's to read from (ft_setup.openpara_sites); who says whose they are.  cancel() -> True ends the check at once."""
    # The answer so far: not working, nothing known yet.
    out = {"python": exe, "ok": False, "torch": "", "cuda": False, "gpu": "", "error": "", "sites": list(sites or []), "who": who}
    # Run the probe.
    try:
        # Start that Python with the probe program (-c) and capture what it prints.
        proc = subprocess.Popen([exe, "-c", _PROBE], stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                creationflags=NO_WINDOW, env=ft_setup.child_env(exe, sites=sites))
        # Start the clock.
        t0 = time.time()
        # Wait for the probe to finish, looking up twice a second...
        while True:
            # Wait a little.
            try:
                # Wait up to half a second for it to finish.
                stdout, stderr = proc.communicate(timeout=0.5)
                # It finished.
                break
            # Not finished yet.
            except subprocess.TimeoutExpired:
                # The person cancelled...
                if cancel and cancel():
                    # ...so stop the probe...
                    proc.kill()
                    # ...and collect what is left.
                    proc.communicate()
                    # Say why.
                    out["error"] = "stopped"
                    # Leave.
                    return out
                # It is taking too long...
                if time.time() - t0 > timeout:
                    # ...so stop it...
                    proc.kill()
                    # ...and collect what is left.
                    proc.communicate()
                    # Say why.
                    out["error"] = f"it did not answer in {int(timeout)} seconds"
                    # Leave.
                    return out
        # The probe's answer is a line that starts with a curly bracket.
        line = [x for x in stdout.splitlines() if x.startswith("{")]
        # There is one.
        if line:
            # Take the last such line as the answer.
            out.update(json.loads(line[-1]))
        # There is none.
        else:
            # Use the last line of the error text, cut to 200 characters.
            out["error"] = (stderr or stdout or "no answer").strip().splitlines()[-1][:200]
    # The Python would not start, or gave an answer that cannot be read.
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        # Say what went wrong.
        out["error"] = f"{type(e).__name__}: {e}"
    # The answer.
    return out


def candidate_pythons(chosen=""):
    """Pythons that might have PyTorch, best guesses first (the ones the Trainer looks at too)."""
    # The Pythons found so far.
    found = []

    # Add a Python if the file exists and it is not listed yet.
    def add(p):
        # (the checks)
        if p and os.path.isfile(p) and os.path.normcase(os.path.abspath(p)) not in [os.path.normcase(x) for x in found]:
            # Add it with its full path.
            found.append(os.path.abspath(p))
    # The one the person chose comes first...
    add(chosen)
    # ...then the ones named in environment variables...
    for v in ("FILTERTEST_PYTHON", "OPARA_TRAIN_PYTHON", "GIMBLE_TRAIN_PYTHON"):
        # (each one that is set)
        add(os.environ.get(v))
    # ...then the Python that is running...
    add(sys.executable)
    # (finds programs on the search path)
    import shutil
    # ...then python and python3 from the search path...
    for n in ("python", "python3"):
        # (wherever they are found)
        add(shutil.which(n))
    # ...then likely places under the user's home folder.
    home = os.path.expanduser("~")
    # The file names differ between Windows and the others.
    exe, sub = ("python.exe", "Scripts") if os.name == "nt" else ("bin/python", "bin")
    # (finds folders by pattern)
    import glob
    # Folders where a Python environment may live (conda, venv and project folders).
    for n in ("miniconda3", "anaconda3", "Miniconda3", "Anaconda3", ".conda", "venv", ".venv", "yolo_venv", "TrashDetection/venv", "TrashDetection/.venv", "TrashDetection_training/venv",
              "TrashDetection_training/.venv", "Gimble/venv", "Gimble/.venv", "yolo_runs/venv"):
        # The folder under home.
        base = os.path.join(home, *n.split("/"))
        # A Python directly in it...
        add(os.path.join(base, exe))
        # ...or in its Scripts or bin folder.
        add(os.path.join(base, sub, "python.exe" if os.name == "nt" else "python"))
        # Each conda environment inside it.
        for envdir in glob.glob(os.path.join(base, "envs", "*")):
            # Its Python.
            add(os.path.join(envdir, exe))
    # The per-user program folder on Windows.
    local = os.environ.get("LOCALAPPDATA", "")
    # If there is one...
    if local:
        # ...OpenPara's own Python, in either of its two possible places.
        add(os.path.join(local, "Programs", "OpenPara Playground", "python", "python.exe"))
        # (the second place)
        add(os.path.join(local, "OpenPara Playground", "python", "python.exe"))
    # The Pythons, best guesses first.
    return found


def candidates(chosen=""):
    """[(python.exe, sites, who)] in the order they are tried: the one the person chose, the ones named in the environment, OpenPara's own PyTorch (read where it is, the Trainer's first),
    then the Pythons that candidate_pythons lists (the window's own, with the packages this program downloaded, comes first among those)."""
    # The list to give back, and the combinations already added.
    out, seen = [], set()

    # Add one Python (with its PyTorch folders), once only.
    def add(exe, sites=None, who=""):
        # A key made of the Python's path and its PyTorch folders.
        k = (os.path.normcase(os.path.abspath(exe)), tuple(sites or ()))
        # Not added before.
        if exe and k not in seen:
            # Remember it.
            seen.add(k)
            # Add it to the list.
            out.append((exe, list(sites or []), who))
    # The Pythons that might have PyTorch.
    first = candidate_pythons(chosen)
    # The ones the person or the environment named.
    named = []
    # The person chose one...
    if chosen:
        # ...so it counts as named.
        named.append(os.path.abspath(chosen))
    # The environment variables may name some too.
    for v in ("FILTERTEST_PYTHON", "OPARA_TRAIN_PYTHON", "GIMBLE_TRAIN_PYTHON"):
        # Only if the variable is set and the file exists.
        if os.environ.get(v) and os.path.isfile(os.environ[v]):
            # Add it.
            named.append(os.path.abspath(os.environ[v]))
    # The named ones go first, in the order they were found...
    for exe in first:
        # (only those that were named)
        if any(os.path.normcase(exe) == os.path.normcase(n) for n in named):
            # (add it)
            add(exe)
    # ...then OpenPara's own Python...
    own = ft_setup.own_python()
    # ...paired with each PyTorch that OpenPara already has...
    for site, who in ft_setup.openpara_sites():
        # (one entry per PyTorch folder)
        add(own, [site], who)
    # ...then all the others.
    for exe in first:
        # (each one, without special PyTorch folders)
        add(exe)
    # The candidates in the order they are tried.
    return out


def find_training_python(chosen="", say=None, first=None, cancel=None):
    """The first Python that has PyTorch (one with a GPU is preferred).  -> its probe dict, or the last one tried with "ok" False.
    first(info) is called as soon as a Python that works is found when the search goes on looking for one with a GPU, so that the window need not wait for the rest.
    The probe dict of the Python that is returned has "notes": what was wrong with the PyTorch that this program downloaded or that OpenPara has, when it was tried and did not start."""
    # The best working Python so far, the last one tried, whether the window has been told, and notes on PyTorch that would not start.
    best, last, told, notes = None, None, False, []
    # Try the candidates in order.
    for n, (exe, sites, who) in enumerate(candidates(chosen)):
        # The person cancelled...
        if cancel and cancel():
            # ...so stop looking.
            break
        # Ask this one what it can do.
        info = probe_python(exe, sites=sites, who=who, cancel=cancel)
        # Remember it as the last one tried.
        last = info
        # If the window wants to hear about it...
        if say:
            # ...show what the probe found.
            say(f"  {exe}" + (f" with {who}'s PyTorch" if who else "") + ": " + (f"PyTorch {info['torch']}, " + (f"GPU {info['gpu']}" if info["cuda"] else "no GPU") if info["ok"] else "no PyTorch (" + info["error"][:80] + ")"))
        # A PyTorch that this program or OpenPara supplied did not start...
        if not info["ok"] and info["error"] != "stopped" and (sites or (ft_setup.is_own_python(exe) and ft_setup.has_packages())):
            # ...so make a note of why.
            notes.append(("the PyTorch of " + who if who else "the PyTorch in this program's packages folder") + " could not be started (" + info["error"][:120] + ")")
        # This Python has PyTorch.
        if info["ok"]:
            # Take it at once if it has a GPU, or if it is the one the person chose.
            if info["cuda"] or (chosen and n == 0 and os.path.normcase(os.path.abspath(exe)) == os.path.normcase(os.path.abspath(chosen))):
                # Add the notes.
                info["notes"] = notes
                return info                                      # (a Python the person chose is used as it is, with or without a GPU)
            # Otherwise keep the first working one, in case nothing better turns up.
            if best is None:
                # (keep it)
                best = info
                # Tell the window about it straight away, once.
                if first and not told:
                    # (only once)
                    told = True
                    # (tell the window)
                    first(dict(info))
    # The best working Python, else the last one tried, else a "none found" answer.
    res = best or last or {"python": "", "ok": False, "torch": "", "cuda": False, "gpu": "", "error": "no Python was found", "sites": [], "who": ""}
    # Add the notes.
    res["notes"] = notes
    # Add a note if the computer has an NVIDIA card that this PyTorch cannot use.
    return _with_gpu_note(res)


def _with_gpu_note(info):
    """A PyTorch without a GPU in a computer that has an NVIDIA one: the window offers the download of the GPU build."""
    # PyTorch works but cannot use a GPU.
    if info.get("ok") and not info.get("cuda"):
        # Look for an NVIDIA card.
        try:
            # Note its name, if the computer has one.
            info["nvidia"] = ft_setup.nvidia_gpu() or ""
        except Exception:                                                    # noqa: BLE001
            # The check failed: note no card.
            info["nvidia"] = ""
    # The answer, with the note.
    return info


class Launcher:
    """run(spec) -> the result of one job.  Results are kept in <work_dir>/tasks/<key>/result.json: a job that was done is not done again."""

    # Remember where to work, which Python to use, who to tell and how to stop.
    def __init__(self, work_dir, python, on_event=None, stop=None, sites=None):
        # Keep them (the folder as a full path; a stop function that never stops if none was given).
        self.work_dir, self.python, self.on_event, self.stop = os.path.abspath(work_dir), python, on_event, stop or (lambda: False)
        self.sites = list(sites or [])                       # OpenPara's PyTorch folders when that is the PyTorch in use (read, never written)

    # Run one job and give back its result.
    def run(self, spec):
        # A code made from everything that decides this job's result.
        key = fc.task_key(spec)
        # The job's own folder.
        tdir = os.path.join(self.work_dir, "tasks", key)
        # A result saved by an earlier run, if there is one.
        done = fc.read_json(os.path.join(tdir, "result.json"))
        # It worked then...
        if done and done.get("ok"):
            # ...so mark it as kept from before...
            done["cached"] = True
            # ...and use it.
            return done
        # Make the job's folder.
        os.makedirs(tdir, exist_ok=True)
        # The STOP file the worker watches for.
        stop_file = os.path.join(tdir, "STOP")
        # An old one left from an earlier run...
        if os.path.exists(stop_file):
            # ...is removed.
            os.remove(stop_file)
        # The job description, with the output folder added.
        job = dict(spec, out=tdir)
        # Save it for the worker to read.
        fc.write_json(os.path.join(tdir, "job.json"), job)
        # Run the worker with this Python (-u: no output buffering) on the job file.
        cmd = [self.python, "-u", WORKER, os.path.join(tdir, "job.json")]
        # Its environment: UTF-8 output, no buffering, and the PyTorch folders if there are any.
        env = ft_setup.child_env(self.python, {"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}, sites=self.sites)
        # Start the worker, collecting what it prints.
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", cwd=HERE, env=env,
                                creationflags=NO_WINDOW)
        # Set when the worker has ended.
        finished = threading.Event()

        # Runs in a helper thread: waits for the Stop button.
        def watch():
            # Look twice a second until the worker ends.
            while not finished.wait(0.5):
                # The person pressed Stop.
                if self.stop():
                    # Ask the worker to stop.
                    try:
                        # Create the STOP file; the worker ends itself when it sees it.
                        open(stop_file, "w").close()
                    # If that fails...
                    except OSError:
                        # ...carry on.
                        pass
                    # If the worker is still running 30 seconds later...
                    if not finished.wait(30):
                        # ...stop it by force.
                        proc.kill()
                    # The watcher is done.
                    return
        # Start the watcher.
        threading.Thread(target=watch, daemon=True).start()
        # The last lines the worker printed that are not progress lines.
        tail = []
        # Read the worker's output until it ends.
        try:
            # Keep everything it prints in a log file.
            with open(os.path.join(tdir, "log.txt"), "w", encoding="utf-8") as lg:
                # Each line the worker prints.
                for line in proc.stdout:
                    # Into the log.
                    lg.write(line)
                    # Progress lines start with FT and hold JSON.
                    if line.startswith("FT "):
                        # Read them.
                        try:
                            # The JSON after the FT.
                            ev = json.loads(line[3:])
                        # A line that is not valid JSON...
                        except ValueError:
                            # ...is ignored.
                            continue
                        # If someone is listening...
                        if self.on_event:
                            # ...pass the event on.
                            self.on_event(spec.get("label", ""), ev)
                    # Any other line...
                    else:
                        # ...is remembered, in case it explains an error.
                        tail.append(line.rstrip())
                        # Only the last 25.
                        del tail[:-25]
            # The worker's exit code.
            code = proc.wait()
        # However it ended...
        finally:
            # ...tell the watcher to stop...
            finished.set()
            # ...and if the worker is somehow still running...
            if proc.poll() is None:
                # ...stop it.
                proc.kill()
        # The person stopped it...
        if self.stop():
            # ...so leave.
            raise Stopped()
        # The worker's result file.
        res = fc.read_json(os.path.join(tdir, "result.json"))
        # It failed.
        if code != 0 or not res or not res.get("ok"):
            # The reason: the worker's own error, else the last four lines it printed, else the exit code.
            why = (res or {}).get("error") or ("; ".join(tail[-4:]) if tail else f"the worker ended with code {code}")
            # Say which job failed and why.
            raise RuntimeError(f"{spec.get('label', 'a job')} failed: {why}")
        # The result.
        return res


# ---------------------------------------------------------------- the filter test
# Runs the whole filter test.
class Runner:
    # Keep the settings and set up the counters.
    def __init__(self, rows, settings, results_dir, run_task, log=print, progress=None, stop=None, dataset_text=""):
        # All the pictures.
        self.rows = rows
        # The cleaned settings.
        self.s = fc.clean_settings(settings)
        # The results folder.
        self.out = os.path.abspath(results_dir)
        # The function that trains and scores one network.
        self.run_task = run_task
        # Where text messages go.
        self.log = log
        # Where progress goes (nowhere if not given).
        self.progress = progress or (lambda text, done, total: None)
        # How to ask whether to stop.
        self.stop = stop or (lambda: False)
        # A sentence describing the dataset.
        self.dataset_text = dataset_text
        # Jobs done, and jobs to do.
        self.done, self.total = 0, 0
        # How long each job took, for the time estimate.
        self.task_seconds = []
        # When the run began.
        self.t_start = time.time()

    # ---- bookkeeping
    # Stop the run if the person pressed Stop.
    def _check(self):
        # Pressed?
        if self.stop():
            # Then leave.
            raise Stopped()

    # A text such as ", about 2 h 05 min to go".
    def _eta(self):
        # Jobs still to do.
        left = max(0, self.total - self.done)
        # No estimate is possible yet...
        if not self.task_seconds or not left:
            # ...so say nothing.
            return ""
        # Jobs left times the average time of a job so far.
        return f", about {fc.hms(left * float(np.mean(self.task_seconds)))} to go"

    def _do(self, spec):
        """One job, with the log and progress lines around it."""
        # Stop here if the person pressed Stop.
        self._check()
        # The job's name.
        label = spec["label"]
        # Tell the window that this job has started.
        self.progress(f"{label}: working ...", self.done, self.total)
        # Log how many pictures it trains on, picks the best epoch on and grades.
        self.log(f"[{self.done + 1}/{self.total}] {label}: {len(spec.get('train', []))} pictures to train on, {len(spec.get('val', []))} to pick the best epoch on, {len(spec.get('score', []))} to grade")
        # Start the clock.
        t0 = time.time()
        # Run the job.
        res = self.run_task(spec)
        # How long it took.
        dt = time.time() - t0
        # One more job done.
        self.done += 1
        # Only a job that really ran counts for the time estimate.
        if not res.get("cached"):
            # Note its time.
            self.task_seconds.append(dt)
        # A trained network: log how it did.
        if spec["kind"] == "train_score":
            # Its scores over all the dots.
            pooled = res.get("pooled") or {}
            # The median error.
            mr = pooled.get("median_rel")
            # Log the time, the best epoch, how many pictures were graded and the median error.
            self.log(f"    done in {fc.hms(dt)}{' (kept from an earlier run)' if res.get('cached') else ''}: best epoch {res.get('best_epoch')}/{res.get('epochs')}, "
                     f"graded {res.get('graded', 0):,} of {res.get('scored', 0):,} pictures" + (f", median error at the dots {100 * mr:.1f} %" if mr is not None else ""))
        # Tell the window it is done, and how long the rest should take.
        self.progress(f"{label}: done{self._eta()}", self.done, self.total)
        # The job's result.
        return res

    # ---- the plan
    def _setup(self):
        # The settings.
        s = self.s
        # The pictures that can be graded.
        self.ok_rows = [r for r in self.rows if r["ok"]]
        # The test group and the folds.
        self.groups = fc.make_groups(self.rows, s)
        # The gradable pictures of each recording.
        self.by_sess = fc.sessions_of(self.ok_rows)
        # The test group's pictures.
        self.test_rows = [r for n in self.groups["test"] for r in self.by_sess[n]]
        # The pictures of each fold.
        self.fold_rows = [[r for n in f for r in self.by_sess[n]] for f in self.groups["folds"]]
        # All pictures that are not in the test group.
        self.nontest_rows = [r for f in self.fold_rows for r in f]
        # The number of folds.
        self.K = len(self.groups["folds"])
        # The training settings the worker needs.
        self.cfg = fc.cfg_for_worker(s)
        # Jobs in all: the range, every fold in every round, and two models for each repeat of the check.
        self.total = 1 + s["rounds"] * self.K + 2 * s["repeats"]

    # The description of one job.
    def _spec(self, label, kind, train, val, score, seed):
        # Its kind, name, settings, range and seed, and the three picture lists cut down to what the worker needs.
        return {"kind": kind, "label": label, "cfg": self.cfg, "range_m": self.range_m, "seed": int(seed), "train": [fc.row_for_worker(r) for r in train],
                "val": [fc.row_for_worker(r) for r in val], "score": [fc.row_for_worker(r) for r in score]}

    # The job that grades fold k: train on the other folds, score fold k.
    def _grade_task(self, rnd, k, good_prev):
        # The settings.
        s = self.s
        # The recordings of all the other folds.
        pool_sess = [n for j, f in enumerate(self.groups["folds"]) if j != k for n in f]
        # Their pictures.
        pool_all = [r for n in pool_sess for r in self.by_sess[n]]
        # Some of those recordings are held back to pick the best epoch on.
        val_sess = set(fc.pick_sessions({n: len(self.by_sess[n]) for n in pool_sess}, s["val_share"], fc.rng_for(s["seed"], "val", k)))
        # The pictures to train on: all of them in round 1, afterwards only the good ones of the round before.
        use = pool_all if good_prev is None else [r for r in pool_all if r["id"] in good_prev]
        # The training pictures: those not in the held-back recordings.
        train_pool = [r for r in use if r["session"] not in val_sess]
        # The held-back pictures.
        val_pool = [r for r in use if r["session"] in val_sess]
        # Too few good ones held back...
        if len(val_pool) < 20:
            # ...so use all the held-back recordings' pictures.
            val_pool = [r for r in pool_all if r["session"] in val_sess]
        # Too few pictures to train on.
        if len(train_pool) < 20:
            # Say that the maximum error is probably too strict.
            raise ValueError(f"Round {rnd}: only {len(train_pool)} good pictures are left to train fold {k + 1}'s model on: the maximum error ({s['max_error']:g} %) is too strict for this data, "
                             "or the first round's models were poor. Raise the maximum error and run again.")
        # The job: an evenly spread choice of training and held-back pictures, scoring the whole fold, with a seed for this round and fold.
        spec = self._spec(f"round {rnd}, fold {k + 1} of {self.K}", "train_score", fc.even_pick(train_pool, s["train_pictures"]), fc.even_pick(val_pool, s["val_pictures"]), self.fold_rows[k],
                          s["seed"] * 1000 + rnd * 20 + k)
        # The job.
        return spec

    # ---- the whole test
    def run(self):
        # The settings.
        s = self.s
        # Make the results folder.
        os.makedirs(self.out, exist_ok=True)
        # Work out the groups and the number of jobs.
        self._setup()
        # How many pictures can be graded, and how many there are.
        n_ok, n_all = len(self.ok_rows), len(self.rows)
        # Log what data this is.
        self.log(f"{self.dataset_text or f'{n_all:,} pictures'}; {n_ok:,} can be graded.")
        # Log the test group.
        self.log(f"Test group (never used for training or filtering): {len(self.groups['test'])} recordings, {len(self.test_rows):,} pictures.")
        # Log each fold.
        for k, f in enumerate(self.groups["folds"]):
            # (its recordings and pictures)
            self.log(f"Fold {k + 1}: {len(f)} recordings, {len(self.fold_rows[k]):,} pictures")
        # Log the main settings.
        self.log(f"Settings: good = at most {s['max_error']:g} % off, {s['rounds']} rounds at most, {s['repeats']} models of each kind in the final check, seed {s['seed']}.")
        # Tell the window what comes first.
        self.progress("Looking at the dots ...", 0, self.total)
        # First job: look at the dots of 300 pictures to find the range the networks answer over.
        res = self._do({"kind": "range", "label": "the distance range", "cfg": {"cores": s["cores"]}, "seed": s["seed"],
                        "sample": [fc.row_for_worker(r) for r in fc.even_pick(self.nontest_rows, 300)]})
        # Keep the range.
        self.range_m = float(res["range_m"])
        # Log it.
        self.log(f"    the networks answer up to {self.range_m:g} m")

        # ---- the rounds
        # The results of each round, and the good pictures of the round before (none yet).
        self.rounds, good_prev = [], None
        # One round at a time.
        for rnd in range(1, s["rounds"] + 1):
            # Every picture's result in this round.
            results = {}
            # One fold at a time.
            for k in range(self.K):
                # Train on the other folds and grade this fold.
                out = self._do(self._grade_task(rnd, k, good_prev))
                # Each graded picture...
                for p in out["pictures"]:
                    # ...gets its fold number...
                    p["fold"] = k
                    # ...and is saved.
                    results[p["id"]] = p
            # The good pictures: those at or under the maximum error.
            good = {i for i, p in results.items() if p["err"] <= s["max_error"] / 100.0}
            # The count, median and mean of all the errors.
            st = fc.picture_scores([p["err"] for p in results.values()], s["max_error"])
            # How much the good set changed since the last round (nothing to compare in round 1).
            change = None if good_prev is None else len(good ^ good_prev) / max(1, len(good_prev))
            # Save everything about this round.
            self.rounds.append({"round": rnd, "results": results, "good": good, "scores": st, "change": change, "graded_of": len(self.nontest_rows)})
            # Log how many are good and how much changed.
            self.log(f"Round {rnd}: {len(good):,} of {len(results):,} graded pictures are good ({100 * len(good) / max(1, len(results)):.1f} %); median error of all graded {100 * (st['median'] or 0):.1f} %"
                     + ("" if change is None else f"; {100 * change:.1f} % of the good set changed since round {rnd - 1}"))
            # No picture is good...
            if not good:
                # ...so the maximum error is too low.
                raise ValueError(f"Round {rnd}: no picture is at or under {s['max_error']:g} % off. Raise the maximum error and run again.")
            # The next round trains on these.
            good_prev = good
            # The good set has hardly changed...
            if change is not None and 100 * change < s["stop_growth"]:
                # ...say so...
                self.log("The good set has stopped changing: no more rounds are needed.")
                # ...and stop the rounds.
                break
        # Now the number of jobs is known exactly.
        self.total = self.done + 2 * s["repeats"]
        # The final good set.
        self.good = good_prev
        # The last round's results.
        self.final = self.rounds[-1]

        # ---- the good set, split by recording
        # The good pictures.
        good_rows = [r for r in self.nontest_rows if r["id"] in self.good]
        # How many good pictures each recording has.
        gsizes = {}
        # Count them...
        for r in good_rows:
            # ...recording by recording.
            gsizes[r["session"]] = gsizes.get(r["session"], 0) + 1
        # One recording cannot be split in two.
        if len(gsizes) < 2:
            # Say so.
            raise ValueError(f"The good set holds pictures from only {len(gsizes)} recording(s), so it cannot be split into training and validation by recording. Raise the maximum error and run again.")
        # Choose whole recordings for good validation.
        self.good_val_sess = set(fc.pick_sessions(gsizes, s["val_share"], fc.rng_for(s["seed"], "good-val")))
        # The rest of the good pictures are for training.
        self.good_train = [r for r in good_rows if r["session"] not in self.good_val_sess]
        # The good validation pictures.
        self.good_val = [r for r in good_rows if r["session"] in self.good_val_sess]
        # Log the split.
        self.log(f"The good set: {len(good_rows):,} pictures in {len(gsizes)} recordings; good training {len(self.good_train):,} pictures ({len(gsizes) - len(self.good_val_sess)} recordings), good validation "
                 f"{len(self.good_val):,} pictures ({len(self.good_val_sess)} recordings).")

        # ---- the check
        # The results of the A models and of the B models.
        self.control = {"A": [], "B": []}
        # The recordings of the good training pictures.
        train_sess = {r["session"] for r in self.good_train}
        # Model A picks its pictures from those same recordings, good or not.
        a_pool = [r for r in self.nontest_rows if r["session"] in train_sess]
        # And its validation pictures from the recordings of B's validation set.
        a_val_pool = [r for r in self.nontest_rows if r["session"] in self.good_val_sess]
        # Repeat the pair of models.
        for rep in range(s["repeats"]):
            # A different offset each time, so each repeat picks different pictures.
            off = rep / max(1, s["repeats"])
            # B trains on an evenly spread choice of the good pictures...
            b_train = fc.even_pick(self.good_train, s["train_pictures"], off)
            # ...and picks its best epoch on good ones too.
            b_val = fc.even_pick(self.good_val, s["val_pictures"], off)
            # A gets the same number of pictures, good or not...
            a_train = fc.even_pick(a_pool, len(b_train), off)
            # ...and the same number of validation pictures.
            a_val = fc.even_pick(a_val_pool, len(b_val), off)
            # The seed for this repeat.
            seed = s["seed"] * 1000 + 900 + rep
            # Train A, then B.
            for name, tr, va, what in (("A", a_train, a_val, "random pictures"), ("B", b_train, b_val, "good pictures")):
                # Train it and score it on the test group.
                out = self._do(self._spec(f"check {rep + 1} of {s['repeats']}: model {name} ({what})", "train_score", tr, va, self.test_rows, seed))
                # Keep the result.
                self.control[name].append(out)
        # Gather all the numbers.
        self.summary = self._summary()
        # Write the tables and the summary.
        self._write_files()
        # If the good set should be written as a dataset...
        if s["export"]:
            # ...tell the window...
            self.progress("Writing the good set as a dataset ...", self.done, self.total)
            # ...write it and note where it is...
            self.summary["good_dataset"] = self._export_dataset()
            # ...and save the summary again with that.
            fc.write_json(os.path.join(self.out, "summary.json"), self._json_safe(self.summary))
        # Log that the run is finished.
        self.log("Done in " + fc.hms(time.time() - self.t_start) + f". The results are in {self.out}")
        # Tell the window.
        self.progress("Done", self.total, self.total)
        # The summary.
        return self.summary

    # ---- numbers
    def _check_numbers(self):
        """The final check: for A and B the scores on the test group, their mean over the repeats, and who won each pair."""
        # The settings.
        s = self.s
        # The numbers for A and for B.
        out = {}
        # Both kinds of model.
        for name in ("A", "B"):
            # Its results, one per repeat.
            runs = self.control[name]
            # The median error over all dots for each repeat (not-a-number if missing).
            med = [r["pooled"]["median_rel"] if r["pooled"].get("median_rel") is not None else float("nan") for r in runs]
            # The share of dots within 20 percent for each repeat.
            w20 = [r["pooled"]["within_20"] if r["pooled"].get("within_20") is not None else float("nan") for r in runs]
            # The picture-by-picture numbers for each repeat.
            pic = [fc.picture_scores([p["err"] for p in r["pictures"]], s["max_error"]) for r in runs]
            # The median error in each distance band, averaged over the repeats.
            bands = []
            # Each band.
            for bi in range(len(fc.BANDS)):
                # This band's median error from each repeat that has one.
                v = [r["pooled"]["bands"][bi]["median_rel"] for r in runs if len(r["pooled"].get("bands", [])) > bi and r["pooled"]["bands"][bi]["median_rel"] is not None]
                # The average (nothing if none).
                bands.append(float(np.mean(v)) if v else None)
            # Everything for this kind of model, with the averages over the repeats.
            out[name] = {"median_rel": med, "within_20": w20, "picture_median": [x["median"] for x in pic], "picture_mean": [x["mean"] for x in pic], "share_ok": [x["share_ok"] for x in pic],
                         "mean_median_rel": float(np.nanmean(med)), "mean_within_20": float(np.nanmean(w20)), "bands": bands, "train_pictures": [r.get("train_pictures") for r in runs],
                         "best_epoch": [r.get("best_epoch") for r in runs], "graded": [r.get("graded") for r in runs]}
        # A's and B's median errors, repeat by repeat.
        a, b = out["A"]["median_rel"], out["B"]["median_rel"]
        # In how many pairs B did better (a lower error).
        out["pairs_b_better"] = int(sum(1 for x, y in zip(a, b) if y < x))
        # How many pairs there are.
        out["pairs"] = len(a)
        # How much lower B's average median error is (negative if it is higher).
        out["improvement"] = float(np.nanmean(a) - np.nanmean(b))
        # How far the models of one kind differ among themselves: highest minus lowest.
        out["spread_a"] = float(max(a) - min(a)) if len(a) > 1 else None
        # The same for B.
        out["spread_b"] = float(max(b) - min(b)) if len(b) > 1 else None
        # All the numbers.
        return out

    def _easier_numbers(self):
        """Is the good set just the easy pictures?  The graded pictures of the last round, good against the rest: how far, how sharp, how many dots, and which recordings."""
        # The last round's results.
        res = self.final["results"]
        # The rows by picture id.
        by_id = {r["id"]: r for r in self.nontest_rows}
        # The graded pictures.
        ids = list(res)
        # Their errors...
        err = [res[i]["err"] for i in ids]
        # ...the distances of their dots...
        dist = [res[i]["dist"] for i in ids]
        # ...their dot counts...
        dots = [by_id[i]["dots"] for i in ids]
        # ...and their sharpness (not-a-number when missing).
        sharp = [by_id[i]["sharpness"] if by_id[i]["sharpness"] is not None else np.nan for i in ids]
        # Which of them are good.
        isgood = np.array([i in self.good for i in ids])

        # The median of the values v picked out by the yes/no list m, ignoring unusable values.
        def med(v, m):
            # Only the picked values.
            v = np.asarray(v, np.float64)[m]
            # Only the real numbers.
            v = v[np.isfinite(v)]
            # Nothing if none are left.
            return float(np.median(v)) if len(v) else None
        # The lines of the table.
        rows = []
        # Distance, dot count and sharpness...
        for name, v in (("distance of the dots (m, median)", dist), ("dots in the picture (median)", dots), ("sharpness of the picture (median)", sharp)):
            # ...each with the median for the good pictures, the others and all.
            rows.append({"what": name, "good": med(v, isgood), "not_good": med(v, ~isgood), "all": med(v, np.ones(len(ids), bool))})
        # The share of pictures in each distance band: all against good.
        shares = {"all": fc.band_shares(dist), "good": fc.band_shares(np.asarray(dist)[isgood])}
        # The good share of each recording.
        rec = []
        # Each recording...
        for n in sorted(self.by_sess):
            # ...except the test group...
            if n in self.groups["test"]:
                # ...which was not graded.
                continue
            # This recording's graded pictures.
            mine = [i for i in ids if by_id[i]["session"] == n]
            # Its picture count, graded count, good count and good share.
            rec.append({"recording": n, "pictures": len(self.by_sess[n]), "graded": len(mine), "good": sum(1 for i in mine if i in self.good),
                        "good_share": (sum(1 for i in mine if i in self.good) / len(mine)) if mine else None})
        # All of it, plus how the picture errors rank-correlate with sharpness, dot count and distance.
        return {"rows": rows, "band_shares": shares, "recordings": rec,
                "corr_sharpness": fc.rank_correlation(err, sharp), "corr_dots": fc.rank_correlation(err, dots), "corr_distance": fc.rank_correlation(err, dist)}

    def _summary(self):
        # The settings.
        s = self.s
        # Everything in one dictionary: settings, data, range, counts, groups, rounds, the good set, the check, the easy-pictures check and the total time.
        return {"settings": s, "data": self.dataset_text, "range_m": self.range_m, "graded_pictures": len(self.ok_rows), "pictures": len(self.rows),
                "test": {"recordings": self.groups["test"], "pictures": len(self.test_rows)}, "folds": [{"recordings": f, "pictures": len(self.fold_rows[i])} for i, f in enumerate(self.groups["folds"])],
                "rounds": [{"round": r["round"], "graded": len(r["results"]), "good": len(r["good"]), "median_error": r["scores"]["median"], "change": r["change"]} for r in self.rounds],
                "good": {"pictures": len(self.good), "recordings": len({r["session"] for r in self.good_train + self.good_val}), "train_pictures": len(self.good_train),
                         "train_recordings": len({r["session"] for r in self.good_train}), "val_pictures": len(self.good_val), "val_recordings": len(self.good_val_sess),
                         "share_of_graded": len(self.good) / max(1, len(self.final["results"]))},
                "check": self._check_numbers(), "easier": self._easier_numbers(), "seconds": time.time() - self.t_start}

    @staticmethod
    def _json_safe(o):
        # Sets become sorted lists, numpy numbers become ordinary ones, anything else becomes text.
        return json.loads(json.dumps(o, default=lambda x: sorted(x) if isinstance(x, set) else (float(x) if isinstance(x, (np.floating,)) else (int(x) if isinstance(x, np.integer) else str(x)))))

    # ---- files
    def _write_files(self):
        # summary.json: all the numbers.
        fc.write_json(os.path.join(self.out, "summary.json"), self._json_safe(self.summary))
        # summary.txt: the same in words.
        with open(os.path.join(self.out, "summary.txt"), "w", encoding="utf-8") as f:
            # (the text)
            f.write(summary_text(self.summary))
        # Which fold each picture is in.
        fold_of = {r["id"]: k for k, fr in enumerate(self.fold_rows) for r in fr}
        # Whether each good picture is for training or for validation.
        side = {r["id"]: "train" for r in self.good_train}
        # (the validation ones)
        side.update({r["id"]: "val" for r in self.good_val})
        # The columns of pictures.csv, with an error column for every round.
        head = ["id", "recording", "index", "role", "fold"] + [f"error_round{r['round']}_percent" for r in self.rounds] + ["distance_m", "dots", "sharpness", "good", "good_side"]
        # One line per picture.
        rows = []
        # Each gradable picture.
        for r in self.ok_rows:
            # Its id.
            i = r["id"]
            # A test picture, or a graded one.
            role = "test" if r["session"] in self.groups["test"] else "graded"
            # Its error in each round, in per cent (empty when it was not graded in that round).
            errs = [("" if i not in rd["results"] else round(100 * rd["results"][i]["err"], 2)) for rd in self.rounds]
            # Its result in the last round.
            last = self.final["results"].get(i)
            # The line: id, recording, number, role, fold, errors, distance, dots, sharpness, good (1 or 0) and side.
            rows.append([i, r["session"], r["index"], role, fold_of.get(i, "") if role == "graded" else "", *errs, "" if not last else round(last["dist"], 2), r["dots"],
                         "" if r["sharpness"] is None else r["sharpness"], 1 if i in self.good else 0, side.get(i, "")])
        # Write pictures.csv.
        fc.write_csv(os.path.join(self.out, "pictures.csv"), head, rows)
        # Write good_pictures.csv: the good pictures with their side and error.
        fc.write_csv(os.path.join(self.out, "good_pictures.csv"), ["id", "recording", "index", "side", "error_percent"],
                     [[r["id"], r["session"], r["index"], side[r["id"]], round(100 * self.final["results"][r["id"]]["err"], 2)] for r in self.good_train + self.good_val])
        # Write rounds.csv: one line per round.
        fc.write_csv(os.path.join(self.out, "rounds.csv"), ["round", "graded", "good", "good_share_percent", "median_error_percent", "changed_percent"],
                     [[r["round"], len(r["results"]), len(r["good"]), round(100 * len(r["good"]) / max(1, len(r["results"])), 2), round(100 * (r["scores"]["median"] or 0), 2),
                       "" if r["change"] is None else round(100 * r["change"], 2)] for r in self.rounds])

    def _export_dataset(self):
        """The good set as a dataset the Trainer's Import corrected data... takes: one folder for each recording (index.csv, images/, depth/, meta.json), wholly good training or wholly good
        validation, and dataset.json."""
        # (writes the index files)
        import csv
        # The Trainer's code that knows the dataset format.
        import lidar_fix as lf
        # The good_dataset folder.
        dest = os.path.join(self.out, "good_dataset")
        # An old one...
        if os.path.isdir(dest):
            # (deletes folders)
            import shutil
            # ...is deleted first.
            shutil.rmtree(dest)
        # Make the folder.
        os.makedirs(dest)
        # Which sides (train, val) each recording is used for.
        sides = {}
        # Training pictures...
        for r in self.good_train:
            # ...mark their recording as train.
            sides.setdefault(r["session"], set()).add("train")
        # Validation pictures...
        for r in self.good_val:
            # ...mark their recording as val.
            sides.setdefault(r["session"], set()).add("val")
        # A folder name for each recording and side.
        names = lf.dataset_names(sides, 1)
        # The start of dataset.json.
        summary = {"format": lf.DATASET_FORMAT, "name": "filter test good set", "version": 1, "made": time.strftime("%Y-%m-%d %H:%M"), "recordings": []}
        # (reads pictures out of the dataset zip)
        import zipsrc
        # One folder per recording and side.
        for (sess, side), name in sorted(names.items(), key=lambda kv: kv[1]):
            # Its pictures, in order.
            frames = sorted((r for r in (self.good_train if side == "train" else self.good_val) if r["session"] == sess), key=lambda r: r["index"])
            # Its folder.
            folder = os.path.join(dest, name)
            # Make its pictures folder...
            os.makedirs(os.path.join(folder, "images"))
            # ...and its depth folder.
            os.makedirs(os.path.join(folder, "depth"))
            # The lines of its index.csv.
            rows = []
            # Each picture.
            for r in frames:
                # Its file name: the picture number, six digits.
                stem = f"{int(r['index']):06d}"
                # The picture and its depth picture.
                for src, rel in ((r["image"], f"images/{stem}.jpg"), (r["depth"], f"depth/{stem}.png")):
                    # Where this file goes.
                    target = os.path.join(folder, *rel.split("/"))
                    # It is inside the dataset zip...
                    if zipsrc.is_zip_path(src):
                        # ...so read it out...
                        with open(target, "wb") as fh:
                            # ...and write it.
                            fh.write(zipsrc.read_bytes(src))
                    # Otherwise it is a file on disk.
                    else:
                        # Link it...
                        try:
                            # ...with a hard link, which takes no extra disk space...
                            os.link(src, target)
                        # ...or if that is not possible...
                        except OSError:
                            # (copies files)
                            import shutil
                            # ...copy it.
                            shutil.copyfile(src, target)
                # The picture's line in index.csv.
                rows.append({"idx": int(r["index"]), "image": f"images/{stem}.jpg", "depth": f"depth/{stem}.png", "lidar": "", "time_unix": "" if r.get("time_unix") is None else r["time_unix"],
                             "depth_pixels": r["dots"], "sharpness": "" if r["sharpness"] is None else r["sharpness"]})
            # Write the recording's index.csv.
            with open(os.path.join(folder, "index.csv"), "w", newline="", encoding="utf-8") as fh:
                # (with its column names)
                w = csv.DictWriter(fh, fieldnames=["idx", "image", "depth", "lidar", "time_unix", "depth_pixels", "sharpness"])
                # The header row...
                w.writeheader()
                # ...then all the lines.
                w.writerows(rows)
            # Write its meta.json.
            fc.write_json(os.path.join(folder, "meta.json"), lf.meta_for_export({}, side, 1, "filter test", []))
            # Add it to dataset.json's list.
            summary["recordings"].append({"name": name, "side": side, "pictures": len(rows), "edited": 0, "dots": int(sum(r["dots"] for r in frames))})
        # Write dataset.json.
        fc.write_json(os.path.join(dest, "dataset.json"), summary)
        # Log where it went.
        self.log(f"The good set is written as a dataset: {dest}")
        # The folder.
        return dest


# ---------------------------------------------------------------- the summary, in words
def _pct(x, digits=1):
    # A percent text such as "12.3 %", or a dash when there is no number.
    return "-" if x is None else f"{100 * x:.{digits}f} %"


def _num(x):
    # One decimal place, or a dash when there is no number.
    return "-" if x is None else f"{x:.1f}"


def summary_text(S):
    """The results in plain words (what summary.txt and the window show)."""
    # The parts of the summary: settings, check, good set, easy-pictures check.
    s, c, g, e = S["settings"], S["check"], S["good"], S["easier"]
    # The lines of the text, built up from here: the title, the data and the settings.
    L = ["FILTER TEST", "=" * 11, "", f"Data: {S['data'] or str(S['pictures']) + ' pictures'}" + ("" if S["graded_pictures"] == S["pictures"] else f"; {S['graded_pictures']:,} can be graded") + ".",
         f"Maximum error for a picture to count as good: {s['max_error']:g} %.  Network: Speck, {s['epochs']} epochs, picture {s['imgsz']} px wide, answers up to {S['range_m']:g} m.",
         "", "THE GROUPS", f"  Test group (never trained on, never filtered with): {len(S['test']['recordings'])} recordings, {S['test']['pictures']:,} pictures."]
    # A line for each fold.
    for i, f in enumerate(S["folds"]):
        # (its recordings and pictures)
        L.append(f"  Fold {i + 1}: {len(f['recordings'])} recordings, {f['pictures']:,} pictures.")
    # The good set growing...
    L += ["", "THE GOOD SET GROWING", "  Each picture is graded by a new network that never saw its recording."]
    # ...a line for each round.
    for r in S["rounds"]:
        # (how many are good and how much changed)
        L.append(f"  Round {r['round']}: {r['good']:,} of {r['graded']:,} pictures are good ({_pct(r['good'] / max(1, r['graded']))}); the median error of all graded pictures was {_pct(r['median_error'])}"
                 + ("" if r["change"] is None else f"; {_pct(r['change'])} of the good set changed") + ".")
    # The good set and how it was split.
    L += [f"  The good set: {g['pictures']:,} pictures in {g['recordings']} recordings ({_pct(g['share_of_graded'])} of the graded pictures).",
          f"  Good training: {g['train_pictures']:,} pictures in {g['train_recordings']} recordings.  Good validation: {g['val_pictures']:,} pictures in {g['val_recordings']} recordings.",
          "", "DOES FILTERING HELP?  (scored on the test group, which neither model saw)",
          f"  A = networks trained on random pictures; B = networks trained on the good pictures; {c['pairs']} of each, the same number of pictures, from the same recordings."]
    # A line for each kind of model.
    for name, what in (("A", "random pictures"), ("B", "good pictures")):
        # Its numbers.
        v = c[name]
        # Its average median error, share within 20 percent, share of pictures at or under the maximum, and each model's own error.
        L.append(f"  {name} ({what}):  median error at the dots {_pct(v['mean_median_rel'])}   within 20 %: {_pct(v['mean_within_20'], 0)}   "
                 f"pictures at or under {s['max_error']:g} %: {_pct(float(np.mean(v['share_ok'])), 0)}   (each model: " + ", ".join(_pct(x) for x in v["median_rel"]) + ")")
    # How much B improved on A.
    d = c["improvement"]
    # The sentence saying whether B beat A, and by how much.
    verdict = (f"B was better than A in {c['pairs_b_better']} of {c['pairs']} pairs, by {100 * d:.1f} points of median error on average" if d > 0 else
               f"B was better than A in {c['pairs_b_better']} of {c['pairs']} pairs; on average it was {100 * -d:.1f} points WORSE")
    # The largest spread between models of one kind.
    spread = max(x for x in (c["spread_a"], c["spread_b"], 0.0) if x is not None)
    # Add the verdict (and the spread when there is more than one pair).
    L.append("  " + verdict + (f"; the models of one kind differ by up to {100 * spread:.1f} points among themselves" if c["pairs"] > 1 else "") + ".")
    # The difference is no bigger than the models' own spread...
    if c["pairs"] > 1 and abs(d) <= spread:
        # ...so say the run does not show that filtering helps.
        L.append("  That difference is no bigger than the difference between models of the same kind, so this run does not show that filtering helps (more repeats would tell).")
    # The table of median error by distance band.
    L.append("  By distance (median error, A against B):")
    # Each band.
    for bi, (lo, hi) in enumerate(fc.BANDS):
        # A's and B's error in this band.
        a, b = c["A"]["bands"][bi], c["B"]["bands"][bi]
        # A line for the band.
        L.append(f"    {fc.band_name(lo, hi if hi < 1e8 else None):<14} {_pct(a):>8}  {_pct(b):>8}")
    # Are the good pictures just the easy ones?
    L += ["", "IS THE GOOD SET JUST THE EASY PICTURES?  (graded pictures: good against not good)"]
    # A line each for distance, dot count and sharpness.
    for r in e["rows"]:
        # (good, not good and all)
        L.append("  " + r["what"].ljust(34) + " good " + _num(r["good"]).rjust(8) + "   not good " + _num(r["not_good"]).rjust(8) + "   all " + _num(r["all"]).rjust(8))
    # The share of pictures in each distance band.
    L.append("  Share of the pictures by distance (all graded / good):")
    # Each band.
    for bi, (lo, hi) in enumerate(fc.BANDS):
        # A line for the band.
        L.append(f"    {fc.band_name(lo, hi if hi < 1e8 else None):<14} {_pct(e['band_shares']['all'][bi], 0):>6}  {_pct(e['band_shares']['good'][bi], 0):>6}")
    # How strongly the error goes with sharpness, dot count and distance.
    for k, what in (("corr_sharpness", "sharpness"), ("corr_dots", "number of dots"), ("corr_distance", "distance")):
        # The correlation.
        v = e[k]
        # A line for it (a dash when it cannot be told).
        L.append(f"  Rank correlation of a picture's error with its {what}: " + ("-" if v is None else f"{v:+.2f}") + "  (0 = unrelated)")
    # A line for each recording.
    L += ["", "RECORDINGS  (good share of the graded pictures)"]
    # Each recording.
    for r in e["recordings"]:
        # Its picture count and good share.
        L.append(f"  {r['recording']:<20} {r['pictures']:>6,} pictures   {_pct(r['good_share'], 0):>6} good")
    # Notes on how to read the results, and the total time.
    L += ["", "NOTES",
          "  - Round 1 is clean: every picture is graded by a network that never saw its recording.  In round 2 and later the networks train on pictures chosen by round 1's networks, some of which had",
          "    seen the recording being graded, so those grades can be a little too kind.  The check above does not depend on this: the test group was never part of any of it.",
          "  - The depth images are used as they are in the dataset (the Trainer's calibration step is not applied).",
          f"  - Took {fc.hms(S['seconds'])}."]
    # All the lines as one text.
    return "\n".join(L) + "\n"
