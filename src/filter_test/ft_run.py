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
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

import ft_core as fc
import ft_setup

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "ft_worker.py")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class Stopped(Exception):
    """The person pressed Stop."""


# ---------------------------------------------------------------- the Python with PyTorch
_PROBE = (ft_setup.SITE_HOOK + "import json\ntry:\n    import numpy, PIL, torch\n    c = torch.cuda.is_available()\n"
          "    print(json.dumps({'ok': True, 'torch': torch.__version__, 'cuda': bool(c), 'gpu': torch.cuda.get_device_name(0) if c else ''}))\n"
          "except Exception as e:\n    print(json.dumps({'ok': False, 'error': type(e).__name__ + ': ' + str(e)}))\n")


def probe_python(exe, timeout=300, sites=None, who="", cancel=None):
    """What a Python can do for the network: {"python", "ok", "torch", "cuda", "gpu", "error", "sites", "who"}.
    sites: PyTorch folders of OpenPara's to read from (ft_setup.openpara_sites); who says whose they are.  cancel() -> True ends the check at once."""
    out = {"python": exe, "ok": False, "torch": "", "cuda": False, "gpu": "", "error": "", "sites": list(sites or []), "who": who}
    try:
        proc = subprocess.Popen([exe, "-c", _PROBE], stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                creationflags=NO_WINDOW, env=ft_setup.child_env(exe, sites=sites))
        t0 = time.time()
        while True:
            try:
                stdout, stderr = proc.communicate(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                if cancel and cancel():
                    proc.kill()
                    proc.communicate()
                    out["error"] = "stopped"
                    return out
                if time.time() - t0 > timeout:
                    proc.kill()
                    proc.communicate()
                    out["error"] = f"it did not answer in {int(timeout)} seconds"
                    return out
        line = [x for x in stdout.splitlines() if x.startswith("{")]
        if line:
            out.update(json.loads(line[-1]))
        else:
            out["error"] = (stderr or stdout or "no answer").strip().splitlines()[-1][:200]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def candidate_pythons(chosen=""):
    """Pythons that might have PyTorch, best guesses first (the ones the Trainer looks at too)."""
    found = []

    def add(p):
        if p and os.path.isfile(p) and os.path.normcase(os.path.abspath(p)) not in [os.path.normcase(x) for x in found]:
            found.append(os.path.abspath(p))
    add(chosen)
    for v in ("FILTERTEST_PYTHON", "OPARA_TRAIN_PYTHON", "GIMBLE_TRAIN_PYTHON"):
        add(os.environ.get(v))
    add(sys.executable)
    import shutil
    for n in ("python", "python3"):
        add(shutil.which(n))
    home = os.path.expanduser("~")
    exe, sub = ("python.exe", "Scripts") if os.name == "nt" else ("bin/python", "bin")
    import glob
    for n in ("miniconda3", "anaconda3", "Miniconda3", "Anaconda3", ".conda", "venv", ".venv", "yolo_venv", "TrashDetection/venv", "TrashDetection/.venv", "TrashDetection_training/venv",
              "TrashDetection_training/.venv", "Gimble/venv", "Gimble/.venv", "yolo_runs/venv"):
        base = os.path.join(home, *n.split("/"))
        add(os.path.join(base, exe))
        add(os.path.join(base, sub, "python.exe" if os.name == "nt" else "python"))
        for envdir in glob.glob(os.path.join(base, "envs", "*")):
            add(os.path.join(envdir, exe))
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        add(os.path.join(local, "Programs", "OpenPara Playground", "python", "python.exe"))
        add(os.path.join(local, "OpenPara Playground", "python", "python.exe"))
    return found


def candidates(chosen=""):
    """[(python.exe, sites, who)] in the order they are tried: the one the person chose, the ones named in the environment, OpenPara's own PyTorch (read where it is, the Trainer's first),
    then the Pythons that candidate_pythons lists (the window's own, with the packages this program downloaded, comes first among those)."""
    out, seen = [], set()

    def add(exe, sites=None, who=""):
        k = (os.path.normcase(os.path.abspath(exe)), tuple(sites or ()))
        if exe and k not in seen:
            seen.add(k)
            out.append((exe, list(sites or []), who))
    first = candidate_pythons(chosen)
    named = []
    if chosen:
        named.append(os.path.abspath(chosen))
    for v in ("FILTERTEST_PYTHON", "OPARA_TRAIN_PYTHON", "GIMBLE_TRAIN_PYTHON"):
        if os.environ.get(v) and os.path.isfile(os.environ[v]):
            named.append(os.path.abspath(os.environ[v]))
    for exe in first:
        if any(os.path.normcase(exe) == os.path.normcase(n) for n in named):
            add(exe)
    own = ft_setup.own_python()
    for site, who in ft_setup.openpara_sites():
        add(own, [site], who)
    for exe in first:
        add(exe)
    return out


def find_training_python(chosen="", say=None, first=None, cancel=None):
    """The first Python that has PyTorch (one with a GPU is preferred).  -> its probe dict, or the last one tried with "ok" False.
    first(info) is called as soon as a Python that works is found when the search goes on looking for one with a GPU, so that the window need not wait for the rest.
    The probe dict of the Python that is returned has "notes": what was wrong with the PyTorch that this program downloaded or that OpenPara has, when it was tried and did not start."""
    best, last, told, notes = None, None, False, []
    for n, (exe, sites, who) in enumerate(candidates(chosen)):
        if cancel and cancel():
            break
        info = probe_python(exe, sites=sites, who=who, cancel=cancel)
        last = info
        if say:
            say(f"  {exe}" + (f" with {who}'s PyTorch" if who else "") + ": " + (f"PyTorch {info['torch']}, " + (f"GPU {info['gpu']}" if info["cuda"] else "no GPU") if info["ok"] else "no PyTorch (" + info["error"][:80] + ")"))
        if not info["ok"] and info["error"] != "stopped" and (sites or (ft_setup.is_own_python(exe) and ft_setup.has_packages())):
            notes.append(("the PyTorch of " + who if who else "the PyTorch in this program's packages folder") + " could not be started (" + info["error"][:120] + ")")
        if info["ok"]:
            if info["cuda"] or (chosen and n == 0 and os.path.normcase(os.path.abspath(exe)) == os.path.normcase(os.path.abspath(chosen))):
                info["notes"] = notes
                return info                                      # (a Python the person chose is used as it is, with or without a GPU)
            if best is None:
                best = info
                if first and not told:
                    told = True
                    first(dict(info))
    res = best or last or {"python": "", "ok": False, "torch": "", "cuda": False, "gpu": "", "error": "no Python was found", "sites": [], "who": ""}
    res["notes"] = notes
    return _with_gpu_note(res)


def _with_gpu_note(info):
    """A PyTorch without a GPU in a computer that has an NVIDIA one: the window offers the download of the GPU build."""
    if info.get("ok") and not info.get("cuda"):
        try:
            info["nvidia"] = ft_setup.nvidia_gpu() or ""
        except Exception:                                                    # noqa: BLE001
            info["nvidia"] = ""
    return info


class Launcher:
    """run(spec) -> the result of one job.  Results are kept in <work_dir>/tasks/<key>/result.json: a job that was done is not done again."""

    def __init__(self, work_dir, python, on_event=None, stop=None, sites=None):
        self.work_dir, self.python, self.on_event, self.stop = os.path.abspath(work_dir), python, on_event, stop or (lambda: False)
        self.sites = list(sites or [])                       # OpenPara's PyTorch folders when that is the PyTorch in use (read, never written)

    def run(self, spec):
        key = fc.task_key(spec)
        tdir = os.path.join(self.work_dir, "tasks", key)
        done = fc.read_json(os.path.join(tdir, "result.json"))
        if done and done.get("ok"):
            done["cached"] = True
            return done
        os.makedirs(tdir, exist_ok=True)
        stop_file = os.path.join(tdir, "STOP")
        if os.path.exists(stop_file):
            os.remove(stop_file)
        job = dict(spec, out=tdir)
        fc.write_json(os.path.join(tdir, "job.json"), job)
        cmd = [self.python, "-u", WORKER, os.path.join(tdir, "job.json")]
        env = ft_setup.child_env(self.python, {"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}, sites=self.sites)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", cwd=HERE, env=env,
                                creationflags=NO_WINDOW)
        finished = threading.Event()

        def watch():
            while not finished.wait(0.5):
                if self.stop():
                    try:
                        open(stop_file, "w").close()
                    except OSError:
                        pass
                    if not finished.wait(30):
                        proc.kill()
                    return
        threading.Thread(target=watch, daemon=True).start()
        tail = []
        try:
            with open(os.path.join(tdir, "log.txt"), "w", encoding="utf-8") as lg:
                for line in proc.stdout:
                    lg.write(line)
                    if line.startswith("FT "):
                        try:
                            ev = json.loads(line[3:])
                        except ValueError:
                            continue
                        if self.on_event:
                            self.on_event(spec.get("label", ""), ev)
                    else:
                        tail.append(line.rstrip())
                        del tail[:-25]
            code = proc.wait()
        finally:
            finished.set()
            if proc.poll() is None:
                proc.kill()
        if self.stop():
            raise Stopped()
        res = fc.read_json(os.path.join(tdir, "result.json"))
        if code != 0 or not res or not res.get("ok"):
            why = (res or {}).get("error") or ("; ".join(tail[-4:]) if tail else f"the worker ended with code {code}")
            raise RuntimeError(f"{spec.get('label', 'a job')} failed: {why}")
        return res


# ---------------------------------------------------------------- the filter test
class Runner:
    def __init__(self, rows, settings, results_dir, run_task, log=print, progress=None, stop=None, dataset_text=""):
        self.rows = rows
        self.s = fc.clean_settings(settings)
        self.out = os.path.abspath(results_dir)
        self.run_task = run_task
        self.log = log
        self.progress = progress or (lambda text, done, total: None)
        self.stop = stop or (lambda: False)
        self.dataset_text = dataset_text
        self.done, self.total = 0, 0
        self.task_seconds = []
        self.t_start = time.time()

    # ---- bookkeeping
    def _check(self):
        if self.stop():
            raise Stopped()

    def _eta(self):
        left = max(0, self.total - self.done)
        if not self.task_seconds or not left:
            return ""
        return f", about {fc.hms(left * float(np.mean(self.task_seconds)))} to go"

    def _do(self, spec):
        """One job, with the log and progress lines around it."""
        self._check()
        label = spec["label"]
        self.progress(f"{label}: working ...", self.done, self.total)
        self.log(f"[{self.done + 1}/{self.total}] {label}: {len(spec.get('train', []))} pictures to train on, {len(spec.get('val', []))} to pick the best epoch on, {len(spec.get('score', []))} to grade")
        t0 = time.time()
        res = self.run_task(spec)
        dt = time.time() - t0
        self.done += 1
        if not res.get("cached"):
            self.task_seconds.append(dt)
        if spec["kind"] == "train_score":
            pooled = res.get("pooled") or {}
            mr = pooled.get("median_rel")
            self.log(f"    done in {fc.hms(dt)}{' (kept from an earlier run)' if res.get('cached') else ''}: best epoch {res.get('best_epoch')}/{res.get('epochs')}, "
                     f"graded {res.get('graded', 0):,} of {res.get('scored', 0):,} pictures" + (f", median error at the dots {100 * mr:.1f} %" if mr is not None else ""))
        self.progress(f"{label}: done{self._eta()}", self.done, self.total)
        return res

    # ---- the plan
    def _setup(self):
        s = self.s
        self.ok_rows = [r for r in self.rows if r["ok"]]
        self.groups = fc.make_groups(self.rows, s)
        self.by_sess = fc.sessions_of(self.ok_rows)
        self.test_rows = [r for n in self.groups["test"] for r in self.by_sess[n]]
        self.fold_rows = [[r for n in f for r in self.by_sess[n]] for f in self.groups["folds"]]
        self.nontest_rows = [r for f in self.fold_rows for r in f]
        self.K = len(self.groups["folds"])
        self.cfg = fc.cfg_for_worker(s)
        self.total = 1 + s["rounds"] * self.K + 2 * s["repeats"]

    def _spec(self, label, kind, train, val, score, seed):
        return {"kind": kind, "label": label, "cfg": self.cfg, "range_m": self.range_m, "seed": int(seed), "train": [fc.row_for_worker(r) for r in train],
                "val": [fc.row_for_worker(r) for r in val], "score": [fc.row_for_worker(r) for r in score]}

    def _grade_task(self, rnd, k, good_prev):
        s = self.s
        pool_sess = [n for j, f in enumerate(self.groups["folds"]) if j != k for n in f]
        pool_all = [r for n in pool_sess for r in self.by_sess[n]]
        val_sess = set(fc.pick_sessions({n: len(self.by_sess[n]) for n in pool_sess}, s["val_share"], fc.rng_for(s["seed"], "val", k)))
        use = pool_all if good_prev is None else [r for r in pool_all if r["id"] in good_prev]
        train_pool = [r for r in use if r["session"] not in val_sess]
        val_pool = [r for r in use if r["session"] in val_sess]
        if len(val_pool) < 20:
            val_pool = [r for r in pool_all if r["session"] in val_sess]
        if len(train_pool) < 20:
            raise ValueError(f"Round {rnd}: only {len(train_pool)} good pictures are left to train fold {k + 1}'s model on: the maximum error ({s['max_error']:g} %) is too strict for this data, "
                             "or the first round's models were poor. Raise the maximum error and run again.")
        spec = self._spec(f"round {rnd}, fold {k + 1} of {self.K}", "train_score", fc.even_pick(train_pool, s["train_pictures"]), fc.even_pick(val_pool, s["val_pictures"]), self.fold_rows[k],
                          s["seed"] * 1000 + rnd * 20 + k)
        return spec

    # ---- the whole test
    def run(self):
        s = self.s
        os.makedirs(self.out, exist_ok=True)
        self._setup()
        n_ok, n_all = len(self.ok_rows), len(self.rows)
        self.log(f"{self.dataset_text or f'{n_all:,} pictures'}; {n_ok:,} can be graded.")
        self.log(f"Test group (never used for training or filtering): {len(self.groups['test'])} recordings, {len(self.test_rows):,} pictures.")
        for k, f in enumerate(self.groups["folds"]):
            self.log(f"Fold {k + 1}: {len(f)} recordings, {len(self.fold_rows[k]):,} pictures")
        self.log(f"Settings: good = at most {s['max_error']:g} % off, {s['rounds']} rounds at most, {s['repeats']} models of each kind in the final check, seed {s['seed']}.")
        self.progress("Looking at the dots ...", 0, self.total)
        res = self._do({"kind": "range", "label": "the distance range", "cfg": {"cores": s["cores"]}, "seed": s["seed"],
                        "sample": [fc.row_for_worker(r) for r in fc.even_pick(self.nontest_rows, 300)]})
        self.range_m = float(res["range_m"])
        self.log(f"    the networks answer up to {self.range_m:g} m")

        # ---- the rounds
        self.rounds, good_prev = [], None
        for rnd in range(1, s["rounds"] + 1):
            results = {}
            for k in range(self.K):
                out = self._do(self._grade_task(rnd, k, good_prev))
                for p in out["pictures"]:
                    p["fold"] = k
                    results[p["id"]] = p
            good = {i for i, p in results.items() if p["err"] <= s["max_error"] / 100.0}
            st = fc.picture_scores([p["err"] for p in results.values()], s["max_error"])
            change = None if good_prev is None else len(good ^ good_prev) / max(1, len(good_prev))
            self.rounds.append({"round": rnd, "results": results, "good": good, "scores": st, "change": change, "graded_of": len(self.nontest_rows)})
            self.log(f"Round {rnd}: {len(good):,} of {len(results):,} graded pictures are good ({100 * len(good) / max(1, len(results)):.1f} %); median error of all graded {100 * (st['median'] or 0):.1f} %"
                     + ("" if change is None else f"; {100 * change:.1f} % of the good set changed since round {rnd - 1}"))
            if not good:
                raise ValueError(f"Round {rnd}: no picture is at or under {s['max_error']:g} % off. Raise the maximum error and run again.")
            good_prev = good
            if change is not None and 100 * change < s["stop_growth"]:
                self.log("The good set has stopped changing: no more rounds are needed.")
                break
        self.total = self.done + 2 * s["repeats"]
        self.good = good_prev
        self.final = self.rounds[-1]

        # ---- the good set, split by recording
        good_rows = [r for r in self.nontest_rows if r["id"] in self.good]
        gsizes = {}
        for r in good_rows:
            gsizes[r["session"]] = gsizes.get(r["session"], 0) + 1
        if len(gsizes) < 2:
            raise ValueError(f"The good set holds pictures from only {len(gsizes)} recording(s), so it cannot be split into training and validation by recording. Raise the maximum error and run again.")
        self.good_val_sess = set(fc.pick_sessions(gsizes, s["val_share"], fc.rng_for(s["seed"], "good-val")))
        self.good_train = [r for r in good_rows if r["session"] not in self.good_val_sess]
        self.good_val = [r for r in good_rows if r["session"] in self.good_val_sess]
        self.log(f"The good set: {len(good_rows):,} pictures in {len(gsizes)} recordings; good training {len(self.good_train):,} pictures ({len(gsizes) - len(self.good_val_sess)} recordings), good validation "
                 f"{len(self.good_val):,} pictures ({len(self.good_val_sess)} recordings).")

        # ---- the check
        self.control = {"A": [], "B": []}
        train_sess = {r["session"] for r in self.good_train}
        a_pool = [r for r in self.nontest_rows if r["session"] in train_sess]
        a_val_pool = [r for r in self.nontest_rows if r["session"] in self.good_val_sess]
        for rep in range(s["repeats"]):
            off = rep / max(1, s["repeats"])
            b_train = fc.even_pick(self.good_train, s["train_pictures"], off)
            b_val = fc.even_pick(self.good_val, s["val_pictures"], off)
            a_train = fc.even_pick(a_pool, len(b_train), off)
            a_val = fc.even_pick(a_val_pool, len(b_val), off)
            seed = s["seed"] * 1000 + 900 + rep
            for name, tr, va, what in (("A", a_train, a_val, "random pictures"), ("B", b_train, b_val, "good pictures")):
                out = self._do(self._spec(f"check {rep + 1} of {s['repeats']}: model {name} ({what})", "train_score", tr, va, self.test_rows, seed))
                self.control[name].append(out)
        self.summary = self._summary()
        self._write_files()
        if s["export"]:
            self.progress("Writing the good set as a dataset ...", self.done, self.total)
            self.summary["good_dataset"] = self._export_dataset()
            fc.write_json(os.path.join(self.out, "summary.json"), self._json_safe(self.summary))
        self.log("Done in " + fc.hms(time.time() - self.t_start) + f". The results are in {self.out}")
        self.progress("Done", self.total, self.total)
        return self.summary

    # ---- numbers
    def _check_numbers(self):
        """The final check: for A and B the scores on the test group, their mean over the repeats, and who won each pair."""
        s = self.s
        out = {}
        for name in ("A", "B"):
            runs = self.control[name]
            med = [r["pooled"]["median_rel"] if r["pooled"].get("median_rel") is not None else float("nan") for r in runs]
            w20 = [r["pooled"]["within_20"] if r["pooled"].get("within_20") is not None else float("nan") for r in runs]
            pic = [fc.picture_scores([p["err"] for p in r["pictures"]], s["max_error"]) for r in runs]
            bands = []
            for bi in range(len(fc.BANDS)):
                v = [r["pooled"]["bands"][bi]["median_rel"] for r in runs if len(r["pooled"].get("bands", [])) > bi and r["pooled"]["bands"][bi]["median_rel"] is not None]
                bands.append(float(np.mean(v)) if v else None)
            out[name] = {"median_rel": med, "within_20": w20, "picture_median": [x["median"] for x in pic], "picture_mean": [x["mean"] for x in pic], "share_ok": [x["share_ok"] for x in pic],
                         "mean_median_rel": float(np.nanmean(med)), "mean_within_20": float(np.nanmean(w20)), "bands": bands, "train_pictures": [r.get("train_pictures") for r in runs],
                         "best_epoch": [r.get("best_epoch") for r in runs], "graded": [r.get("graded") for r in runs]}
        a, b = out["A"]["median_rel"], out["B"]["median_rel"]
        out["pairs_b_better"] = int(sum(1 for x, y in zip(a, b) if y < x))
        out["pairs"] = len(a)
        out["improvement"] = float(np.nanmean(a) - np.nanmean(b))
        out["spread_a"] = float(max(a) - min(a)) if len(a) > 1 else None
        out["spread_b"] = float(max(b) - min(b)) if len(b) > 1 else None
        return out

    def _easier_numbers(self):
        """Is the good set just the easy pictures?  The graded pictures of the last round, good against the rest: how far, how sharp, how many dots, and which recordings."""
        res = self.final["results"]
        by_id = {r["id"]: r for r in self.nontest_rows}
        ids = list(res)
        err = [res[i]["err"] for i in ids]
        dist = [res[i]["dist"] for i in ids]
        dots = [by_id[i]["dots"] for i in ids]
        sharp = [by_id[i]["sharpness"] if by_id[i]["sharpness"] is not None else np.nan for i in ids]
        isgood = np.array([i in self.good for i in ids])

        def med(v, m):
            v = np.asarray(v, np.float64)[m]
            v = v[np.isfinite(v)]
            return float(np.median(v)) if len(v) else None
        rows = []
        for name, v in (("distance of the dots (m, median)", dist), ("dots in the picture (median)", dots), ("sharpness of the picture (median)", sharp)):
            rows.append({"what": name, "good": med(v, isgood), "not_good": med(v, ~isgood), "all": med(v, np.ones(len(ids), bool))})
        shares = {"all": fc.band_shares(dist), "good": fc.band_shares(np.asarray(dist)[isgood])}
        rec = []
        for n in sorted(self.by_sess):
            if n in self.groups["test"]:
                continue
            mine = [i for i in ids if by_id[i]["session"] == n]
            rec.append({"recording": n, "pictures": len(self.by_sess[n]), "graded": len(mine), "good": sum(1 for i in mine if i in self.good),
                        "good_share": (sum(1 for i in mine if i in self.good) / len(mine)) if mine else None})
        return {"rows": rows, "band_shares": shares, "recordings": rec,
                "corr_sharpness": fc.rank_correlation(err, sharp), "corr_dots": fc.rank_correlation(err, dots), "corr_distance": fc.rank_correlation(err, dist)}

    def _summary(self):
        s = self.s
        return {"settings": s, "data": self.dataset_text, "range_m": self.range_m, "graded_pictures": len(self.ok_rows), "pictures": len(self.rows),
                "test": {"recordings": self.groups["test"], "pictures": len(self.test_rows)}, "folds": [{"recordings": f, "pictures": len(self.fold_rows[i])} for i, f in enumerate(self.groups["folds"])],
                "rounds": [{"round": r["round"], "graded": len(r["results"]), "good": len(r["good"]), "median_error": r["scores"]["median"], "change": r["change"]} for r in self.rounds],
                "good": {"pictures": len(self.good), "recordings": len({r["session"] for r in self.good_train + self.good_val}), "train_pictures": len(self.good_train),
                         "train_recordings": len({r["session"] for r in self.good_train}), "val_pictures": len(self.good_val), "val_recordings": len(self.good_val_sess),
                         "share_of_graded": len(self.good) / max(1, len(self.final["results"]))},
                "check": self._check_numbers(), "easier": self._easier_numbers(), "seconds": time.time() - self.t_start}

    @staticmethod
    def _json_safe(o):
        return json.loads(json.dumps(o, default=lambda x: sorted(x) if isinstance(x, set) else (float(x) if isinstance(x, (np.floating,)) else (int(x) if isinstance(x, np.integer) else str(x)))))

    # ---- files
    def _write_files(self):
        fc.write_json(os.path.join(self.out, "summary.json"), self._json_safe(self.summary))
        with open(os.path.join(self.out, "summary.txt"), "w", encoding="utf-8") as f:
            f.write(summary_text(self.summary))
        fold_of = {r["id"]: k for k, fr in enumerate(self.fold_rows) for r in fr}
        side = {r["id"]: "train" for r in self.good_train}
        side.update({r["id"]: "val" for r in self.good_val})
        head = ["id", "recording", "index", "role", "fold"] + [f"error_round{r['round']}_percent" for r in self.rounds] + ["distance_m", "dots", "sharpness", "good", "good_side"]
        rows = []
        for r in self.ok_rows:
            i = r["id"]
            role = "test" if r["session"] in self.groups["test"] else "graded"
            errs = [("" if i not in rd["results"] else round(100 * rd["results"][i]["err"], 2)) for rd in self.rounds]
            last = self.final["results"].get(i)
            rows.append([i, r["session"], r["index"], role, fold_of.get(i, "") if role == "graded" else "", *errs, "" if not last else round(last["dist"], 2), r["dots"],
                         "" if r["sharpness"] is None else r["sharpness"], 1 if i in self.good else 0, side.get(i, "")])
        fc.write_csv(os.path.join(self.out, "pictures.csv"), head, rows)
        fc.write_csv(os.path.join(self.out, "good_pictures.csv"), ["id", "recording", "index", "side", "error_percent"],
                     [[r["id"], r["session"], r["index"], side[r["id"]], round(100 * self.final["results"][r["id"]]["err"], 2)] for r in self.good_train + self.good_val])
        fc.write_csv(os.path.join(self.out, "rounds.csv"), ["round", "graded", "good", "good_share_percent", "median_error_percent", "changed_percent"],
                     [[r["round"], len(r["results"]), len(r["good"]), round(100 * len(r["good"]) / max(1, len(r["results"])), 2), round(100 * (r["scores"]["median"] or 0), 2),
                       "" if r["change"] is None else round(100 * r["change"], 2)] for r in self.rounds])

    def _export_dataset(self):
        """The good set as a dataset the Trainer's Import corrected data... takes: one folder for each recording (index.csv, images/, depth/, meta.json), wholly good training or wholly good
        validation, and dataset.json."""
        import csv
        import lidar_fix as lf
        dest = os.path.join(self.out, "good_dataset")
        if os.path.isdir(dest):
            import shutil
            shutil.rmtree(dest)
        os.makedirs(dest)
        sides = {}
        for r in self.good_train:
            sides.setdefault(r["session"], set()).add("train")
        for r in self.good_val:
            sides.setdefault(r["session"], set()).add("val")
        names = lf.dataset_names(sides, 1)
        summary = {"format": lf.DATASET_FORMAT, "name": "filter test good set", "version": 1, "made": time.strftime("%Y-%m-%d %H:%M"), "recordings": []}
        import zipsrc
        for (sess, side), name in sorted(names.items(), key=lambda kv: kv[1]):
            frames = sorted((r for r in (self.good_train if side == "train" else self.good_val) if r["session"] == sess), key=lambda r: r["index"])
            folder = os.path.join(dest, name)
            os.makedirs(os.path.join(folder, "images"))
            os.makedirs(os.path.join(folder, "depth"))
            rows = []
            for r in frames:
                stem = f"{int(r['index']):06d}"
                for src, rel in ((r["image"], f"images/{stem}.jpg"), (r["depth"], f"depth/{stem}.png")):
                    target = os.path.join(folder, *rel.split("/"))
                    if zipsrc.is_zip_path(src):
                        with open(target, "wb") as fh:
                            fh.write(zipsrc.read_bytes(src))
                    else:
                        try:
                            os.link(src, target)
                        except OSError:
                            import shutil
                            shutil.copyfile(src, target)
                rows.append({"idx": int(r["index"]), "image": f"images/{stem}.jpg", "depth": f"depth/{stem}.png", "lidar": "", "time_unix": "" if r.get("time_unix") is None else r["time_unix"],
                             "depth_pixels": r["dots"], "sharpness": "" if r["sharpness"] is None else r["sharpness"]})
            with open(os.path.join(folder, "index.csv"), "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["idx", "image", "depth", "lidar", "time_unix", "depth_pixels", "sharpness"])
                w.writeheader()
                w.writerows(rows)
            fc.write_json(os.path.join(folder, "meta.json"), lf.meta_for_export({}, side, 1, "filter test", []))
            summary["recordings"].append({"name": name, "side": side, "pictures": len(rows), "edited": 0, "dots": int(sum(r["dots"] for r in frames))})
        fc.write_json(os.path.join(dest, "dataset.json"), summary)
        self.log(f"The good set is written as a dataset: {dest}")
        return dest


# ---------------------------------------------------------------- the summary, in words
def _pct(x, digits=1):
    return "-" if x is None else f"{100 * x:.{digits}f} %"


def _num(x):
    return "-" if x is None else f"{x:.1f}"


def summary_text(S):
    """The results in plain words (what summary.txt and the window show)."""
    s, c, g, e = S["settings"], S["check"], S["good"], S["easier"]
    L = ["FILTER TEST", "=" * 11, "", f"Data: {S['data'] or str(S['pictures']) + ' pictures'}" + ("" if S["graded_pictures"] == S["pictures"] else f"; {S['graded_pictures']:,} can be graded") + ".",
         f"Maximum error for a picture to count as good: {s['max_error']:g} %.  Network: Speck, {s['epochs']} epochs, picture {s['imgsz']} px wide, answers up to {S['range_m']:g} m.",
         "", "THE GROUPS", f"  Test group (never trained on, never filtered with): {len(S['test']['recordings'])} recordings, {S['test']['pictures']:,} pictures."]
    for i, f in enumerate(S["folds"]):
        L.append(f"  Fold {i + 1}: {len(f['recordings'])} recordings, {f['pictures']:,} pictures.")
    L += ["", "THE GOOD SET GROWING", "  Each picture is graded by a new network that never saw its recording."]
    for r in S["rounds"]:
        L.append(f"  Round {r['round']}: {r['good']:,} of {r['graded']:,} pictures are good ({_pct(r['good'] / max(1, r['graded']))}); the median error of all graded pictures was {_pct(r['median_error'])}"
                 + ("" if r["change"] is None else f"; {_pct(r['change'])} of the good set changed") + ".")
    L += [f"  The good set: {g['pictures']:,} pictures in {g['recordings']} recordings ({_pct(g['share_of_graded'])} of the graded pictures).",
          f"  Good training: {g['train_pictures']:,} pictures in {g['train_recordings']} recordings.  Good validation: {g['val_pictures']:,} pictures in {g['val_recordings']} recordings.",
          "", "DOES FILTERING HELP?  (scored on the test group, which neither model saw)",
          f"  A = networks trained on random pictures; B = networks trained on the good pictures; {c['pairs']} of each, the same number of pictures, from the same recordings."]
    for name, what in (("A", "random pictures"), ("B", "good pictures")):
        v = c[name]
        L.append(f"  {name} ({what}):  median error at the dots {_pct(v['mean_median_rel'])}   within 20 %: {_pct(v['mean_within_20'], 0)}   "
                 f"pictures at or under {s['max_error']:g} %: {_pct(float(np.mean(v['share_ok'])), 0)}   (each model: " + ", ".join(_pct(x) for x in v["median_rel"]) + ")")
    d = c["improvement"]
    verdict = (f"B was better than A in {c['pairs_b_better']} of {c['pairs']} pairs, by {100 * d:.1f} points of median error on average" if d > 0 else
               f"B was better than A in {c['pairs_b_better']} of {c['pairs']} pairs; on average it was {100 * -d:.1f} points WORSE")
    spread = max(x for x in (c["spread_a"], c["spread_b"], 0.0) if x is not None)
    L.append("  " + verdict + (f"; the models of one kind differ by up to {100 * spread:.1f} points among themselves" if c["pairs"] > 1 else "") + ".")
    if c["pairs"] > 1 and abs(d) <= spread:
        L.append("  That difference is no bigger than the difference between models of the same kind, so this run does not show that filtering helps (more repeats would tell).")
    L.append("  By distance (median error, A against B):")
    for bi, (lo, hi) in enumerate(fc.BANDS):
        a, b = c["A"]["bands"][bi], c["B"]["bands"][bi]
        L.append(f"    {fc.band_name(lo, hi if hi < 1e8 else None):<14} {_pct(a):>8}  {_pct(b):>8}")
    L += ["", "IS THE GOOD SET JUST THE EASY PICTURES?  (graded pictures: good against not good)"]
    for r in e["rows"]:
        L.append("  " + r["what"].ljust(34) + " good " + _num(r["good"]).rjust(8) + "   not good " + _num(r["not_good"]).rjust(8) + "   all " + _num(r["all"]).rjust(8))
    L.append("  Share of the pictures by distance (all graded / good):")
    for bi, (lo, hi) in enumerate(fc.BANDS):
        L.append(f"    {fc.band_name(lo, hi if hi < 1e8 else None):<14} {_pct(e['band_shares']['all'][bi], 0):>6}  {_pct(e['band_shares']['good'][bi], 0):>6}")
    for k, what in (("corr_sharpness", "sharpness"), ("corr_dots", "number of dots"), ("corr_distance", "distance")):
        v = e[k]
        L.append(f"  Rank correlation of a picture's error with its {what}: " + ("-" if v is None else f"{v:+.2f}") + "  (0 = unrelated)")
    L += ["", "RECORDINGS  (good share of the graded pictures)"]
    for r in e["recordings"]:
        L.append(f"  {r['recording']:<20} {r['pictures']:>6,} pictures   {_pct(r['good_share'], 0):>6} good")
    L += ["", "NOTES",
          "  - Round 1 is clean: every picture is graded by a network that never saw its recording.  In round 2 and later the networks train on pictures chosen by round 1's networks, some of which had",
          "    seen the recording being graded, so those grades can be a little too kind.  The check above does not depend on this: the test group was never part of any of it.",
          "  - The depth images are used as they are in the dataset (the Trainer's calibration step is not applied).",
          f"  - Took {fc.hms(S['seconds'])}."]
    return "\n".join(L) + "\n"
