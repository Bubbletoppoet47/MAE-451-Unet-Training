"""ft_setup.py - gives the filter test its own PyTorch, in its own folder, so nothing has to be installed on the computer first.

The window runs on OpenPara's Python (PyQt6, numpy, Pillow, pip).  PyTorch is what that Python lacks.  The first time the program starts and finds no Python with PyTorch, the window calls
install_torch(), which downloads PyTorch (and what it needs) with pip and unpacks it into the "packages" folder next to this file; nothing outside the folder is touched.  After that the
networks are trained by OpenPara's Python with that folder on its path: OpenPara's Python ignores PYTHONPATH, so the folder is handed over in FILTERTEST_SITE (child_env) and put on the
path by ft_worker.py and by the probe (SITE_HOOK).  A Python the person chose for themselves keeps to its own packages: the folder is only given to the Python that runs the window.

Before it downloads anything it looks for the PyTorch OpenPara already has (openpara_sites): the one the Trainer downloaded (Trainer\\packages, the CUDA build when the computer has an NVIDIA GPU)
and the one the Annotator add-on carries.  They are READ where they are and put on the path of OpenPara's Python for the networks; nothing in OpenPara's folders is written (no .pyc files either).

It is the way the Trainer downloads torch for OpenPara (pip download, then unpack the wheels by hand, because pip's own --target loses the DLLs a wheel carries on Windows).  What is
different: the folder is this program's, and the CPU build is asked for by name (pytorch.org's "cpu" index): PyPI's Windows torch is now the big CUDA build.
"""
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SITE_VAR = "FILTERTEST_SITE"
PACKAGES_VAR = "FILTERTEST_PACKAGES"        # (for checks) a folder to use instead of "packages" next to this file
PIP_ARGS_VAR = "FILTERTEST_PIP_ARGS"        # more arguments for pip, e.g. a proxy or --find-links
INDEX_CPU = "https://download.pytorch.org/whl/cpu"
CUDA_TAGS = ("cu128", "cu126", "cu124")      # the CUDA builds to try, newest first: the first that exists for this Python is used
NEED_FREE_GB = {"cpu": 3.0, "cuda": 12.0}    # free disk space for the download and the unpacked files together
DOWNLOAD_TEXT = {"cpu": "about 0.3 GB to download, about 1 GB on disk", "cuda": "about 3 GB to download, about 6 GB on disk"}
PIP_COMMON = ["--only-binary=:all:", "--disable-pip-version-check", "--no-input", "--progress-bar", "off", "--no-cache-dir"]
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# what a program run with the training Python puts first, so that it finds the packages (the same few lines as the Trainer's):
SITE_HOOK = ("import os as _os, sys as _sys\n"
             "for _p in reversed([_x for _x in (_os.environ.get('" + SITE_VAR + "') or '').split(_os.pathsep) if _x]):\n"
             "    if _os.path.isdir(_p) and _p not in _sys.path:\n        _sys.path.insert(1, _p)\n")


class SetupError(Exception):
    """What went wrong while getting PyTorch, in words for the person."""


class Cancelled(Exception):
    pass


def packages_dir():
    return os.path.abspath(os.environ.get(PACKAGES_VAR) or os.path.join(HERE, "packages"))


def has_packages():
    d = packages_dir()
    try:
        return os.path.isdir(d) and bool(os.listdir(d))
    except OSError:
        return False


def _norm_path(p):
    return os.path.normcase(os.path.realpath(os.path.abspath(p)))


def own_python():
    """The console python.exe of the Python that runs the window (pythonw.exe has no pipes)."""
    exe = sys.executable or "python"
    d, n = os.path.split(exe)
    if n.lower() in ("pythonw.exe", "openpara.exe"):
        c = os.path.join(d, "python.exe")
        if os.path.exists(c):
            return c
    return exe


def is_own_python(python):
    if not python:
        return False
    try:
        return _norm_path(python) in {_norm_path(sys.executable), _norm_path(own_python())}
    except OSError:
        return False


def child_env(python, extra=None, sites=None):
    """The environment for a program run with `python`.
    sites: PyTorch folders to read from (OpenPara's, see openpara_sites): they are put on the path instead of the downloaded packages, and nothing is written into them (no .pyc files).
    Without sites, the downloaded packages are on the path when `python` is the Python that runs the window."""
    env = dict(os.environ)
    if extra:
        env.update(extra)
    if sites:
        env[SITE_VAR] = os.pathsep.join(sites)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    elif is_own_python(python) and has_packages():
        env[SITE_VAR] = packages_dir()
    else:
        env.pop(SITE_VAR, None)
    return env


def _openpara_user_dirs():
    """The folders OpenPara keeps its own files in (OPARA_USER_DIR, or %LOCALAPPDATA%\\OpenPara Playground)."""
    out = []
    d = os.environ.get("OPARA_USER_DIR")
    if d:
        out.append(d)
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    for n in ("OpenPara Playground", "OpenPara"):
        out.append(os.path.join(base, n))
    return [x for n, x in enumerate(out) if x not in out[:n]]


def has_torch(folder):
    """True when `folder` holds the torch package (what a site or packages folder has when PyTorch was put there)."""
    return os.path.isfile(os.path.join(folder, "torch", "__init__.py")) and os.path.isdir(os.path.join(folder, "torch", "lib"))


def openpara_sites():
    """[(folder, who)]: the folders where OpenPara already has PyTorch, the likeliest GPU build first: the Trainer's (OPARA_TRAIN_SITE, or Trainer\\packages in OpenPara's folder), then the add-ons' site folders.
    Only folders that hold torch are listed.  They are read, never written."""
    found = []

    def add(folder, who):
        if folder and os.path.isdir(folder) and has_torch(folder) and _norm_path(folder) not in [_norm_path(f) for f, _ in found]:
            found.append((os.path.abspath(folder), who))
    add(os.environ.get("OPARA_TRAIN_SITE"), "OpenPara's Trainer")
    for d in _openpara_user_dirs():
        add(os.path.join(d, "Trainer", "packages"), "OpenPara's Trainer")
    for d in _openpara_user_dirs():
        try:
            names = sorted(os.listdir(os.path.join(d, "addons")))
        except OSError:
            continue
        for n in names:
            add(os.path.join(d, "addons", n, "site"), "OpenPara's " + n.replace("_", " ") + " add-on")
    return found


def nvidia_gpu():
    """The name of an NVIDIA GPU in this computer (nvidia-smi), or None."""
    cands = [shutil.which("nvidia-smi")]
    if os.name == "nt":
        cands += [os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
                  os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")]
    for exe in cands:
        if exe and os.path.isfile(exe):
            try:
                r = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10, creationflags=NO_WINDOW)
            except (OSError, subprocess.SubprocessError):
                continue
            names = [x.strip() for x in r.stdout.splitlines() if x.strip()]
            if r.returncode == 0 and names:
                return names[0]
    return None


def _kill_tree(proc):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=20, creationflags=NO_WINDOW)
        else:
            proc.kill()
    except (OSError, subprocess.SubprocessError):
        proc.kill()


def _pip_hint(text):
    low = text.lower()
    if "certificate_verify_failed" in low or ("ssl" in low and "certificate" in low):
        return ("\n\nThe download server's certificate was not trusted: this computer or its network (antivirus that scans HTTPS, a firewall, a VPN) is in the way, or Windows is "
                "missing a root certificate.  Opening https://pypi.org in your browser once, Windows Update, or switching off HTTPS scanning for a moment can fix it.")
    if "no matching distribution" in low or "could not find a version" in low:
        return "\n\nNo download exists for this Python or this computer's kind of processor, or the download server does not have it."
    if any(w in low for w in ("connection", "timed out", "max retries", "name or service", "getaddrinfo", "proxy")):
        return "\n\nIs this computer online?  The download server could not be reached."
    if "no space left" in low or "errno 28" in low:
        return "\n\nThe disk is full."
    return ""


def _run_pip(args, say, stop, what):
    """Runs  python -m pip <args>  (the window's own Python), saying what it is doing and ending it when stop() says so.  Raises SetupError / Cancelled."""
    cmd = [own_python(), "-m", "pip"] + list(args) + PIP_COMMON + shlex.split(os.environ.get(PIP_ARGS_VAR, ""))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PIP_DISABLE_PIP_VERSION_CHECK="1")
    env.pop(SITE_VAR, None)
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", env=env,
                                creationflags=NO_WINDOW)
    except OSError as e:
        raise SetupError(f"pip could not be started ({e}).")
    tail = []

    def read():
        for raw in proc.stdout:
            line = raw.rstrip()
            if not line:
                continue
            tail.append(line)
            del tail[:-40]
            m = re.match(r"\s*Downloading (\S+) \(([^)]+)\)", line)
            if m:
                say(f"Downloading {m.group(1)} ({m.group(2)}) ...")
            elif line.lstrip().startswith("Collecting "):
                say("Looking up " + line.split()[1] + " ...")
    t = threading.Thread(target=read, daemon=True)
    t.start()
    say(what)
    while t.is_alive():
        if stop():
            _kill_tree(proc)
            t.join(5)
            raise Cancelled()
        t.join(0.25)
    code = proc.wait()
    if code != 0:
        text = "\n".join(tail)
        raise SetupError(f"The download did not work (pip ended with code {code}):\n" + "\n".join(tail[-12:]) + _pip_hint(text))


def unpack_wheel(wheel, site):
    """Unpacks a wheel into `site` the way an install would (as OpenPara's add-on manager does): purelib / platlib and data files go below `site`; scripts, headers and docs are left out.
    (pip's own --target loses a wheel's data and DLL files on Windows.)"""
    root = os.path.realpath(site)
    with zipfile.ZipFile(wheel) as z:
        for info in z.infolist():
            n = info.filename
            if n.endswith("/"):
                continue
            parts = n.split("/")
            if parts[0].endswith(".data"):
                if len(parts) < 3 or parts[1] not in ("purelib", "platlib", "data"):
                    continue
                if parts[1] == "data" and parts[2] in ("include", "share"):
                    continue
                parts = parts[2:]
            if n.endswith(".dll.lib"):
                continue
            dest = os.path.realpath(os.path.join(site, *parts))
            if not dest.startswith(root + os.sep):
                raise SetupError("A package file contains an unsafe path.")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with z.open(info) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)


def _put_in_place(staging, dest):
    """Replaces the packages folder by the staged one (a clean replacement: nothing of an older install is left)."""
    shutil.rmtree(dest, ignore_errors=True)
    if not os.path.exists(dest):
        os.replace(staging, dest)
        return
    os.makedirs(dest, exist_ok=True)                                  # something in the old folder is in use: put the new files over it
    for name in os.listdir(staging):
        s_, d_ = os.path.join(staging, name), os.path.join(dest, name)
        if os.path.isdir(d_) and not os.path.islink(d_):
            shutil.rmtree(d_, ignore_errors=True)
        elif os.path.lexists(d_):
            os.remove(d_)
        os.replace(s_, d_)


def install_torch(kind=None, progress=None, stop=None, packages=("torch",), indexes=None, need_free_gb=None):
    """Downloads PyTorch (kind "cpu", or "cuda" for an NVIDIA GPU; None picks by looking for one) into packages_dir().  progress(text) says what it is doing (it is called from the thread
    that runs this); stop() -> True ends it (Cancelled).  `packages`, `indexes` and `need_free_gb` are for checks.  Raises SetupError.  Nothing is left half done.  -> {"kind", "index"}"""
    say = progress or (lambda _t: None)
    stop = stop or (lambda: False)
    kind = kind or ("cuda" if nvidia_gpu() else "cpu")
    if kind not in ("cpu", "cuda"):
        raise SetupError(f"Unknown kind of download: {kind}")
    dest = packages_dir()
    parent = os.path.dirname(dest)
    try:
        os.makedirs(parent, exist_ok=True)
        free = shutil.disk_usage(parent).free / 1e9
    except OSError as e:
        raise SetupError(f"Cannot use the folder {parent}: {e}")
    need = NEED_FREE_GB[kind] if need_free_gb is None else need_free_gb
    if free < need:
        raise SetupError(f"There is not enough free disk space for this: about {need:.0f} GB is needed on the drive of {parent}, and {free:.1f} GB is free.")
    if indexes is None:
        indexes = [INDEX_CPU] if kind == "cpu" else ["https://download.pytorch.org/whl/" + t for t in CUDA_TAGS]
    staging, work = dest + ".new", dest + ".download"
    for d in (staging, work):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(staging)
    os.makedirs(work)
    used, last, ok = None, None, False
    what = ("Downloading PyTorch " + ("with NVIDIA GPU support" if kind == "cuda" else "(the CPU version)") + " - this is the big one ...") if "torch" in packages else "Downloading ..."
    try:
        for idx in indexes:
            for f in os.listdir(work):
                os.remove(os.path.join(work, f))
            try:
                _run_pip(["download", "--dest", work] + list(packages) + (["--index-url", idx] if idx else []), say, stop, what)
                used, ok = idx, True
                break
            except SetupError as e:
                last = e
                if "no matching distribution" not in str(e).lower() and "could not find a version" not in str(e).lower():
                    raise
        if not ok:
            raise last or SetupError("Nothing was downloaded.")
        wheels = sorted(w for w in os.listdir(work) if w.endswith(".whl"))
        if not wheels:
            raise last or SetupError("Nothing was downloaded.")
        for w in wheels:
            if stop():
                raise Cancelled()
            say(f"Unpacking {w.split('-')[0]} ...")
            unpack_wheel(os.path.join(work, w), staging)
        if stop():
            raise Cancelled()
        say("Putting the files in place ...")
        _put_in_place(staging, dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
    return {"kind": kind, "index": used}


def remove_packages():
    """Deletes what install_torch downloaded (the next start downloads it again)."""
    d = packages_dir()
    for p in (d, d + ".new", d + ".download"):
        shutil.rmtree(p, ignore_errors=True)
    if os.path.exists(d):
        raise SetupError(f"Some files in {d} could not be deleted: is a run still using them?")
