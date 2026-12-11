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
import os  # paths and folders
import re  # picks file names out of pip's messages
import shlex  # splits extra pip arguments
import shutil  # copies, moves and deletes files and folders
import subprocess  # runs pip and nvidia-smi
import sys  # finds the running Python
import tempfile
import threading  # reads pip's output while the main code waits
import zipfile  # opens the downloaded wheel files

# This file's folder.
HERE = os.path.dirname(os.path.abspath(__file__))
SITE_VAR = "FILTERTEST_SITE"  # the environment variable that hands the PyTorch folders to the training programs
PACKAGES_VAR = "FILTERTEST_PACKAGES"        # (for checks) a folder to use instead of "packages" next to this file
PIP_ARGS_VAR = "FILTERTEST_PIP_ARGS"        # more arguments for pip, e.g. a proxy or --find-links
INDEX_CPU = "https://download.pytorch.org/whl/cpu"  # where pytorch.org keeps the CPU build
CUDA_TAGS = ("cu128", "cu126", "cu124")      # the CUDA builds to try, newest first: the first that exists for this Python is used
NEED_FREE_GB = {"cpu": 3.0, "cuda": 12.0}    # free disk space for the download and the unpacked files together
DOWNLOAD_TEXT = {"cpu": "about 0.3 GB to download, about 1 GB on disk", "cuda": "about 3 GB to download, about 6 GB on disk"}  # the sizes shown to the person
PIP_COMMON = ["--only-binary=:all:", "--disable-pip-version-check", "--no-input", "--progress-bar", "off", "--no-cache-dir"]  # options for every pip call: ready-made wheels only, no version check, no questions, no progress bar, no cache
NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # on Windows, stops a console window from flashing up; 0 elsewhere

# what a program run with the training Python puts first, so that it finds the packages (the same few lines as the Trainer's):
SITE_HOOK = ("import os as _os, sys as _sys\n"
             "for _p in reversed([_x for _x in (_os.environ.get('" + SITE_VAR + "') or '').split(_os.pathsep) if _x]):\n"
             "    if _os.path.isdir(_p) and _p not in _sys.path:\n        _sys.path.insert(1, _p)\n")


class SetupError(Exception):
    """What went wrong while getting PyTorch, in words for the person."""


# Raised when the person stops the download.
class Cancelled(Exception):
    pass


def packages_dir():
    # The folder named by the environment variable if it is set, otherwise "packages" next to this file.
    return os.path.abspath(os.environ.get(PACKAGES_VAR) or os.path.join(HERE, "packages"))


# Is there anything in the packages folder?
def has_packages():
    # The packages folder.
    d = packages_dir()
    # Look inside it.
    try:
        # Yes if it exists and is not empty.
        return os.path.isdir(d) and bool(os.listdir(d))
    # It cannot be read...
    except OSError:
        # ...so it counts as empty.
        return False


def _norm_path(p):
    # A path in one fixed form (full, links resolved, upper and lower case as the system treats them), so two paths can be compared.
    return os.path.normcase(os.path.realpath(os.path.abspath(p)))


def own_python():
    """The console python.exe of the Python that runs the window (pythonw.exe has no pipes)."""
    # The Python that is running (or just the name python).
    exe = sys.executable or "python"
    # Its folder and its file name.
    d, n = os.path.split(exe)
    # If it was started as pythonw.exe or openpara.exe...
    if n.lower() in ("pythonw.exe", "openpara.exe"):
        # ...look for the console python.exe beside it.
        c = os.path.join(d, "python.exe")
        # Is it there?
        if os.path.exists(c):
            # Then use it.
            return c
    # Otherwise use the running Python itself.
    return exe


# Is this the Python that runs the window?
def is_own_python(python):
    # No Python was named.
    if not python:
        # So it is not.
        return False
    # Compare the two paths.
    try:
        # Is it the running Python, or its console twin?
        return _norm_path(python) in {_norm_path(sys.executable), _norm_path(own_python())}
    # A path that cannot be checked...
    except OSError:
        # ...is not the same.
        return False


def child_env(python, extra=None, sites=None):
    """The environment for a program run with `python`.
    sites: PyTorch folders to read from (OpenPara's, see openpara_sites): they are put on the path instead of the downloaded packages, and nothing is written into them (no .pyc files).
    Without sites, the downloaded packages are on the path when `python` is the Python that runs the window."""
    # Start from this program's own environment.
    env = dict(os.environ)
    # Extra values were given...
    if extra:
        # ...add them.
        env.update(extra)
    # PyTorch folders were given.
    if sites:
        # Hand them over, separated the way the system separates paths.
        env[SITE_VAR] = os.pathsep.join(sites)
        # Tell Python not to write .pyc files into them.
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    # No folders given: use the downloaded packages, but only for the Python that runs the window.
    elif is_own_python(python) and has_packages():
        # Hand over the packages folder.
        env[SITE_VAR] = packages_dir()
    # Anything else...
    else:
        # ...gets no PyTorch folder from here.
        env.pop(SITE_VAR, None)
    # The finished environment.
    return env


def _openpara_user_dirs():
    """The folders OpenPara keeps its own files in (OPARA_USER_DIR, or %LOCALAPPDATA%\\OpenPara Playground)."""
    # The folders found.
    out = []
    # A folder OpenPara was told to use, if any.
    d = os.environ.get("OPARA_USER_DIR")
    # If there is one...
    if d:
        # ...it comes first.
        out.append(d)
    # The usual place for such files: LOCALAPPDATA, or a folder under the user's home.
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    # Two folder names it may use there.
    for n in ("OpenPara Playground", "OpenPara"):
        # Add each one.
        out.append(os.path.join(base, n))
    # The list without repeated folders.
    return [x for n, x in enumerate(out) if x not in out[:n]]


def has_torch(folder):
    """True when `folder` holds the torch package (what a site or packages folder has when PyTorch was put there)."""
    # Yes if the folder has torch/__init__.py and a torch/lib folder.
    return os.path.isfile(os.path.join(folder, "torch", "__init__.py")) and os.path.isdir(os.path.join(folder, "torch", "lib"))


def openpara_sites():
    """[(folder, who)]: the folders where OpenPara already has PyTorch, the likeliest GPU build first: the Trainer's (OPARA_TRAIN_SITE, or Trainer\\packages in OpenPara's folder), then the add-ons' site folders.
    Only folders that hold torch are listed.  They are read, never written."""
    # The folders found, each with a name saying whose it is.
    found = []

    # Add a folder to the list if it exists, holds torch and is not listed yet.
    def add(folder, who):
        # (the three checks)
        if folder and os.path.isdir(folder) and has_torch(folder) and _norm_path(folder) not in [_norm_path(f) for f, _ in found]:
            # Add it with its full path.
            found.append((os.path.abspath(folder), who))
    # First the Trainer's folder, if the environment variable names one...
    add(os.environ.get("OPARA_TRAIN_SITE"), "OpenPara's Trainer")
    # ...then Trainer/packages in each of OpenPara's folders...
    for d in _openpara_user_dirs():
        # (the Trainer's own packages)
        add(os.path.join(d, "Trainer", "packages"), "OpenPara's Trainer")
    # ...then the add-ons' site folders.
    for d in _openpara_user_dirs():
        # Look for the add-ons.
        try:
            # The add-ons installed there.
            names = sorted(os.listdir(os.path.join(d, "addons")))
        # No add-ons folder here...
        except OSError:
            # ...try the next one.
            continue
        # Each add-on.
        for n in names:
            # Name it after its folder.
            add(os.path.join(d, "addons", n, "site"), "OpenPara's " + n.replace("_", " ") + " add-on")
    # The folders, with who they belong to.
    return found


def nvidia_gpu():
    """The name of an NVIDIA GPU in this computer (nvidia-smi), or None."""
    # Where the nvidia-smi program might be: first on the search path.
    cands = [shutil.which("nvidia-smi")]
    # On Windows also try its two usual folders.
    if os.name == "nt":
        cands += [os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
                  os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")]
    # Try each place.
    for exe in cands:
        # Only if there is a file there.
        if exe and os.path.isfile(exe):
            # Run it.
            try:
                # Ask it for the graphics card's name, waiting at most 10 seconds.
                r = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10, creationflags=NO_WINDOW)
            # It would not run...
            except (OSError, subprocess.SubprocessError):
                # ...try the next place.
                continue
            # One name per line of its output.
            names = [x.strip() for x in r.stdout.splitlines() if x.strip()]
            # It worked and gave a name...
            if r.returncode == 0 and names:
                # ...so use the first card.
                return names[0]
    # No NVIDIA card was found.
    return None


# Stop a program and everything it started.
def _kill_tree(proc):
    # Try the proper way first.
    try:
        # On Windows...
        if os.name == "nt":
            # ...taskkill with /T ends the program and all the programs it started.
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=20, creationflags=NO_WINDOW)
        # Elsewhere...
        else:
            # ...stop just the program itself.
            proc.kill()
    # If that did not work...
    except (OSError, subprocess.SubprocessError):
        # ...stop just the program itself.
        proc.kill()


# A hint in plain words for the person, chosen from what pip printed.
def _pip_hint(text):
    # Lower case, so the words are easy to find.
    low = text.lower()
    # A certificate problem.
    if "certificate_verify_failed" in low or ("ssl" in low and "certificate" in low):
        # Explain it and suggest fixes.
        return ("\n\nThe download server's certificate was not trusted: this computer or its network (antivirus that scans HTTPS, a firewall, a VPN) is in the way, or Windows is "
                "missing a root certificate.  Opening https://pypi.org in your browser once, Windows Update, or switching off HTTPS scanning for a moment can fix it.")
    # pip found no download that fits.
    if "no matching distribution" in low or "could not find a version" in low:
        # Say so.
        return "\n\nNo download exists for this Python or this computer's kind of processor, or the download server does not have it."
    # A network problem.
    if any(w in low for w in ("connection", "timed out", "max retries", "name or service", "getaddrinfo", "proxy")):
        # Ask if the computer is online.
        return "\n\nIs this computer online?  The download server could not be reached."
    # The disk is full.
    if "no space left" in low or "errno 28" in low:
        # Say so.
        return "\n\nThe disk is full."
    # No hint for anything else.
    return ""


def _run_pip(args, say, stop, what):
    """Runs  python -m pip <args>  (the window's own Python), saying what it is doing and ending it when stop() says so.  Raises SetupError / Cancelled."""
    # The command: this Python's pip, the given arguments, the standard options and any extra ones from the environment variable.
    cmd = [own_python(), "-m", "pip"] + list(args) + PIP_COMMON + shlex.split(os.environ.get(PIP_ARGS_VAR, ""))
    # A copy of the environment: output in UTF-8 and no pip version check.
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PIP_DISABLE_PIP_VERSION_CHECK="1")
    # pip must not be given the packages folder.
    env.pop(SITE_VAR, None)
    # Start pip.
    try:
        # Run it, collecting its output (errors included) and giving it no keyboard input.
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", env=env,
                                creationflags=NO_WINDOW)
    # pip would not start.
    except OSError as e:
        # Say so.
        raise SetupError(f"pip could not be started ({e}).")
    # The last lines pip printed.
    tail = []

    # Runs in a helper thread: reads pip's output line by line.
    def read():
        # Each line pip prints.
        for raw in proc.stdout:
            # Without the line ending.
            line = raw.rstrip()
            # A blank line...
            if not line:
                # ...is skipped.
                continue
            # Remember the line...
            tail.append(line)
            # ...but only the last 40.
            del tail[:-40]
            # Is it a Downloading line, with a file name and its size?
            m = re.match(r"\s*Downloading (\S+) \(([^)]+)\)", line)
            # Yes.
            if m:
                # Tell the person which file is coming.
                say(f"Downloading {m.group(1)} ({m.group(2)}) ...")
            # Or a Collecting line.
            elif line.lstrip().startswith("Collecting "):
                # Tell the person which package pip is looking up.
                say("Looking up " + line.split()[1] + " ...")
    # Read in the background, so this function can keep checking for a stop.
    t = threading.Thread(target=read, daemon=True)
    # Start reading.
    t.start()
    # Tell the person what is going on.
    say(what)
    # While pip is still running...
    while t.is_alive():
        # ...check whether the person cancelled.
        if stop():
            # End pip and anything it started.
            _kill_tree(proc)
            # Give the reader up to 5 seconds to finish.
            t.join(5)
            # Leave.
            raise Cancelled()
        # Wait a quarter of a second, then check again.
        t.join(0.25)
    # pip's exit code.
    code = proc.wait()
    # Anything but 0 means it failed.
    if code != 0:
        # All the remembered lines as one text.
        text = "\n".join(tail)
        # Show the last 12 lines and a hint.
        raise SetupError(f"The download did not work (pip ended with code {code}):\n" + "\n".join(tail[-12:]) + _pip_hint(text))


def unpack_wheel(wheel, site):
    """Unpacks a wheel into `site` the way an install would (as OpenPara's add-on manager does): purelib / platlib and data files go below `site`; scripts, headers and docs are left out.
    (pip's own --target loses a wheel's data and DLL files on Windows.)"""
    # The destination folder, with links resolved.
    root = os.path.realpath(site)
    # A wheel is a zip file.
    with zipfile.ZipFile(wheel) as z:
        # Each file inside it.
        for info in z.infolist():
            # Its name.
            n = info.filename
            # A folder entry...
            if n.endswith("/"):
                # ...has nothing to unpack.
                continue
            # The name split into its parts.
            parts = n.split("/")
            # Files under a .data folder are sorted by their kind.
            if parts[0].endswith(".data"):
                # Only purelib, platlib and data files are used...
                if len(parts) < 3 or parts[1] not in ("purelib", "platlib", "data"):
                    # ...the rest is left out.
                    continue
                # Headers and docs are left out too.
                if parts[1] == "data" and parts[2] in ("include", "share"):
                    # Skip them.
                    continue
                # Drop the .data and kind parts from the path.
                parts = parts[2:]
            # Files ending in .dll.lib are left out.
            if n.endswith(".dll.lib"):
                # Skip it.
                continue
            # Where the file goes.
            dest = os.path.realpath(os.path.join(site, *parts))
            # It must stay inside the destination folder.
            if not dest.startswith(root + os.sep):
                # Otherwise refuse the package.
                raise SetupError("A package file contains an unsafe path.")
            # Make its folder.
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            # Copy the file out of the wheel...
            with z.open(info) as src, open(dest, "wb") as out:
                # ...in pieces.
                shutil.copyfileobj(src, out)


def _put_in_place(staging, dest):
    """Replaces the packages folder by the staged one (a clean replacement: nothing of an older install is left)."""
    # Delete the old packages folder, if there is one.
    shutil.rmtree(dest, ignore_errors=True)
    # It is gone...
    if not os.path.exists(dest):
        # ...so the staged folder takes its place.
        os.replace(staging, dest)
        # Done.
        return
    os.makedirs(dest, exist_ok=True)                                  # something in the old folder is in use: put the new files over it
    # Otherwise move the staged files in one by one.
    for name in os.listdir(staging):
        # Where the file is, and where it goes.
        s_, d_ = os.path.join(staging, name), os.path.join(dest, name)
        # An old folder in the way...
        if os.path.isdir(d_) and not os.path.islink(d_):
            # ...is deleted, ignoring errors.
            shutil.rmtree(d_, ignore_errors=True)
        # An old file or link in the way...
        elif os.path.lexists(d_):
            # ...is removed.
            os.remove(d_)
        # Move the new one into place.
        os.replace(s_, d_)


def install_torch(kind=None, progress=None, stop=None, packages=("torch",), indexes=None, need_free_gb=None):
    """Downloads PyTorch (kind "cpu", or "cuda" for an NVIDIA GPU; None picks by looking for one) into packages_dir().  progress(text) says what it is doing (it is called from the thread
    that runs this); stop() -> True ends it (Cancelled).  `packages`, `indexes` and `need_free_gb` are for checks.  Raises SetupError.  Nothing is left half done.  -> {"kind", "index"}"""
    # Report through the function given, or say nothing.
    say = progress or (lambda _t: None)
    # Never stop unless a stop function was given.
    stop = stop or (lambda: False)
    # No kind given: the CUDA build if an NVIDIA card is found, else the CPU build.
    kind = kind or ("cuda" if nvidia_gpu() else "cpu")
    # Only those two kinds exist.
    if kind not in ("cpu", "cuda"):
        # Say so.
        raise SetupError(f"Unknown kind of download: {kind}")
    # Where the packages will end up.
    dest = packages_dir()
    # The folder that holds it.
    parent = os.path.dirname(dest)
    # Check the folder.
    try:
        # Make sure it exists...
        os.makedirs(parent, exist_ok=True)
        # ...and see how much disk space is free there, in gigabytes.
        free = shutil.disk_usage(parent).free / 1e9
    # The folder cannot be used.
    except OSError as e:
        # Say so.
        raise SetupError(f"Cannot use the folder {parent}: {e}")
    # How much free space is needed (a number given for checks wins).
    need = NEED_FREE_GB[kind] if need_free_gb is None else need_free_gb
    # There is not enough.
    if free < need:
        # Say how much is needed and how much is free.
        raise SetupError(f"There is not enough free disk space for this: about {need:.0f} GB is needed on the drive of {parent}, and {free:.1f} GB is free.")
    # No download addresses were given.
    if indexes is None:
        # The CPU build has one; the CUDA build tries one address per CUDA version, newest first.
        indexes = [INDEX_CPU] if kind == "cpu" else ["https://download.pytorch.org/whl/" + t for t in CUDA_TAGS]
    # Two temporary folders next to the packages: one to unpack into and one to download into.
    staging, work = dest + ".new", dest + ".download"
    # Both temporary folders...
    for d in (staging, work):
        # ...are cleared of anything left from an earlier try.
        shutil.rmtree(d, ignore_errors=True)
    # Then both are made fresh.
    os.makedirs(staging)
    os.makedirs(work)
    # The address that worked, the last error, and whether a download worked.
    used, last, ok = None, None, False
    # The sentence shown while pip downloads.
    what = ("Downloading PyTorch " + ("with NVIDIA GPU support" if kind == "cuda" else "(the CPU version)") + " - this is the big one ...") if "torch" in packages else "Downloading ..."
    # Whatever happens, the temporary folders are cleaned up at the end.
    try:
        # Try each address in turn.
        for idx in indexes:
            # Clear the download folder before each try.
            for f in os.listdir(work):
                # (delete the leftover file)
                os.remove(os.path.join(work, f))
            # Try this address.
            try:
                # Download the wheels (pip download) from this address.
                _run_pip(["download", "--dest", work] + list(packages) + (["--index-url", idx] if idx else []), say, stop, what)
                # It worked: note the address...
                used, ok = idx, True
                # ...and stop trying.
                break
            # It did not work.
            except SetupError as e:
                # Remember the error.
                last = e
                # Only a "not found" error moves on to the next address...
                if "no matching distribution" not in str(e).lower() and "could not find a version" not in str(e).lower():
                    # ...any other error is passed on.
                    raise
        # No address worked.
        if not ok:
            # Pass on the last error.
            raise last or SetupError("Nothing was downloaded.")
        # The wheel files that were downloaded.
        wheels = sorted(w for w in os.listdir(work) if w.endswith(".whl"))
        # There are none.
        if not wheels:
            # So nothing was downloaded.
            raise last or SetupError("Nothing was downloaded.")
        # Unpack each wheel.
        for w in wheels:
            # Check for a stop before each one.
            if stop():
                # Leave.
                raise Cancelled()
            # Tell the person which package.
            say(f"Unpacking {w.split('-')[0]} ...")
            # Unpack it into the staging folder.
            unpack_wheel(os.path.join(work, w), staging)
        # Check once more for a stop.
        if stop():
            # Leave.
            raise Cancelled()
        # Tell the person.
        say("Putting the files in place ...")
        # Swap the finished folder in.
        _put_in_place(staging, dest)
    # Whatever happened...
    finally:
        # ...delete the staging folder...
        shutil.rmtree(staging, ignore_errors=True)
        # ...and the download folder.
        shutil.rmtree(work, ignore_errors=True)
    # Which kind and which address worked.
    return {"kind": kind, "index": used}


def remove_packages():
    """Deletes what install_torch downloaded (the next start downloads it again)."""
    # The packages folder.
    d = packages_dir()
    # The folder and any leftover temporary folders...
    for p in (d, d + ".new", d + ".download"):
        # ...are deleted.
        shutil.rmtree(p, ignore_errors=True)
    # Something is still there.
    if os.path.exists(d):
        # Say that some files could not be deleted.
        raise SetupError(f"Some files in {d} could not be deleted: is a run still using them?")
