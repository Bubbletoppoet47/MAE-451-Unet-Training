"""check_setup.py - says what "1 Setup.bat" installed, and whether it works (run by the setup at its end; run it again any time)."""
# Used to import each package by name.
import importlib
# Gives the Python version.
import platform
# Gives the Python path and the exit code.
import sys

# Say which Python is running.
print(f"Python {platform.python_version()}  ({sys.executable})")
# Names of the packages that failed to import.
bad = []
# The packages the program needs.
for name in ("numpy", "PIL", "cv2", "PyQt6.QtWidgets", "pandas", "matplotlib", "scipy", "torch"):
    # Try to import each one.
    try:
        # Import by name.
        m = importlib.import_module(name)
        # Show the package and its version.
        print(f"  {name:16s} {getattr(m, '__version__', 'ok')}")
    # Any failure counts as "not installed or broken".
    except Exception as e:                                         # noqa: BLE001
        # Show what went wrong.
        print(f"  {name:16s} MISSING ({type(e).__name__}: {e})")
        # Remember it for the summary.
        bad.append(name)
# Separate check: does PyTorch see an NVIDIA GPU?
try:
    import torch
    # True when PyTorch can use the GPU.
    if torch.cuda.is_available():
        # Say which GPU.
        print(f"  PyTorch sees the GPU: {torch.cuda.get_device_name(0)}")
    # No GPU found.
    else:
        # Training then runs on the CPU: fine for the made-up data, slow for real data.
        print("  PyTorch has no GPU here (it trains on the CPU: fine for the made-up data, slow for real data).")
        # The usual fix: reinstall after updating the NVIDIA driver.
        print("  If this computer has an NVIDIA GPU, delete the folder .venv and run 1 Setup.bat again after updating the NVIDIA driver.")
# If torch is missing, the loop above already reported it.
except Exception:                                                  # noqa: BLE001
    pass
# At least one package is missing.
if bad:
    # List them.
    print("Not installed: " + ", ".join(bad))
    # Exit code 1 = the setup is not complete.
    sys.exit(1)
# Everything imported fine.
print("The environment is ready.")
