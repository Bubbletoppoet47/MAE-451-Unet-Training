"""check_setup.py - says what "1 Setup.bat" installed, and whether it works (run by the setup at its end; run it again any time)."""
import importlib
import platform
import sys

print(f"Python {platform.python_version()}  ({sys.executable})")
bad = []
for name in ("numpy", "PIL", "cv2", "PyQt6.QtWidgets", "pandas", "matplotlib", "scipy", "torch"):
    try:
        m = importlib.import_module(name)
        print(f"  {name:16s} {getattr(m, '__version__', 'ok')}")
    except Exception as e:                                         # noqa: BLE001
        print(f"  {name:16s} MISSING ({type(e).__name__}: {e})")
        bad.append(name)
try:
    import torch
    if torch.cuda.is_available():
        print(f"  PyTorch sees the GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("  PyTorch has no GPU here (it trains on the CPU: fine for the made-up data, slow for real data).")
        print("  If this computer has an NVIDIA GPU, delete the folder .venv and run 1 Setup.bat again after updating the NVIDIA driver.")
except Exception:                                                  # noqa: BLE001
    pass
if bad:
    print("Not installed: " + ", ".join(bad))
    sys.exit(1)
print("The environment is ready.")
