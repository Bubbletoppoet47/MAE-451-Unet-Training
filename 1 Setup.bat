@echo off
rem  STEP 1 - makes the program's own Python environment (the folder .venv next to this file) and installs what every other step needs.  Run it once.
rem  Needs: Python 3.10, 3.11, 3.12 or 3.13 from python.org (tick "Add python.exe to PATH" in its installer) and an internet connection.
rem  PyTorch is about 0.3 GB to download (CPU) or about 2.5 GB (NVIDIA GPU: used when nvidia-smi answers).  To start over, delete the folder .venv and run this again.
setlocal
title Setup
cd /d "%~dp0"

set "BASEPY="
for %%V in (3.12 3.11 3.10 3.13) do if not defined BASEPY (
  py -%%V -c "import sys" >nul 2>nul && set "BASEPY=py -%%V"
)
if not defined BASEPY (
  python -c "import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 13)" >nul 2>nul && set "BASEPY=python"
)
if not defined BASEPY goto :nopython

if exist ".venv\Scripts\python.exe" goto :have_venv
echo Making the environment in "%~dp0.venv" with %BASEPY% ...
%BASEPY% -m venv ".venv"
if errorlevel 1 goto :fail
:have_venv
set "PY=%~dp0.venv\Scripts\python.exe"

"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto :fail

set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
nvidia-smi >nul 2>nul && set "TORCH_INDEX=https://download.pytorch.org/whl/cu124"
echo.
echo Installing PyTorch from %TORCH_INDEX%  ^(a few minutes^) ...
"%PY%" -m pip install torch --index-url %TORCH_INDEX%
if errorlevel 1 goto :fail

echo.
echo Installing the other packages ...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

echo.
"%PY%" src\check_setup.py
if errorlevel 1 goto :fail
echo.
echo Setup is done.  Next: "3 Make made-up recordings.bat" to try everything without real data, or record with the Pi ^(step 2^).
if not defined NOPAUSE pause
endlocal & exit /b 0

:nopython
echo.
echo No Python 3.10 to 3.13 was found.  Install one from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) and run this again.
if not defined NOPAUSE pause
endlocal & exit /b 1

:fail
echo.
echo Setup stopped with an error.  The lines above say why ^(no internet is the usual reason^).  Run this again to carry on.
if not defined NOPAUSE pause
endlocal & exit /b 1
