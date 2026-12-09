@echo off
setlocal
title %~n0
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The Python environment is not made yet.  Run "1 Setup.bat" first.
  if not defined NOPAUSE pause
  exit /b 1
)
set "PY=%~dp0.venv\Scripts\python.exe"

rem  STEP 6, the same without the window.  The report's two runs were
rem      "6b Filter test (no window).bat" --max-error 15
rem      "6b Filter test (no window).bat" --max-error 26
rem  and on the made-up data   "6b Filter test (no window).bat" --small
rem  Results go in the folder "results" (one folder for each run), the kept networks in "work": a run with another maximum error reuses the networks round 1 already made.
set "FILTERTEST_HOME=%~dp0"
set "FILTERTEST_PYTHON=%PY%"
"%PY%" src\filter_test_cli.py datasets\dataset.zip %*

set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo.& echo Stopped with an error ^(code %RC%^).  The lines above say why.
if not defined NOPAUSE pause
endlocal & exit /b %RC%
