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

rem  STEP 7 - dataset zip in, distance model out: models\speck.oplm  (plus its log and the error after every epoch).  Whole recordings are held out to pick the best epoch.
rem  Options go on the end, for example   --epochs 100   or   --size s   or   --only-good results\20261207_163030_max15   (train on the good pictures of a Filter test run).
"%PY%" src\train_model.py datasets\dataset.zip --out models\speck.oplm %*

set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo.& echo Stopped with an error ^(code %RC%^).  The lines above say why.
if not defined NOPAUSE pause
endlocal & exit /b %RC%
