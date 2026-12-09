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

rem  STEP 6 - the Filter test, in its window: trains small networks on whole recordings, grades every picture by a network that never saw its recording, and keeps the pictures whose error is at or under the
rem  maximum error (good pictures).  Choose the dataset zip, set the maximum error (the report used 15 and 26 per cent) and press Run.  Read src\filter_test\README_filter_test.txt first.
rem  Settings, the kept networks ("work") and the results go next to this file (folders "results" and "work").
set "FILTERTEST_HOME=%~dp0"
set "FILTERTEST_PYTHON=%PY%"
set "FILTERTEST_GUI_PYTHON=%PY%"
set "DS="
if "%~1"=="" if exist "datasets\dataset.zip" set "DS=datasets\dataset.zip"
"%PY%" src\filter_test\filter_test.py %DS% %*

set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo.& echo Stopped with an error ^(code %RC%^).  The lines above say why.
if not defined NOPAUSE pause
endlocal & exit /b %RC%
