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

rem  STEP 3 - makes 8 small MADE-UP recordings (a simulated room, LiDAR packets and IMU, in the Pi recorder's format) in the folder "recordings", so every later step can be tried without real data.
rem  NOT REAL DATA.  Options go on the end, for example   "3 Make made-up recordings.bat" --count 12 --seconds 8
"%PY%" src\make_made_up_recordings.py --out recordings %*

set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo.& echo Stopped with an error ^(code %RC%^).  The lines above say why.
if not defined NOPAUSE pause
endlocal & exit /b %RC%
