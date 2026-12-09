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

rem  STEP 4 - raw recordings -> session folders (pictures, depth pictures, LiDAR points) in the folder "sessions".  The settings that move each LiDAR dot to the moment of the picture are found from each recording.
rem  With nothing given it exports every recording in the folder "recordings".  Or drag recording folders onto this file.  Options go on the end, for example   --every 2   or   --settings src\rd\rd_settings.json
rem  The recordings the Pi writes are in  rd_dataset  on the thumb drive: copy them to the folder "recordings" first.
if "%~1"=="" (
  "%PY%" src\export_session.py recordings --out sessions
) else (
  "%PY%" src\export_session.py %* --out sessions
)

set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo.& echo Stopped with an error ^(code %RC%^).  The lines above say why.
if not defined NOPAUSE pause
endlocal & exit /b %RC%
