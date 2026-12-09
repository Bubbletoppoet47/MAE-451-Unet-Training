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

rem  Runs every step on made-up data in a temporary folder and says which worked.  About 10 minutes on a CPU.  Nothing real is touched.
"%PY%" tests\run_checks.py %*

set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo.& echo Stopped with an error ^(code %RC%^).  The lines above say why.
if not defined NOPAUSE pause
endlocal & exit /b %RC%
