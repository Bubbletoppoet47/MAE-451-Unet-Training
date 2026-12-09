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

rem  STEP 9 - the report's nine charts and the data behind them (CSV files and a MATLAB loader), made from two Filter test runs on the same dataset (maximum error 15 and 26 per cent) and, if you have them,
rem  the Trainer's network diagnostics.  Drag a results folder into this window when it asks, or type its path.  Output: the folder "chart_output".
set /p "R15=Results folder of the 15 per cent run: "
set /p "R26=Results folder of the 26 per cent run: "
set /p "DIAG=Folder with the lidar_*_diagnostic.txt files (just press Enter if you have none): "
set "R15=%R15:"=%"
set "R26=%R26:"=%"
set "DIAG=%DIAG:"=%"
if defined DIAG (
  "%PY%" report_figures\make_figures.py --max15 "%R15%" --max26 "%R26%" --diag "%DIAG%" --out chart_output
) else (
  "%PY%" report_figures\make_figures.py --max15 "%R15%" --max26 "%R26%" --out chart_output
)

set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo.& echo Stopped with an error ^(code %RC%^).  The lines above say why.
if not defined NOPAUSE pause
endlocal & exit /b %RC%
