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

rem  STEP 8 - loads the newest model in the folder "models" and tests it.
rem  With nothing given:  the dataset zip  (scored against the LiDAR dots)  and the first 20 pictures of every recording in "recordings"  (the Pi's own pictures, a look at what the model sees).
rem  Or drag onto this file: pictures, videos, recording folders, folders of pictures, a dataset zip.  Results go in a new folder under "tests_output".
rem  To use another model, set MODEL first:   set MODEL=models\other.oplm
if not defined MODEL (
  for /f "delims=" %%F in ('dir /b /o-d "models\*.oplm" 2^>nul') do if not defined MODEL set "MODEL=models\%%F"
)
if not defined MODEL (
  echo There is no model in the folder "models".  Run "7 Train model.bat" first.
  if not defined NOPAUSE pause
  exit /b 1
)
echo Testing %MODEL%
if "%~1"=="" (
  "%PY%" src\test_model.py "%MODEL%" datasets\dataset.zip recordings --max-frames 20 --out "tests_output\%~n0"
) else (
  "%PY%" src\test_model.py "%MODEL%" %*
)

set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo.& echo Stopped with an error ^(code %RC%^).  The lines above say why.
if not defined NOPAUSE pause
endlocal & exit /b %RC%
