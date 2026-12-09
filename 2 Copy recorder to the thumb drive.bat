@echo off
rem  STEP 2 - puts the Raspberry Pi's recording program on the thumb drive that goes into the Pi.  It asks for the drive letter (or give it as the first argument: "2 Copy recorder to the thumb drive.bat" D).
rem  It copies pi\app to <drive>:\Gimble_Pi\app, the launcher "Record RD data.desktop" to <drive>:\Gimble_Pi, and the camera calibration (and the older lens file and the target layout) only if the drive has none yet (a calibration is never overwritten).
rem  Then, once, on the Pi:  bash app/setup_pi.sh   (see pi\README.md).
setlocal
title Copy the recorder to the thumb drive
cd /d "%~dp0"
set "DRIVE=%~1"
if "%DRIVE%"=="" set /p "DRIVE=Drive letter of the thumb drive (for example D): "
set "DRIVE=%DRIVE:~0,1%"
if not exist "%DRIVE%:\" (
  echo There is no drive %DRIVE%:
  if not defined NOPAUSE pause
  exit /b 1
)
set "DEST=%DRIVE%:\Gimble_Pi"
echo Copying the recorder to %DEST% ...
xcopy /E /I /Y "pi\app" "%DEST%\app" >nul
if errorlevel 1 goto :fail
copy /Y "pi\Record RD data.desktop" "%DEST%\" >nul
if errorlevel 1 goto :fail
if not exist "%DEST%\settings" mkdir "%DEST%\settings"
if not exist "%DEST%\settings\camera_lens.json" copy "pi\settings\camera_lens.json" "%DEST%\settings\" >nul
if not exist "%DEST%\settings\lidar_camera_extrinsics.json" copy "pi\settings\lidar_camera_extrinsics.json" "%DEST%\settings\" >nul
if not exist "%DEST%\settings\camera_intrinsics.json" copy "pi\settings\camera_intrinsics.json" "%DEST%\settings\" >nul
if not exist "%DEST%\settings\target_layout.json" copy "pi\settings\target_layout.json" "%DEST%\settings\" >nul
echo.
echo Done.  On the Pi, plug the drive in and double-click "Gimble - Record RD data" ^(choose Execute if asked^).
if not defined NOPAUSE pause
endlocal & exit /b 0
:fail
echo Copying stopped with an error.  The lines above say why.
if not defined NOPAUSE pause
endlocal & exit /b 1
