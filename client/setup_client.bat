@echo off
rem One-time setup on the Windows PC with the cameras: a private Python environment (client\.venv).
rem The pylon USB camera driver must already be installed (see the Basler-MultiCam-Viewer README).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    python -m venv .venv
    if errorlevel 1 goto :fail
)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto :fail
.venv\Scripts\python.exe -c "from pypylon import pylon; print('pypylon OK, pylon', pylon.GetPylonVersionString())"
if errorlevel 1 goto :fail
echo.
echo Setup done. Start streaming with run_client.bat
pause
exit /b 0

:fail
echo.
echo Setup failed - see the messages above.
pause
exit /b 1
