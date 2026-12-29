@echo off
rem Stream all connected Basler cameras to the pose server on the GPU server.
rem Options pass straight through, e.g.   run_client.bat --size full     run_client.bat --sync --fps 30
rem Stop with Ctrl+C.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist %PY% set PY=..\..\Basler-MultiCam-Viewer\.venv\Scripts\python.exe
if not exist %PY% (
    echo No Python environment found: run setup_client.bat first.
    pause
    exit /b 1
)
%PY% basler_stream.py %*
if errorlevel 1 pause
