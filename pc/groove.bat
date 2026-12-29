@echo off
rem Groove Match from the Windows PC with the cameras: the game setup on the GPU server (over ssh) and the camera
rem client on this PC.
rem   groove.bat start     start everything that is not running, then open the Play page
rem   groove.bat stop      stop the pose server, the RTX stage and the camera client
rem   groove.bat restart   stop, then start (use this when anything misbehaves)
rem   groove.bat status    one look at everything
rem   groove.bat logs      the last lines of the pose server and the stage
rem Settings (set them before, or edit the defaults below):
rem   GROOVE_HOST         the GPU server's name for ssh and the browser (default gpu-host; needs ssh key login)
rem   GROOVE_REPO         where this repository is cloned on the server (default ~/groove-match)
rem   GROOVE_CLIENT_ARGS  camera client options (default --size full)
setlocal
set "REPO_PC=%~dp0.."
if not defined GROOVE_HOST set "GROOVE_HOST=gpu-host"
if not defined GROOVE_REPO set "GROOVE_REPO=~/groove-match"
if not defined GROOVE_CLIENT_ARGS set "GROOVE_CLIENT_ARGS=--size full"
set "PLAY=http://%GROOVE_HOST%:8522/play"
set "CMD=%~1"
if "%CMD%"=="" set "CMD=status"
if /i "%CMD%"=="start" goto start
if /i "%CMD%"=="stop" goto stop
if /i "%CMD%"=="restart" goto restart
if /i "%CMD%"=="status" goto status
if /i "%CMD%"=="logs" goto logs
echo usage: groove.bat start ^| stop ^| restart ^| status ^| logs
exit /b 2

:start
ssh %GROOVE_HOST% "bash %GROOVE_REPO%/scripts/groove.sh start"
call :client_start
echo [pc] opening the Play page: %PLAY%
start "" "%PLAY%"
goto :eof

:stop
ssh %GROOVE_HOST% "bash %GROOVE_REPO%/scripts/groove.sh stop"
call :client_stop
goto :eof

:restart
call :client_stop
ssh %GROOVE_HOST% "bash %GROOVE_REPO%/scripts/groove.sh restart"
call :client_start
goto :eof

:status
ssh %GROOVE_HOST% "bash %GROOVE_REPO%/scripts/groove.sh status"
call :client_status
goto :eof

:logs
ssh %GROOVE_HOST% "bash %GROOVE_REPO%/scripts/groove.sh logs"
goto :eof

rem ---- the camera client: running = a connection from this PC to the server's camera port 9870
:client_status
powershell -NoProfile -Command "$ip = ([System.Net.Dns]::GetHostAddresses('%GROOVE_HOST%') | Where-Object AddressFamily -eq 'InterNetwork')[0].IPAddressToString; if (Get-NetTCPConnection -RemoteAddress $ip -RemotePort 9870 -State Established -ErrorAction SilentlyContinue) { 'camera client on this PC: running' } else { 'camera client on this PC: NOT running (groove.bat start)' }"
exit /b 0

:client_start
powershell -NoProfile -Command "$ip = ([System.Net.Dns]::GetHostAddresses('%GROOVE_HOST%') | Where-Object AddressFamily -eq 'InterNetwork')[0].IPAddressToString; if (Get-NetTCPConnection -RemoteAddress $ip -RemotePort 9870 -State Established -ErrorAction SilentlyContinue) { exit 1 } else { exit 0 }"
if errorlevel 1 (
  echo [pc] camera client is already running
) else (
  echo [pc] starting the camera client in its own window: run_client.bat --server %GROOVE_HOST% %GROOVE_CLIENT_ARGS%
  start "Groove Match camera client" /D "%REPO_PC%\client" cmd /k run_client.bat --server %GROOVE_HOST% %GROOVE_CLIENT_ARGS%
)
exit /b 0

:client_stop
powershell -NoProfile -Command "$ip = ([System.Net.Dns]::GetHostAddresses('%GROOVE_HOST%') | Where-Object AddressFamily -eq 'InterNetwork')[0].IPAddressToString; $c = Get-NetTCPConnection -RemoteAddress $ip -RemotePort 9870 -State Established -ErrorAction SilentlyContinue; if (-not $c) { '[pc] camera client is not running'; exit 0 }; foreach ($id in ($c.OwningProcess | Sort-Object -Unique)) { try { Stop-Process -Id $id -ErrorAction Stop; '[pc] camera client stopped' } catch { '[pc] the camera client runs as administrator: close its window yourself (Ctrl+C)' } }"
exit /b 0
