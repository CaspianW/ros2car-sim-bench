@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if %errorlevel%==0 (
    python sim_server.py %*
    set "RC=%errorlevel%"
) else (
    py -3 sim_server.py %*
    set "RC=%errorlevel%"
)

if not "%RC%"=="0" (
    echo.
    echo [ros2car_sim] Server exited with code %RC%.
    pause
)
exit /b %RC%
