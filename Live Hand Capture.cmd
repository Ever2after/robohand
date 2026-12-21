@echo off
cd /d "%~dp0"
if not exist ".venv-live\Scripts\python.exe" (
    echo Install the live capture environment using live_hand_retarget\README.md.
    pause
    exit /b 1
)
".venv-live\Scripts\python.exe" -m live_hand_retarget.capture_studio %*
