@echo off
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat (
    cmd /k ".venv\Scripts\activate.bat"
) else if exist venv\Scripts\activate.bat (
    cmd /k "venv\Scripts\activate.bat"
) else (
    echo Run installer_windows.bat first.
    pause
)
