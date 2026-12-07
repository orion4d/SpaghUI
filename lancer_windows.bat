@echo off
setlocal
title SpaghUI
chcp 65001 >nul
pushd "%~dp0"
if errorlevel 1 (
    echo Could not open the SpaghUI directory.
    if not defined SPAGHUI_NO_PAUSE pause
    exit /b 1
)

set "SPAGHUI_PYTHON=.venv\Scripts\python.exe"
if not exist "%SPAGHUI_PYTHON%" set "SPAGHUI_PYTHON=venv\Scripts\python.exe"
if not exist "%SPAGHUI_PYTHON%" (
    echo Python environment not found.
    echo Run installer_windows.bat first. See INSTALLATION.md.
    popd
    if not defined SPAGHUI_NO_PAUSE pause
    exit /b 1
)

"%SPAGHUI_PYTHON%" -X utf8 -X faulthandler -u -B app.py --supervise-console --console %*
set "SPAGHUI_EXIT=%ERRORLEVEL%"
popd
echo.
if not "%SPAGHUI_EXIT%"=="0" (
    echo SpaghUI exited with code %SPAGHUI_EXIT%.
    echo Startup details, when available: "%~dp0data\logs\launcher-error.log"
)
if not defined SPAGHUI_NO_PAUSE pause
exit /b %SPAGHUI_EXIT%
