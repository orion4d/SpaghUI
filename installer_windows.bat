@echo off
setlocal
title SpaghUI - Installation
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install.ps1" %*
set "SPAGHUI_INSTALL_EXIT=%ERRORLEVEL%"
if not defined SPAGHUI_NO_PAUSE pause
exit /b %SPAGHUI_INSTALL_EXIT%
