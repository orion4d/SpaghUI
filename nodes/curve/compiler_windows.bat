@echo off
setlocal
cd /d "%~dp0"
rustc --edition 2021 --crate-type cdylib -O curves.rs -o curves.dll
if errorlevel 1 (
  echo Build failed. Check that Rust and the C++ build tools are installed.
  pause
  exit /b 1
)
echo Rust curves built in the node directory. Restart Nodal Studio to enable them.
pause
