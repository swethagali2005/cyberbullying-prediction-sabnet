@echo off
title Cyberbullying Prediction - Launching Web & Desktop App
cd /d "%~dp0"

set "PYW_EXE=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW_EXE%" set "PYW_EXE=%LOCALAPPDATA%\Programs\Python\Python313\pythonw.exe"

if not exist "%PYW_EXE%" (
    echo [ERROR] Compatible Python 3.13 environment not found.
    echo [FIX]   Run scripts\install.bat first.
    pause
    exit /b 1
)

start "" "%PYW_EXE%" "%~dp0src\launch_suite.py"
