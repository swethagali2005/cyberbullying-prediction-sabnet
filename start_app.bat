@echo off
title SAB-Net Cyberbullying Detection - Starting...
cd /d "%~dp0"

set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"

if not exist "%PY_EXE%" (
    echo [ERROR] Compatible Python environment not found.
    pause
    exit /b 1
)

"%PY_EXE%" src\app.py
