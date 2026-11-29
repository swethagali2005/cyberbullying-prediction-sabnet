@echo off
setlocal
cd /d "%~dp0.."

set "PY_EXE=.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not exist "%PY_EXE%" (
    echo Virtual environment not found. Run install.bat first.
    pause
    exit /b 1
)

"%PY_EXE%" src\tk_app.py
