@echo off
title Cyberbullying Prediction - Desktop Application
echo ====================================================================
echo  Cyberbullying Prediction Using Machine Learning
echo  SAB-Net Desktop Application v1.0.0
echo ====================================================================
cd /d "%~dp0"

set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"

if not exist "%PY_EXE%" (
    echo [ERROR] Compatible Python environment not found.
    echo [FIX]   Run: scripts\install.bat
    echo.
    pause
    exit /b 1
)

echo [OK] Using Python: "%PY_EXE%"

if not exist "artifacts\cyby24\model_meta.json" (
    echo [ERROR] Model artifacts missing in artifacts\cyby24\
    echo [FIX]   Ensure all .joblib files are present in artifacts\cyby24\
    pause
    exit /b 1
)

echo [OK] Model artifacts present.
echo Starting Desktop Application...
echo.
"%PY_EXE%" src\tk_app.py

if errorlevel 1 (
    echo.
    echo [ERROR] Desktop app exited with an error.
    echo [FIX]   Check above output for details.
    pause
)
