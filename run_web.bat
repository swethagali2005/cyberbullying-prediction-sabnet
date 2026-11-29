@echo off
title Cyberbullying Prediction - Web Application
echo ====================================================================
echo  Cyberbullying Prediction Using Machine Learning
echo  SAB-Net Web Application v1.0.0
echo  URL: http://127.0.0.1:5000
echo ====================================================================
cd /d "%~dp0"

set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"

if not exist "%PY_EXE%" (
    echo [ERROR] Compatible Python environment not found.
    echo [FIX]   Run scripts\install.bat with Python 3.13 installed.
    pause
    exit /b 1
)

echo [OK] Using Python: "%PY_EXE%"
echo [OK] Checking model artifacts...

if not exist "artifacts\cyby24\model_meta.json" (
    echo [ERROR] Model artifacts missing in artifacts\cyby24\
    echo [FIX]   Ensure all .joblib files are present in artifacts\cyby24\
    pause
    exit /b 1
)

echo [OK] Model artifacts present.
echo Starting Flask server (browser will open at http://127.0.0.1:5000)...
echo.
"%PY_EXE%" src\app.py

if errorlevel 1 (
    echo.
    echo [ERROR] Flask server exited with an error.
    echo [FIX]   Check above output for details.
    pause
)
