@echo off
title Cyberbullying Prediction Using Machine Learning
echo ====================================================================
echo  Starting Cyberbullying Prediction Using Machine Learning...
echo  URL: http://127.0.0.1:5000
echo ====================================================================
cd /d "%~dp0.."
set "PY_EXE=.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not exist "%PY_EXE%" (
	echo Virtual environment not found. Run scripts\install.bat first.
	pause
	exit /b 1
)
"%PY_EXE%" src\app.py
pause
