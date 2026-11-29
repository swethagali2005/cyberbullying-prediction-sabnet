@echo off
setlocal
cd /d "%~dp0.."

set "BASE_PY=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not exist "%BASE_PY%" set "BASE_PY=py -3.13"

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python 3.13 virtual environment...
    if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
        "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" -m venv --system-site-packages .venv
    ) else (
        py -3.13 -m venv .venv 2>nul || py -m venv .venv
    )
    if errorlevel 1 (
        echo Could not create the virtual environment. Install Python 3.13 from python.org.
        pause
        exit /b 1
    )
)

echo Installing/verifying required packages...
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed.
    pause
    exit /b 1
)

echo Installation complete.
pause
