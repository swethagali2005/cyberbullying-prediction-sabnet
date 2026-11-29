@echo off
call "%~dp0install.bat"
if errorlevel 1 exit /b 1
call "%~dp0run_desktop.bat"
