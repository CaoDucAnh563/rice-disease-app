@echo off
cd /d "%~dp0"
python chay_app.py
if errorlevel 1 py chay_app.py
pause
