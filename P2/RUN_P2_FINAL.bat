@echo off
cd /d "%~dp0"
python -u run_p2.py
if errorlevel 1 pause
