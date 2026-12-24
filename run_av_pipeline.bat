@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call setup.bat
.venv\Scripts\python.exe pipeline.py --force
pause
