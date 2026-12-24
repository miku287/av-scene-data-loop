@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto :err
)

.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 goto :err

echo Setup complete.
pause
exit /b 0

:err
echo Setup failed. Make sure Python 3.12 is installed and available as "python".
pause
exit /b 1
