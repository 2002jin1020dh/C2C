@echo off
REM Chart2Code live demo server. Opens the browser once the model is loaded.
chcp 65001 > nul
set PYTHONUTF8=1
set USE_HUB_KERNELS=NO
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
cd /d %~dp0

set PY=C:\Users\Admin\miniconda3\envs\chart2code\python.exe
if not exist "%PY%" set PY=python

echo.
echo   Chart2Code live demo
echo   Loading the 4-bit model takes about 40 seconds. The browser opens by itself.
echo   Press Ctrl+C in this window to stop the server.
echo.

start "" /b cmd /c "timeout /t 45 /nobreak > nul && start http://127.0.0.1:7860"
"%PY%" serve.py --port 7860
