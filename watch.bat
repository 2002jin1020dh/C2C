@echo off
REM Follow the live training/eval log. Ctrl+C to stop.
REM   watch.bat                      - newest log in logs\
REM   watch.bat logs\train_lora.log  - a specific file
chcp 65001 > nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0watch.ps1" %*
