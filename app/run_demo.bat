@echo off
rem Starts the demo app on this computer only. Close this window to stop it.
cd /d "%~dp0.."
if not defined DATA_ROOT set "DATA_ROOT=%CD%\mvtec_ad_2\mvtec_ad_2"
start "" cmd /c "timeout /t 25 >nul & start http://127.0.0.1:7860"
app\.venv\Scripts\python.exe -W ignore app\demo.py
pause
