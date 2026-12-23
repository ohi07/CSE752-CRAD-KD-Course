@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe verify.py results/full
if errorlevel 1 echo Full run is incomplete or failed validation.
pause
