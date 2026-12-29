@echo off
cd /d "%~dp0.."
python -m dashboard.app
if errorlevel 1 pause
