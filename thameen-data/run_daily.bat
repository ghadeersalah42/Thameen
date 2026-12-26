@echo off
cd /d "%~dp0"
if exist .env for /f "tokens=1,* delims==" %%a in (.env) do set %%a=%%b
set PYTHONPATH=src
.venv\Scripts\python -m thameen_data.pipeline
