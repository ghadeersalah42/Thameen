@echo off
rem Weekly retraining: fit a new numbered version, then rewrite the accuracy report.
cd /d "%~dp0"
set PYTHONPATH=src
set PYTHONUTF8=1
set PY=..\thameen-data\.venv\Scripts\python.exe
"%PY%" -W ignore -m thameen_engine.train || exit /b 1
"%PY%" -W ignore -m thameen_engine.evaluate
