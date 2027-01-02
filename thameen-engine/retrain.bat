@echo off
rem Full retraining by hand: every model is replaced, without comparing. The weekly one that compares first is weekly.bat.
cd /d "%~dp0"
set PYTHONPATH=src
set PYTHONUTF8=1
set PY=..\thameen-data\.venv\Scripts\python.exe
"%PY%" -W ignore -m thameen_engine.train || exit /b 1
"%PY%" -W ignore -m thameen_engine.evaluate
