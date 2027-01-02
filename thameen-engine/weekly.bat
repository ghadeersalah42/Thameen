@echo off
rem Weekly retraining (scheduled task "Thameen Weekly Retrain", Fridays 21:00). Keeps the model in use unless the new one is not weaker.
cd /d "%~dp0"
set PYTHONPATH=src
set PYTHONUTF8=1
..\thameen-data\.venv\Scripts\python.exe -W ignore -m thameen_engine.weekly
