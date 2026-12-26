@echo off
rem Same as run_daily.bat, but writes to the PostgreSQL database in Docker.
cd /d "%~dp0"
for /f "tokens=1,* delims==" %%a in (.env) do set %%a=%%b
set DATABASE_URL=postgresql+psycopg2://thameen:%POSTGRES_PASSWORD%@localhost:5432/thameen
set PYTHONPATH=src
.venv\Scripts\python -m thameen_data.pipeline
