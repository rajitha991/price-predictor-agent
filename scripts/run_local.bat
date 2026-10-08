@echo off
REM Run the agent once on Windows. Keys come from .env in the project folder.
REM To test at any time, first run:  set FORCE_RUN=1
cd /d "%~dp0.."
if not exist .venv (
  py -m venv .venv
  .venv\Scripts\pip install -r requirements.txt
)
if not exist data mkdir data
.venv\Scripts\python -m agent >> data\run.log 2>&1
