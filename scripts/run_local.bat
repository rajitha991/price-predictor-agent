@echo off
REM Run the agent once on Windows. Keys come from .env in the project folder.
REM Scheduled behaviour by default. For an ad-hoc run now, first run:  set RUN_MODE=adhoc
cd /d "%~dp0.."
if not exist .venv (
  py -m venv .venv
  .venv\Scripts\pip install -r requirements.txt
)
if not exist data mkdir data
.venv\Scripts\python -m agent >> data\run.log 2>&1
