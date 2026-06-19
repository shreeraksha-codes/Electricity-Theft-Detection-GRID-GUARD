@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Run: python -m venv .venv
  pause
  exit /b 1
)
echo Starting Grid Guard at http://127.0.0.1:5000
".venv\Scripts\python.exe" run.py
pause

