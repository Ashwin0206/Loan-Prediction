@echo off
set "ROOT=%~dp0"
if not exist "%ROOT%backend\.venv\Scripts\python.exe" (
  echo Creating backend virtual environment...
  python -m venv "%ROOT%backend\.venv"
)
if not exist "%ROOT%frontend\node_modules" (
  echo Install frontend packages first: cd frontend ^&^& npm install
)
start "LoanLens API" cmd /k "cd /d "%ROOT%backend" ^&^& .venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"
start "LoanLens UI" cmd /k "cd /d "%ROOT%frontend" ^&^& npm.cmd run dev"
echo API: http://localhost:8000/docs
echo UI:  http://localhost:5173
