@echo off
echo ================================================
echo   AI Face Recognition System — Backend Launcher
echo ================================================
echo.

cd /d "%~dp0"

echo [1/3] Detecting Python executable...

REM Try common Python paths
set PYTHON_EXE=

if exist "C:\Python312\python.exe"   set PYTHON_EXE=C:\Python312\python.exe
if exist "C:\Python311\python.exe"   set PYTHON_EXE=C:\Python311\python.exe
if exist "C:\Python310\python.exe"   set PYTHON_EXE=C:\Python310\python.exe
if exist "C:\Python39\python.exe"    set PYTHON_EXE=C:\Python39\python.exe
if exist "C:\Python38\python.exe"    set PYTHON_EXE=C:\Python38\python.exe

if "%PYTHON_EXE%"=="" (
  echo [ERROR] Could not auto-detect Python installation.
  echo.
  echo Please install Python 3.9-3.12 from https://python.org
  echo Then run this script again.
  echo.
  pause
  exit /b 1
)

echo [OK] Using: %PYTHON_EXE%
%PYTHON_EXE% --version
echo.

echo [2/3] Installing dependencies...
%PYTHON_EXE% -m pip install -r requirements.txt --quiet
echo.

echo [3/3] Starting FastAPI server on port 8000...
echo       API Docs: http://localhost:8000/docs
echo.
%PYTHON_EXE% -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload

pause
