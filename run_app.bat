@echo off
rem Double-click to start the website. The first run installs the packages.
cd /d "%~dp0"
title Blood Group Recognition System
if not exist "app\app.py" (
  echo Extract the whole zip first, then run this file from the extracted folder.
  pause
  exit /b 1
)
set "PY=.venv\Scripts\python.exe"
set "CLEAR="
if not exist "%PY%" goto shared
rem A .venv copied from another computer points to a Python that is not here, so test it.
"%PY%" -c "pass" >nul 2>nul
if errorlevel 1 (
  set "CLEAR=--clear"
  goto install
)
if exist ".venv\ready.txt" goto start
goto install
:shared
if not exist "..\.venv\Scripts\streamlit.exe" goto install
"..\.venv\Scripts\python.exe" -c "pass" >nul 2>nul
if errorlevel 1 goto install
set "PY=..\.venv\Scripts\python.exe"
goto start
:install
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
if errorlevel 1 (
  echo Python 3.10 or newer was not found. Install it from python.org, tick "Add python.exe to PATH", then run this file again.
  pause
  exit /b 1
)
if defined CLEAR echo The .venv folder came from another computer. It will be rebuilt for this one.
echo First run: installing packages. This needs internet and can take several minutes.
python -m venv %CLEAR% --system-site-packages .venv || goto failed
"%PY%" -m pip install -r requirements.txt || goto failed
echo ok> ".venv\ready.txt"
:start
echo Starting the website. Keep this window open; close it to stop.
"%PY%" -m streamlit run app/app.py %*
if errorlevel 1 pause
exit /b
:failed
echo Installation failed. Check the internet connection and run this file again.
echo If the error mentions a missing file or a long path, move this folder to C:\ and run it from there.
pause
exit /b 1
