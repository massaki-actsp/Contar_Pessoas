@echo off
cd /d "%~dp0"
set "PYTHON_EDITOR=python"
if exist ".venv\Scripts\python.exe" set "PYTHON_EDITOR=.venv\Scripts\python.exe"
if exist "VisaoComp\Scripts\python.exe" set "PYTHON_EDITOR=VisaoComp\Scripts\python.exe"
"%PYTHON_EDITOR%" editor_pallet.py
if errorlevel 1 pause
