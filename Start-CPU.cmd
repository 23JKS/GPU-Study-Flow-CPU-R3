@echo off
setlocal
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "CUDA_VISIBLE_DEVICES=-1"
if not exist "python\python.exe" (
 echo Run Setup.cmd once to install the offline runtime and models.
 pause
 exit /b 1
)
"python\python.exe" -B -u "src\start.py" --port 17689 %*
if errorlevel 1 (
 pause
 exit /b 1
)
