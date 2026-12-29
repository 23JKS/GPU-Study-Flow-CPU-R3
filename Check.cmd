@echo off
setlocal
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
if not exist "python\python.exe" (
 echo Run Setup.cmd first.
 exit /b 1
)
"python\python.exe" -B -u tools\check.py
set "result=%errorlevel%"
if "%~1"=="" pause
exit /b %result%
