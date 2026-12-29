@echo off
setlocal
chcp 65001 >nul
if "%~1"=="" echo 选择 1 安装双模型，2 只装 Nanbeige V4，3 只装 Qwen3.5-9B，4 只装检索环境。
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0deploy\install.ps1" %*
if errorlevel 1 (
 echo Installation did not complete. Run Setup.cmd again to resume.
 if "%~1"=="" pause
 exit /b 1
)
if "%~1"=="" pause
