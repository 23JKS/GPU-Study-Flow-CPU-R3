@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "repo=https://github.com/23JKS/GPU-Study-Flow-CPU-R3.git"
set "target=GPU-Study-Flow-CPU-R3"
echo ===== GPU Study Flow / Windows x64 =====
where git.exe >nul 2>nul
if errorlevel 1 (
 echo 请先安装 Git for Windows（包含 Git Credential Manager），再重新双击此文件。
 echo https://git-scm.com/download/win
 pause
 exit /b 1
)
if exist "Setup.cmd" if exist "tools\install.ps1" goto setup
if exist "%target%\.git" goto update
echo 正在获取私有仓库。若提示登录，请使用有权访问仓库的 GitHub 账号。
git clone "%repo%" "%target%"
if errorlevel 1 goto failed
cd /d "%target%"
goto setup
:update
cd /d "%target%"
for /f "delims=" %%i in ('git remote get-url origin') do set "remote=%%i"
if /i not "%remote%"=="%repo%" goto failed
git pull --ff-only
if errorlevel 1 goto failed
:setup
echo 当前工作台目录 "%CD%"
echo 选 1 安装两个模型，选 2 只装 Nanbeige V4，选 3 只装 Qwen3.5-9B。
call Setup.cmd
if errorlevel 1 exit /b 1
echo 安装完成。在工作台目录里双击 Start-CPU.cmd 离线启动。
explorer.exe "%CD%"
exit /b 0
:failed
echo 获取仓库失败。请确认 GitHub 登录、网络与目标文件夹。
pause
exit /b 1
