@echo off
REM ================================================================
REM ScholarSpace 一键停止脚本（Windows）
REM
REM 行为：
REM   1. 停止本地 8000 端口占用的 uvicorn / python 进程（提示可选）。
REM   2. docker compose down 停止并移除所有 ScholarSpace 容器
REM      （保留挂载卷 ./data，下次启动数据不丢失）。
REM   3. 若希望彻底清理数据，手动删除 .\data 目录。
REM
REM 使用方式：
REM   - 在项目根 cmd / PowerShell 中运行 .\stop.bat
REM ================================================================

setlocal
set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"

echo ================================================================
echo [1/2] 查找并提示是否停止占用 8001 端口的进程
echo ================================================================
for /f "tokens=5" %%P in ('netstat -ano ^| findstr :8001 ^| findstr LISTENING') do (
    echo   检测到 PID %%P 占用 8001 端口。
    tasklist /FI "PID eq %%P" 2>nul | findstr /V "===="
    set /p "ANS=是否终止该进程？(y/N): "
    if /i "!ANS!"=="y" (
        taskkill /F /PID %%P
        echo   已终止 PID %%P。
    )
)

echo.
echo ================================================================
echo [2/2] docker compose down 停止所有容器（保留 ./data 卷）
echo ================================================================
docker compose down
echo   完成。下次可通过 start.bat 重新启动。
echo.
echo   提示：若希望彻底清理数据，请手动删除 .\data 目录。

endlocal
