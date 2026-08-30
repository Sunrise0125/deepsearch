@echo off
REM ================================================================
REM ScholarSpace 一键启动脚本（Windows 开发模式）
REM
REM 执行步骤：
REM   1. docker compose 启动依赖服务（postgres / redis / qdrant / minio）
REM      等待各服务健康检查通过。
REM   2. 进入 backend 目录，建表 + 注入种子 venue 数据（幂等）。
REM   3. 注入开发用户 dev@scholar.ai / scholar123 与默认 Demo Workspace。
REM   4. 启动 uvicorn（--reload 开发热重载，内嵌 Worker 协程消费异步任务）。
REM
REM 使用方式：
REM   - 双击运行，或在项目根 cmd / PowerShell 中运行 .\start.bat
REM   - 停止：运行 .\stop.bat 或 Ctrl+C 后再运行 stop.bat 清理 docker
REM
REM 依赖：
REM   - Docker Desktop 已运行
REM   - backend/requirements.txt 依赖已安装（首次使用请先进入 backend 目录
REM     执行 `pip install -r requirements.txt`）
REM ================================================================

setlocal enabledelayedexpansion
set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"

echo ================================================================
echo [1/5] 启动 Docker 依赖服务（postgres / redis / qdrant / minio）
echo ================================================================
docker compose up -d postgres redis qdrant minio
if errorlevel 1 (
    echo [错误] docker compose up 失败，请确认 Docker Desktop 已运行。
    exit /b 1
)

echo.
echo ================================================================
echo [2/5] 等待依赖服务健康检查通过（最长 120s）
echo ================================================================
set /a MAX_WAIT=120
set /a WAITED=0
:WAIT_LOOP
set "ALL_OK=1"
for %%S in (postgres redis qdrant minio) do (
    for /f "usebackq delims=" %%H in (`docker compose ps --format "{{.Status}}" %%S 2^>nul`) do (
        echo %%H | findstr /i "healthy" >nul
        if errorlevel 1 (
            set "ALL_OK=0"
        )
    )
)
if %ALL_OK%==1 goto WAIT_DONE
set /a WAITED+=5
if %WAITED% GEQ %MAX_WAIT% (
    echo [警告] 等待超时，仍尝试继续（服务未完全就绪可能导致后续失败）。
    goto WAIT_DONE
)
echo   等待中... (%WAITED%s / %MAX_WAIT%s)
timeout /t 5 /nobreak >nul
goto WAIT_LOOP
:WAIT_DONE
echo   依赖服务就绪。

echo.
echo ================================================================
echo [3/5] 初始化数据库：建表 + 种子 venue 数据
echo ================================================================
cd /d "%PROJECT_ROOT%backend"
if exist "%PROJECT_ROOT%backend\.env" (
    echo   检测到 backend\.env，使用其中连接配置。
) else (
    echo   警告：未发现 backend\.env，将使用 settings 默认值（localhost:5434 等）。
)
python -m scripts.init_db
if errorlevel 1 (
    echo [错误] init_db 失败。
    cd /d "%PROJECT_ROOT%"
    exit /b 1
)

echo.
echo ================================================================
echo [4/5] 注入开发用户与默认工作空间（--dev）
echo ================================================================
python -m scripts.seed_data --dev
if errorlevel 1 (
    echo [错误] seed_data --dev 失败。
    cd /d "%PROJECT_ROOT%"
    exit /b 1
)

echo.
echo ================================================================
echo [5/5] 启动 FastAPI 后端（uvicorn --reload，内嵌 Worker）
echo   - API Docs:   http://127.0.0.1:8001/docs
echo   - 健康检查:    http://127.0.0.1:8001/health
echo   - DB 检查:     http://127.0.0.1:8001/health/db
echo   - 开发账号:    dev@scholar.ai / scholar123
echo   - 绕过鉴权:    .env 中 DEV_BYPASS_AUTH=true 时无需 JWT，默认以
echo                  dev@scholar.ai 登录（或设置 X-Dev-User-Id 头）。
echo   - 说明:        默认端口 8001，避免 8000 被常见应用占用。
echo   - 提示：按 Ctrl+C 停止后端，然后运行 stop.bat 停止 docker 服务。
echo ================================================================
cd /d "%PROJECT_ROOT%backend"
for /f "usebackq tokens=2,* skip=2" %%L in (`REG QUERY "HKCU\Environment" /v API_PORT 2^>nul`) do set "OVERRIDE_PORT=%%M"
if "%OVERRIDE_PORT%"=="" set "OVERRIDE_PORT=8001"
python -m uvicorn app.main:app --host 0.0.0.0 --port %OVERRIDE_PORT% --reload

cd /d "%PROJECT_ROOT%"
endlocal
