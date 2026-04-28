@echo off
REM ========================================
REM 胎心监护系统 - Windows快速启动脚本
REM ========================================

setlocal enabledelayedexpansion

echo ==========================================
echo   胎心监护异常检测系统 - 快速启动
echo ==========================================

REM 检查Docker
docker info >nul 2>&1
if errorlevel 1 (
    echo 错误: Docker 未安装或未运行
    echo 请访问 https://docs.docker.com/get-docker/ 安装 Docker
    exit /b 1
)
echo [OK] Docker 环境检查通过

REM 检查模型文件
if exist "python-algorithm\data\processed\best_light_cnn_gru.pt" (
    echo [OK] 模型文件存在
) else (
    echo [警告] 模型文件不存在，将使用占位推理
)

REM 启动服务
echo.
echo 正在启动服务...
docker-compose up -d

echo 等待服务启动...
timeout /t 10 /nobreak >nul

REM 检查服务状态
docker ps | findstr "fhr-java-api" >nul
if errorlevel 1 (
    echo [错误] Java API 启动失败
    docker-compose logs java-api
    exit /b 1
)
echo [OK] Java API 已就绪 (http://localhost:8080)

docker ps | findstr "fhr-python-algo" >nul
if errorlevel 1 (
    echo [警告] Python 算法服务启动失败
    docker-compose logs python-algo
) else (
    echo [OK] Python 算法服务已就绪 (http://localhost:5000)
)

echo.
echo ==========================================
echo   服务已启动!
echo ==========================================
echo.
echo   可视化界面:   http://localhost:8080/api/dashboard
echo   API端点:      http://localhost:8080/api/v1
echo   算法服务:     http://localhost:5000
echo.
echo   停止服务:     docker-compose down
echo   查看日志:     docker-compose logs -f
echo.

endlocal