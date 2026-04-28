@echo off
chcp 65001 > nul
echo ========================================
echo 胎心信号异常检测 - J2EE后端服务
echo ========================================
echo.
echo 启动顺序:
echo   1. 确保 Python Flask 服务在 127.0.0.1:5000 运行
echo   2. 启动 J2EE Spring Boot 服务 (默认端口8080)
echo.

echo [1/2] 检查 Python 服务...
curl -s http://127.0.0.1:5000/health > nul 2>&1
if %errorlevel% neq 0 (
    echo [警告] Python服务未启动！
    echo 请先运行: cd python-algorithm ^&^& python app.py
    echo.
)

echo [2/2] 启动 J2EE 服务...
echo.

cd /d "%~dp0"

echo 提示：首次运行需要下载依赖，请耐心等待...
echo.

mvn spring-boot:run

pause