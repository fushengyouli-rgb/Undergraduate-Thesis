#!/bin/bash
# ========================================
# 本地开发模式启动脚本
# 无需Docker，直接运行Java和Python服务
# ========================================

set -e

echo "=========================================="
echo "  胎心监护系统 - 本地开发模式"
echo "=========================================="

# 检查Java
if ! command -v java &> /dev/null; then
    echo "错误: Java 未安装"
    exit 1
fi
echo "Java版本: $(java -version 2>&1 | head -1)"

# 检查Python
if ! command -v python3 &> /dev/null; then
    echo "错误: Python 未安装"
    exit 1
fi
echo "Python版本: $(python3 --version)"

# 启动MySQL和Redis (使用Docker作为依赖)
echo ""
echo "启动数据库依赖..."
docker start fhr-mysql 2>/dev/null || docker run -d --name fhr-mysql \
    -p 3306:3306 \
    -e MYSQL_ROOT_PASSWORD=root123 \
    -e MYSQL_DATABASE=fhr_detection \
    mysql:8.0

docker start fhr-redis 2>/dev/null || docker run -d --name fhr-redis \
    -p 6379:6379 \
    redis:7-alpine

# 启动Python服务
echo ""
echo "启动Python算法服务..."
cd python-algorithm
PYTHON_ALGO_PID=""
python3 app.py &
PYTHON_ALGO_PID=$!
cd ..

echo "Python服务 PID: $PYTHON_ALGO_PID"

# 等待Python服务启动
sleep 3

# 检查Python服务
for i in {1..10}; do
    if curl -s http://localhost:5000/health > /dev/null 2>&1; then
        echo "✓ Python算法服务已就绪"
        break
    fi
    sleep 1
done

# 启动Java服务
echo ""
echo "启动Java API服务..."
cd java-api
./mvnw spring-boot:run &
JAVA_PID=$!
cd ..

echo "Java服务 PID: $JAVA_PID"

# 等待Java服务启动
echo ""
echo "等待Java服务启动..."
for i in {1..60}; do
    if curl -s http://localhost:8080/api/ping > /dev/null 2>&1; then
        echo ""
        echo "=========================================="
        echo "  所有服务已就绪!"
        echo "=========================================="
        echo ""
        echo "  📊 可视化界面: http://localhost:8080/api/dashboard"
        echo "  📡 API端点:    http://localhost:8080/api/v1"
        echo "  🔬 算法服务:   http://localhost:5000"
        echo ""
        echo "  按 Ctrl+C 停止所有服务"
        echo "=========================================="
        
        # 保持运行
        wait $JAVA_PID
        exit 0
    fi
    sleep 1
    echo -n "."
done

echo ""
echo "错误: Java服务启动超时"
echo "请检查日志: cd java-api && ./mvnw spring-boot:run"