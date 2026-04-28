#!/bin/bash
# ========================================
# 胎心监护系统 - 快速启动脚本
# 适用于便携设备开发测试
# ========================================

set -e

echo "=========================================="
echo "  胎心监护异常检测系统 - 快速启动"
echo "=========================================="

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 检查Docker是否安装
check_docker() {
    if ! command -v docker &> /dev/null; then
        echo -e "${RED}错误: Docker 未安装${NC}"
        echo "请访问 https://docs.docker.com/get-docker/ 安装 Docker"
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        echo -e "${RED}错误: Docker Compose 未安装${NC}"
        exit 1
    fi
    
    if ! docker info &> /dev/null; then
        echo -e "${RED}错误: Docker 未运行${NC}"
        exit 1
    fi
    
    echo -e "${GREEN}✓ Docker 环境检查通过${NC}"
}

# 检查模型文件
check_model() {
    MODEL_PATH="./python-algorithm/data/processed/best_light_cnn_gru.pt"
    if [ -f "$MODEL_PATH" ]; then
        echo -e "${GREEN}✓ 模型文件存在${NC}"
    else
        echo -e "${YELLOW}⚠ 模型文件不存在，将使用占位推理${NC}"
        echo "  如需完整功能，请运行: python python-algorithm/scripts/train_light_cnn_gru.py"
    fi
}

# 启动服务
start_services() {
    echo ""
    echo -e "${YELLOW}正在启动服务...${NC}"
    docker-compose up -d
    
    echo ""
    echo "等待服务启动..."
    sleep 5
    
    # 检查Java API
    for i in {1..30}; do
        if curl -s http://localhost:8080/api/ping > /dev/null 2>&1; then
            echo -e "${GREEN}✓ Java API 已就绪 (http://localhost:8080)${NC}"
            break
        fi
        sleep 1
    done
    
    # 检查Python服务
    for i in {1..20}; do
        if curl -s http://localhost:5000/health > /dev/null 2>&1; then
            echo -e "${GREEN}✓ Python 算法服务已就绪 (http://localhost:5000)${NC}"
            break
        fi
        sleep 1
    done
}

# 显示访问信息
show_info() {
    echo ""
    echo "=========================================="
    echo "  服务已启动!"
    echo "=========================================="
    echo ""
    echo "  📊 可视化界面:   http://localhost:8080/api/dashboard"
    echo "  📡 API端点:      http://localhost:8080/api/v1"
    echo "  🔬 算法服务:     http://localhost:5000"
    echo ""
    echo "  数据库:          localhost:3306"
    echo "  Redis:          localhost:6379"
    echo ""
    echo "  文档:           http://localhost:8080/api/v1/model/info"
    echo ""
    echo "  停止服务:       docker-compose down"
    echo "  查看日志:       docker-compose logs -f"
    echo ""
}

# 停止服务
stop_services() {
    echo -e "${YELLOW}正在停止服务...${NC}"
    docker-compose down
    echo -e "${GREEN}✓ 服务已停止${NC}"
}

# 显示帮助
show_help() {
    echo "用法: ./start.sh [命令]"
    echo ""
    echo "命令:"
    echo "  start     启动所有服务 (默认)"
    echo "  stop      停止所有服务"
    echo "  restart   重启所有服务"
    echo "  logs      查看日志"
    echo "  status    查看服务状态"
    echo "  help      显示帮助"
}

# 主逻辑
case "${1:-start}" in
    start)
        check_docker
        check_model
        start_services
        show_info
        ;;
    stop)
        stop_services
        ;;
    restart)
        stop_services
        start_services
        show_info
        ;;
    logs)
        docker-compose logs -f
        ;;
    status)
        docker-compose ps
        ;;
    help)
        show_help
        ;;
    *)
        echo -e "${RED}未知命令: $1${NC}"
        show_help
        exit 1
        ;;
esac