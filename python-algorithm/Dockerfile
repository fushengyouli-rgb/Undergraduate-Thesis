# ========================================
# Python 算法服务 Dockerfile
# 轻量化设计，适合便携设备
# ========================================

# GPU版本（如果设备支持GPU）
# FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

# CPU轻量版本（推荐便携设备使用）
FROM python:3.11-slim

WORKDIR /app

# 安装系统依赖（仅CPU推断所需）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 设置环境变量
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=4

# 复制项目文件
COPY . /app/

# 安装Python依赖（预编译wheel避免构建）
RUN pip install --no-cache-dir \
    torch==2.1.0 \
    numpy==1.26.0 \
    scipy==1.11.4 \
    Flask==3.0.0 \
    gunicorn==21.2.0

# 复制模型文件（如果存在）
COPY data/processed/*.pt /app/data/processed/ 2>/dev/null || true

# 端口
EXPOSE 5000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:5000/health')" || exit 1

# 启动命令（生产环境用gunicorn）
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "app:app"]