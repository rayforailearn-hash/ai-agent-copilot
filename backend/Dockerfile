FROM python:3.11-slim

WORKDIR /app

# 安装编译依赖（供 bcrypt / grpcio 等扩展使用）
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

COPY . .

RUN mkdir -p /app/logs /app/api_data

EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -f http://localhost:5001/health || exit 1

# 默认使用单 Worker 多线程模式（保留本地 TTLCache 一致性；多 Worker 部署请将 session 迁至 Redis）
CMD ["gunicorn", "--workers", "1", "--threads", "8", "--timeout", "180", "--bind", "0.0.0.0:5001", "app:app"]
