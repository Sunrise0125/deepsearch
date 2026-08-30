# ScholarSpace 后端 Dockerfile。
#
# 设计要点:
#   1. 基础镜像 python:3.11-slim，体积小且兼容性好。
#   2. 依赖单独成层，代码变更不重复安装依赖。
#   3. 非 root 用户运行，符合安全基线。
#   4. 暴露 8000 端口，启动 uvicorn。

FROM python:3.11-slim

# 设置时区，让日志时间与本地一致
ENV TZ=Asia/Shanghai \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 安装系统依赖（psycopg3 需要 libpq，slim 镜像默认无）
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# 先拷贝依赖文件单独成层，加速增量构建
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 拷贝业务代码
COPY . .

# 创建非 root 用户运行应用
RUN useradd -m -u 1000 scholar && chown -R scholar:scholar /app
USER scholar

EXPOSE 8000

# 健康检查：定期探测根路径，容器编排据此判断存活
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health',timeout=3).status==200 else 1)"

# 启动命令：
#   --host 0.0.0.0  容器内监听全部网卡
#   --port 8000     与 EXPOSE 对齐
#   开发挂载代码时建议加 --reload，生产不加
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
