"""
全局配置模块。

为什么存在:
    ScholarSpace 需要连接 PostgreSQL / Redis / Qdrant / MinIO / LLM API 等多种外部依赖。
    把所有连接信息和服务参数集中到 Settings 类，避免散落在各业务模块，
    也便于本地开发、Docker、测试三套环境通过环境变量切换配置。

谁写入:
    - 由 pydantic-settings 在应用启动时根据环境变量写入。
    - 开发者可以在项目根目录通过 .env 文件覆盖默认值。

谁读取:
    - core/database.py 读取数据库连接串。
    - main.py 启动时读取应用元信息。
    - 后续 RAG / Search / Knowledge 层会读取各中间件连接信息。
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    应用全局配置。

    设计原则:
        1. 所有字段均提供默认值，保证本地开箱即用。
        2. 敏感字段（密码、API Key）通过 .env 覆盖，不硬编码。
        3. 服务名 / 端口与 docker-compose.yml 对齐，方便容器内互通。
    """

    # ===== 应用基本配置 =====
    # 应用名称，用于日志和健康检查输出
    APP_NAME: str = "ScholarSpace"
    # 运行环境，影响日志详细度和是否开启调试模式
    ENV: Literal["dev", "test", "prod"] = "dev"
    # 是否开启调试模式，DEBUG 模式下 FastAPI 会返回详细错误堆栈
    DEBUG: bool = True
    # API 服务监听端口，Docker 内部与 host 端口保持一致
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # ===== PostgreSQL 配置 =====
    # 数据库连接串，主机名 postgres 与 docker-compose 服务名对齐
    # 在容器内通过此连接串访问 Postgres，本地开发可改为 localhost
    DATABASE_URL: str = "postgresql+psycopg://scholar:scholar@localhost:5432/scholar_space"
    # 连接池大小，控制同时打开的数据库连接数
    DB_POOL_SIZE: int = 10
    # 连接池超过 pool_size 后允许的临时溢出连接数
    DB_MAX_OVERFLOW: int = 20
    # 连接池中连接被回收前的最大存活秒数，避免长连接泄漏
    DB_POOL_RECYCLE: int = 3600

    # ===== Redis 配置 =====
    # Redis 连接串，用于缓存搜索结果、Session、限流
    REDIS_URL: str = "redis://localhost:6379/0"

    # ===== Qdrant 配置 =====
    # Qdrant 向量库地址，存储论文 chunk 的 embedding
    QDRANT_URL: str = "http://localhost:6333"
    # 论文 chunk 集合名，Section-aware RAG 检索使用
    QDRANT_COLLECTION: str = "paper_chunks"

    # ===== MinIO 配置 =====
    # MinIO 端点，用于存储原始 PDF 和解析产物
    MINIO_ENDPOINT: str = "localhost:9000"
    MINIO_ACCESS_KEY: str = "minio"
    MINIO_SECRET_KEY: str = "minio123"
    # PDF 原文件 bucket 名
    MINIO_BUCKET_PDF: str = "scholar-pdfs"
    # 本地 PDF 存储目录（骨架阶段：MinIO 不可用时降级到本地文件系统）
    # 入库流程下载的 PDF 先落本地，paper_asset.storage_path 记录绝对路径。
    PDF_LOCAL_DIR: str = "./storage/pdfs"

    # ===== LLM 配置 =====
    # LLM Provider 类型：deepseek（国内默认）/ openai / local
    LLM_PROVIDER: Literal["deepseek", "openai", "local"] = "deepseek"
    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = "https://api.deepseek.com/v1"
    LLM_MODEL: str = "deepseek-chat"

    # ===== Embedding 配置 =====
    # 在线 Embedding API（硅基流动 SiliconFlow 提供 BGE-M3）
    EMBEDDING_API_KEY: str = ""
    EMBEDDING_BASE_URL: str = "https://api.siliconflow.cn/v1"
    EMBEDDING_MODEL: str = "BAAI/bge-m3"

    # ===== Langfuse 可观测性 =====
    # Langfuse 公钥。留空 → LLMTracer 降级到 print，不影响主流程。
    LANGFUSE_PUBLIC_KEY: str = ""
    # Langfuse 私钥。留空 → 降级到 print。
    LANGFUSE_SECRET_KEY: str = ""
    # Langfuse 服务地址，默认官方 Cloud；自托管填自部署地址。
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    # ===== 认证密钥 =====
    # JWT 签名密钥，生产环境必须通过 .env 覆盖为强随机值。
    JWT_SECRET: str = "scholar-space-dev-secret-change-in-production"
    # Access Token 有效期（小时）
    ACCESS_TOKEN_EXPIRE_HOURS: int = 2
    # Refresh Token 有效期（天）
    REFRESH_TOKEN_EXPIRE_DAYS: int = 30

    # ===== 开发模式认证绕过 =====
    # true 时：若请求未携带 Authorization Bearer Token，
    #   自动以 X-Dev-User-Id（或缺省为 dev@scholar.ai 用户）登录。
    # 生产环境必须为 false（默认 false，.env 显式打开）。
    DEV_BYPASS_AUTH: bool = False

    # ===== 业务参数 =====
    # 单次搜索默认返回候选论文数量
    SEARCH_DEFAULT_TOP_K: int = 20
    # Abstract Judge 阶段保留的论文数量
    JUDGE_TOP_K: int = 10
    # Evidence Retrieval 阶段每个候选论文取回的 chunk 数量
    EVIDENCE_CHUNK_TOP_K: int = 5

    # ===== Semantic Scholar API Key（多 Key 轮换，逗号分隔） =====
    # 留空时无 Key 调用（降级为匿名配额）。多个 Key 逗号分隔实现轮换。
    S2_API_KEYS: str = ""

    # pydantic-settings 配置：允许从 .env 读取环境变量
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """
    获取全局 Settings 单例。

    为什么用 lru_cache:
        配置对象在应用生命周期内不变，重复构造会重复读 .env 文件，
        使用单例缓存避免无谓开销。

    调用位置:
        core/database.py、main.py 以及后续 Service 启动时。
    """
    return Settings()


# 模块级单例，便于直接 from app.core.config import settings
settings = get_settings()
