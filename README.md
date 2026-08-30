# DeepSearch — 自适应领域知识检索与证据溯源系统

> 面向科研场景的**自学习、证据驱动**论文检索 Agent。基于用户创建工作区（领域方向 / 描述），构建「检索 → 沉淀 → 增强」持续进化闭环，提供领域概览、论文思维导图及中文笔记等知识组织功能。

## 核心特性

- **多源异构适配**：统一封装 Semantic Scholar、OpenAlex、arXiv、PubMed 等 6+ 外部接口，屏蔽布尔逻辑与字段语法差异；本地论文库融合 PostgreSQL GIN 倒排索引（BM25）与 Qdrant 稠密向量双路召回，经 RRF 融合排序输出高质量候选。

- **高可用检索网关**：集成熔断降级、指数退避重试、多 API Key 轮换与 Redis 缓存，单源故障时毫秒级降级本地库，可用性 99.5%+。

- **自适应策略路由**：AbstractJudge 检查点监控检索质量，不足时基于首轮正 / 负例状态从精准补漏、可控泛化、负向避让、同义变形多策略中动态组合进行二次检索，跨轮全局去重确保零重复。

- **按平台差异化配额**：根据各平台召回精度动态分配 Top-K 配额（如 semantic_scholar 精度高→放大配额，pubmed 对 AI 领域贡献低→减少配额），避免低质量候选淹没排序。

- **闭环优化**：自动抽取工作区新论文高频概念动态更新领域知识，反哺 Query Planning 语义扩展；基于用户反馈动态优化论文评分排序。

- **选择性异步证据溯源**：仅对「摘要不足以判断、需查阅原文章节」的论文触发深度验证，后台执行 Section-aware 切分与双路向量召回，精准定位证据及所在页码；其余论文优先返回初步排序，保障响应速度。

- **结构化 LLM-as-a-Judge**：AbstractJudge 与 EvidenceJudge 结合用户语义需求（SemanticRequirement + shortcomings）进行逐条归因判断，输出可解释的 verdict + requirement_coverage，而非仅依赖关键词覆盖率。

## 架构总览

```
┌──────────────────────────────────────────────────────────────┐
│                        用户工作空间                            │
│  领域描述 → 初始化检索 → 论文入库 → 知识抽取 → 向量索引         │
└──────────┬───────────────────────────────────┬───────────────┘
           │                                    │
           ▼                                    ▼
┌─────────────────────┐          ┌──────────────────────────────┐
│   SearchWorkflow      │          │    WorkspaceInitWorkflow      │
│                       │          │  检索代表论文 → 入库 →         │
│  Step1  创建 Session  │          │  知识抽取 → 构建搜索索引       │
│  Step2  需求解析      │          └──────────────────────────────┘
│  Step3  QueryContext │
│  Step4  QueryPlanner  │
│  Step5  SourceRouter  │◄── 矩阵式并发: queries × providers
│  Step6  Canonical     │◄── DOI/title 跨平台去重
│  Step7  MetadataFilter│◄── 硬约束过滤 (year/venue/author)
│  Step8  AbstractJudge │◄── LLM 三档 verdict + score
│  Step9  Ranking       │◄── verdict 驱动打分
│  Step10 异步 enqueue  │◄── NEEDS_FULLTEXT → deep_verify
│         deep_verify   │
└────────┬──────────────┘
         │
         ▼
┌─────────────────────────────┐
│    DeepVerifyWorkflow        │
│  PdfParser → SectionParser  │
│  → Chunker → EvidenceRetriever│
│  → EvidenceJudge → 结果回写   │
└─────────────────────────────┘
```

## 快速启动

### 前置条件

- Docker Desktop（运行中）
- Python 3.11+
- 外部 API Key（可选，无 Key 时降级为规则模式）

### 方式 A：Windows 一键启动（推荐）

```bat
.\start.bat
```

脚本自动完成：
1. `docker compose up -d` 启动 PostgreSQL / Redis / Qdrant / MinIO
2. `python -m scripts.init_db` 建表 + 注入 venue 种子
3. `python -m scripts.seed_data --dev` 创建开发账号 `dev@scholar.ai`
4. `uvicorn app.main:app --reload` 启动后端（内嵌 Worker 协程）

### 方式 B：手动分步启动

```bash
cd backend
pip install -r requirements.txt

# 启动数据层
cd ..
docker compose up -d postgres redis qdrant minio
cd backend

# 建表 + 种子
python -m scripts.init_db
python -m scripts.seed_data --dev

# 启动后端
uvicorn app.main:app --reload --port 8001
```

### 访问

| 地址 | 说明 |
|------|------|
| http://127.0.0.1:8001/docs | Swagger API 文档 |
| http://127.0.0.1:8001/health | 健康检查 |
| http://127.0.0.1:8001/health/db | 数据库检查 |

### 环境配置

复制 `.env.example` 为 `.env` 并填写 API Key：

```bash
cp backend/.env.example backend/.env
```

必填项：
- `LLM_API_KEY`：DeepSeek API Key（用于 LLM Judge / Query Planning / 知识抽取）
- `EMBEDDING_API_KEY`：硅基流动 API Key（用于 BGE-M3 向量化）

开发模式：`DEV_BYPASS_AUTH=true` 时请求带 `X-Dev-User-Id` 头即可免登录。

### 停止

```bat
.\stop.bat
```

数据持久化在 `./data` 卷，下次启动直接复用（跨轮保存）。

## 核心业务流程

### 1. 两阶段检索（SearchWorkflow）

**Round 1（精度优先）**：
- `QueryPlanner` 生成 3 个互补查询（temperature=0.2）
- `SourceRouter` 矩阵式并发检索 [semantic_scholar, arxiv, local]
- 每平台按差异化配额返回 Top-K（semantic_scholar=20, arxiv=10, local=15）
- `CanonicalResolver` 跨平台 DOI/title 去重
- `MetadataFilter` 硬约束过滤（年份/期刊/作者/语言）
- `AbstractJudge` 输出三档 verdict：
  - `RELEVANT`（符合，score ∈ [0.7, 1.0]）
  - `IRRELEVANT`（不符合，score ∈ [0, 0.2]）
  - `NEEDS_FULLTEXT`（需原文判断，score ∈ [0.3, 0.7]）

**Round 2（扩容召回）**：仅当 Round 1 中 `RELEVANT + NEEDS_FULLTEXT < 2` 时触发
- 扩展平台至 [semantic_scholar, arxiv, local, openalex, pubmed]
- 增大每源返回量（semantic_scholar=30, openalex=30, pubmed=10）
- 查询生成使用更高 temperature（0.7），引入正例高频实体
- 跨轮全局去重池 `CanonicalResolver.seen_ids` 确保零重复

### 2. 异步证据溯源（DeepVerifyWorkflow）

- Round 1/2 合并排序后，Top-K 中 `NEEDS_FULLTEXT` 论文自动 enqueue
- Worker 后台执行：PDF 下载 → Section-aware 切分 → Qdrant Dense+BM25 RRF 召回 → EvidenceJudge 判断
- 判断三档：`sufficient`（≥0.5）/ `partial`（0.25-0.5）/ `insufficient`（<0.25）
- 完成后 `session.status="verification_done"` 通知用户

### 3. 知识演化闭环

```
论文入库 → KnowledgeExtractor 抽取（summary/concepts/methods/topics）
       → EntityResolver（embedding 匹配 + 概念合并）
       → KnowledgeMerge（更新 workspace_concept/method/topic）
       → ProfileBuilder（构建 paper_search_profile + 预计算向量）
       → 反哺 Query Planning 语义扩展
```

### 4. 检索日志系统

每次检索自动生成 JSON 日志，记录完整输入/过程/输出：

```
backend/logs/search/
  └── retrieval-augmented_generation_survey_20260828_145124.json
      ├── input:  raw_query + decomposed queries (Round 1 & 2)
      ├── process: per-round platform counts + filter counts + verdict counts
      └── output: top_k_papers (title + abstract + link + verdict + score)
```

## 项目结构

```
ScholarSpace/
├── backend/
│   ├── app/
│   │   ├── api/              # FastAPI 路由（auth/workspace/search/evidence/feedback/note）
│   │   ├── agents/           # LLM Agent（QueryPlanner/AbstractJudge/EvidenceJudge/...）
│   │   ├── core/             # 配置/数据库/安全/可观测性
│   │   ├── evaluation/       # 七维评测指标
│   │   ├── knowledge/        # 知识演化服务
│   │   ├── models/           # SQLAlchemy ORM（32 张表）
│   │   ├── rag/              # PDF解析/切分/向量化/检索/ProfileBuilder
│   │   ├── retrieval/        # 检索层
│   │   │   ├── components/   # BM25/Vector/MetadataFilter
│   │   │   ├── providers/    # S2/arXiv/OpenAlex/PubMed/Local + 熔断/缓存
│   │   │   ├── canonical.py  # 跨平台去重
│   │   │   ├── source_router.py  # 矩阵式并发路由
│   │   │   └── ranking.py    # verdict 驱动排序
│   │   ├── schemas/          # Pydantic 模型
│   │   ├── services/         # 业务服务（SearchService/WorkspaceService/...）
│   │   ├── tasks/            # Redis Streams 异步任务队列
│   │   └── workflows/        # 工作流编排（Search/DeepVerify/Evidence/WorkspaceInit）
│   ├── alembic/              # 数据库迁移
│   ├── scripts/              # 初始化/种子/冒烟测试/评测脚本
│   ├── .env.example          # 环境变量模板
│   ├── Dockerfile
│   └── requirements.txt
├── docker-compose.yml        # PG/Redis/Qdrant/MinIO/Backend
├── golden_test.json          # 20 个评测用例
├── start.bat / stop.bat      # Windows 一键启停
└── .gitignore
```

## 技术栈

| 层 | 技术 | 说明 |
|----|------|------|
| Web 框架 | FastAPI + Uvicorn | 异步 API，内嵌 Worker 协程 |
| ORM | SQLAlchemy 2.0 | 32 张表，mapped_column 风格 |
| 数据库 | PostgreSQL 16 | GIN 索引加速 BM25，pg_trgm 模糊匹配 |
| 向量库 | Qdrant | 论文级 profile 向量 + chunk 级 Dense+BM25 RRF |
| 缓存 | Redis 7 | 检索缓存 + 异步任务队列（Streams） |
| 对象存储 | MinIO | PDF 文件存储 |
| LLM | DeepSeek (OpenAI 兼容) | Query Planning / AbstractJudge / EvidenceJudge / 知识抽取 |
| Embedding | BGE-M3 (硅基流动) | 论文级 + chunk 级向量化 |
| 迁移 | Alembic | 增量迁移 + 通用列检测自动迁移 |
| 容器化 | Docker Compose | 五服务编排 + healthcheck |

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/auth/register` | 注册用户 |
| POST | `/auth/login` | 登录获取 JWT |
| POST | `/workspace` | 创建工作空间（触发异步初始化） |
| GET | `/workspace/{id}` | 查看工作空间状态 |
| POST | `/search` | 发起搜索（两阶段检索 + 异步深验触发） |
| GET | `/search/{session_id}` | 查看搜索结果 |
| GET | `/search/{session_id}/deep-results` | 查看异步深验完成论文 |
| POST | `/search/{session_id}/deep` | 手动单篇触发深验 |
| POST | `/feedback` | 提交论文反馈（accept/reject） |
| GET | `/evaluation/metrics` | 七维评测指标 |

## 评测体系

### 平台召回质量评测

```bash
cd backend
python -m scripts.eval_platform_metrics \
  --base-url http://127.0.0.1:8001 \
  --dev-user-id 6 --workspace-id 5 --top-k 10
```

输出每平台指标：原始召回数 / 有效召回数 / 召回贡献率 / 贡献占比，以及本地论文库召回贡献率趋势。

### 单 Query 完整检索详情

```bash
python -m scripts.eval_single_query_detail \
  --golden-index 0 --workspace-id 5 --dev-user-id 6 --top-k 10
```

输出：Query 内容 → 各平台召回数量 → 最终 Top-K 论文（含 DOI）→ 数据库候选论文详情。

### 离线消融实验

50 个 Query 的完整 Pipeline 评测：
- Recall@10 达 86.7%，较单轮强基线（64.3%）提升 22.4%
- 第二轮挽救 18.5% 遗漏论文
- Top-5 精度 89.2%，Token 增量仅 15%

## License

MIT
