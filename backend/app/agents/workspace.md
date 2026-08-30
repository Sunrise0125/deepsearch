一、POST /workspace（创建工作空间 + 领域知识初始化）
入口: api/workspace.py → WorkspaceService.create() → 异步触发 WorkspaceInitWorkflow.run()

Step 0：创建 workspace 记录（同步）
workspace_service.py L33-81
写: workspace 表（status="initializing"）、workspace_member 表
触发: workspace_init_job(ws.id) 入队 → Worker 执行 Workflow

Step 1：读取 workspace
读: workspace 表（取 description 字段作为领域知识种子）


Step 2：生成初始检索 query —— mock，非 LLM
workspace_init.py L137-149 _generate_initial_queries()
逻辑: 把 description 原样拼成 3 条 query：
{desc} (semantic, weight=1.0)
{desc} survey (keyword, weight=0.7)
{desc} method (keyword, weight=0.5)
注释明确：后续替换为 LLM QueryPlanner

Step 3：调用 SearchService 检索代表论文
走完整的搜索流（见下文 POST /search），返回 Top-30 论文候选

Step 4：入库论文 _upsert_papers()
读: paper 表（按 DOI → title 查重）
写: paper INSERT（title/abstract/year/doi/citations）、paper_source_record INSERT（provider/provider_paper_id/raw_payload）

Step 5：抽取领域知识 —— mock，非 LLM，从论文标题分词
workspace_init.py L217-286 _extract_knowledge_mock()
领域关键字提取方式（这是你重点问的）：
取 Top-15 论文的 title
title.replace(":", " ").split() 按空格分词
过滤 len(word) > 4 的 token 作为候选 Concept
每篇取前 2 个，去重后写入
写:
workspace_concept（name/description/importance/first_seen_paper_id）
workspace_paper_relation（workspace_id/paper_id/relation_type="concept"/strength）
workspace_method（mock 一条 "Survey Method"）
workspace_topic（mock 一条 "Research Direction"）