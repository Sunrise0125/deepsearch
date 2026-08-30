个**面向科研领域的长期演化型 Evidence-based Retrieval Agent（证据驱动检索 Agent）**。

这个科研空间随着用户使用越来越懂这个研究方向，并且越来越准确地找到用户真正需要的论文



但真正高级的地方应该是：

> 用户每一次检索行为 → 产生结构化反馈 → 更新领域知识状态 → 影响下一次 Query Planning / Retrieval Strategy / Search Stopping。

也就是把 Workspace 从一个“文件夹”升级成：

> 一个持续学习的科研知识环境。
>
> 

下面我重新整理你的设计，重点优化：

1. Workspace Knowledge 怎么设计
2. 哪些地方适合学习
3. 什么存数据库，什么存向量库
4. Query 如何利用历史
5. Deep Search 如何判断继续搜索
6. 完整流程。

------

# ScholarSpace：领域自学习论文检索 Agent 设计

## 1. 产品定位

目标：

> 在一个限定科研方向 Workspace 内，通过持续积累用户行为、论文证据、领域结构知识，使系统越来越准确地找到用户真正需要的论文。

------

# 2. 总体架构

```
                    User
                     |
                     |
              Workspace Layer
                     |
       --------------------------------
       |                              |
Knowledge Memory                 Search Engine
       |                              |
       |                              |
领域知识沉淀                     Query Planner
论文关系                         Source Router
用户反馈                         Multi Search
历史Query                        Ranking
                                   |
                         ------------------answer
                         |
                  Fast Screening
                         |
                  Deep Evidence Verify
                         |
                  Evidence Judgment
                         |
                  Result + Feedback
                         |
                  Knowledge Update
```

------

# 3. Workspace设计（核心）

Workspace不是简单保存论文。

应该包含三个层级。

## 3.1 Workspace Profile（稳定知识）

创建工作空间时生成。

例如：

```
Workspace:

LLM Agent智能体研究

Description:描述
关注LLM Agent架构、规划、工具调用、记忆、多智能体协作。


Domain Knowledge:领域知识

Concept:概念
Agent
解释:
自主完成任务的LLM系统

Alias:别名
LLM Agent
AI Agent
Autonomous Agent


Method:

Planning:
- ReAct
- Tree of Thought
- Graph-based Planning

Memory: 记忆
- Episodic Memory
- Long-term Memory


Representative Papers:推荐论文

ReAct 2023
AutoGen 2023
...
```

用途：

不是直接塞prompt。

而是：

- query扩展
- query消歧
- 检索方向补充

------

## 3.2 Search Memory（检索经验）

这个是真正的“学习”。

保存：

```
SearchSession

id

用户问题:

"找Agent memory相关论文"


Query Plan:

q1:
LLM Agent memory survey

q2:
long term memory autonomous agent


Retrieval Result:

paper ids


User Feedback:

accepted:
paper1
paper2


Rejected:

paper3


Reason:

too general

not about LLM
```

作用：

下一次类似需求：

不是直接复用query。

而是：

LLM Planner看到：

过去类似需求：

```
用户通常关注:
memory architecture

排除:
robotics agent
traditional cognitive architecture
```

帮助生成更精准query。

------

## 3.3 Knowledge Graph（动态知识）

不要只生成一个summary。

应该拆成结构。

例如：

```
Concept Node

Agent Memory


关联:

Paper:
MemoryBank

Method:
Long-term memory


Evidence:

Section:
Method


Relation:

improves
↓


Agent Planning
```

形成：

```
Concept
 |
Method
 |
Paper
 |
Evidence
 |
User validation
```

这个才是未来生成综述、思维导图的基础。

------

# 4. 创建Workspace流程

用户输入：

```
名称:
LLM Agent

描述:
关注LLM Agent架构设计
```

流程：

## Step1 创建workspace

数据库：

workspace表：

```
workspace_id

name

description

created_time
```

------

## Step2 异步初始化领域知识

不要用ReAct。

这里是固定Workflow。

原因：

目标明确。

流程：

```
Domain Initialization Workflow


1.
生成领域关键词


2.
检索综述论文


3.
获取代表论文


4.
抽取:

概念
方法
研究方向


5.
生成Knowledge Snapshot 快照
```

保存：

```
workspace_knowledge


workspace_id


concepts JSON


methods JSON


representative_papers


version


updated_time
```

------

# 5. 用户论文搜索流程

## 总流程

```
用户需求

↓

Intent Understanding

↓

Query Planning

↓

Multi-source Retrieval

↓

Candidate Merge

↓

Metadata Filter

↓

Abstract Screening

↓

Ranking

↓

Evidence Verification(可选)

↓

Final Result

↓

Feedback Collection

↓

Knowledge Update
```

------

# 6. Query Planning设计（重点）

你问：

历史query、领域摘要给不给LLM？

答案：

不要全部给。

应该：

Context Selection。

输入：

```
User Query

+
Workspace Knowledge Retrieval

+
Similar Search Memory
```

不是：

整个workspace。

------

流程：

## Step1 Query Intent Planner

LLM输出：

```
SearchIntent:


topic:

LLM Agent Memory


constraints:

year>2024

open source=true


need_fulltext_verify:

true


required_evidence:

"must mention released code"
```

------

## Step2 Query Expansion

结合：

1. 当前需求
2. Workspace概念

例如：

用户：

Agent memory

Workspace:

已有：

```
episodic memory
long-term memory
memory augmented generation
```

生成：

```
q1:
LLM Agent long term memory


q2:
memory augmented autonomous agents


q3:
episodic memory architecture for LLM agents
```

------

## Step3 Similar Search Memory辅助

检索：

过去相似query。

但是不是复制。

作用：

提供：

- 排除词
- 常用表达
- 高质量论文

------

# 7. 多源检索

Provider:

```
Semantic Scholar

OpenAlex

arXiv

PubMed

Crossref

Local DB
```

并行。

统一格式：

Canonical Paper:

```
paper_id

doi

title

authors

year

venue

abstract

source

pdf_url
```

去重：

DOI优先。

没有DOI：

title embedding similarity。

------

# 8. Fast Screening

目标：

快速筛掉80%。

## Metadata Filter

规则：

```
year

venue

author

type

open access
```

记录：

```
candidate_count

filtered_count

reason
```

用于评估。

------

## Abstract Screening

LLM判断：

```
MATCH

PARTIAL

UNKNOWN

NO
```

输出：

```
reason:

为什么符合

missing:

缺少什么
```

------

# 9. Deep Evidence Verification

这是你的核心亮点。

触发：

满足：

```
用户要求涉及:

方法

实验

代码

结论

模型结构

性能
```

因为摘要无法证明。

------

流程：

## Step1 Requirement Decomposition

例如：

用户：

> 找使用RAG提升Agent memory的论文

拆：

```
必须证明:

1.
对象:
LLM Agent


2.
方法:
RAG


3.
用途:
Memory


4.
实验:
有evaluation
```

------

## Step2 Section-aware Retrieval

论文结构：

```
Abstract

Introduction

Method

Experiment

Conclusion
```

需求决定section。

例如：

寻找方法：

优先：

Method

寻找实验：

Experiment

------

## Step3 Hybrid RAG

不是单纯向量。

组合：

```
Dense Retrieval

+
BM25

+
Section Prior

+
Keyword Match
```

评分：

```
final_score=

semantic_score

+

keyword_score

+

section_weight
```

------

## Step4 Evidence Judge

输出：

```
paper:

xxx


Match:

yes


Evidence:

Method Section:

xxx


Missing:

没有开源代码证明
```

------

# 10. Search停止判断

这是Deep Research的问题。

不要：

无限搜索。

设计：

Search Coverage。

维护：

```
Requirement Coverage:


method:
80%


year:
100%


code:
30%
```

如果：

所有关键constraint覆盖：

停止。

否则：

生成Gap。

例如：

```
缺少:

开源代码证据


下一轮搜索:

github
+
repository
+
benchmark
```

------

# 11. 返回结果

返回：

```
Summary:


找到20篇


严格符合:

8篇


部分符合:

5篇



Paper Card:


title

year

abstract

match reason

evidence
```

------

# 12. 用户反馈闭环（真正学习）

用户：

加入workspace。

或者：

标记：

相关/不相关。

保存：

```
PaperFeedback


workspace_id


paper_id


query_id


label


reason
```

------

# 13. Knowledge Update

不要每次搜索直接重写summary。

应该异步。

触发：

- 用户确认论文
- 新增超过N篇论文
- 定期

Workflow:

```
Evidence Update Agent


输入:

old knowledge

+

new papers

+

user feedback


输出:


new snapshot
```

生成：

```
WorkspaceKnowledge v2
```

保留历史。

------

# 14. 数据存储设计

## PostgreSQL

保存事实。

包括：

### Workspace

### Paper

### SearchSession

### QueryPlan

### Evidence

### UserFeedback

### KnowledgeSnapshot

------

## Vector DB

保存：

### Paper

标题+摘要embedding

### Fulltext chunk

```
paper_id

section

paragraph

embedding
```

### Workspace Memory

concept embedding。

------

# 15. 哪些地方真正有“自学习”

不是训练模型。

而是：

## 1 Query Learning

历史：

query → accepted paper

提升query。

------

## 2 Preference Learning

用户喜欢什么论文。

例如：

用户总选：

survey

以后增加review权重。

------

## 3 Retrieval Strategy Learning

记录：

哪个source有效。

例如：

LLM Agent：

arxiv贡献高。

医学：

PubMed贡献高。

动态调整Source Router。

------

## 4 Search Stopping Learning

过去：

多少轮搜索能覆盖需求。

优化停止。

------

# 16. 你当前设计需要修改的几个点

## 问题1：

“领域摘要”太泛。

改：

Workspace Knowledge Snapshot。

结构化保存。

------

## 问题2：

不要把所有历史query给LLM。

改：

Semantic Retrieval召回相关历史。

------

## 问题3：

综述生成不要和Search混一起。

分两个能力：

Search:

找论文。

Synthesis:

根据workspace知识生成综述。

------

## 问题4：

Deep Research不要做。

你的优势：

Evidence Retrieval。

不是回答问题。

------

## 问题5：

ReAct不要大量使用。

固定流程：

Workflow。

只有：

- Gap发现
- Query扩展
- Evidence判断

使用LLM。

------

# 最终项目亮点定位

不要写：

“论文搜索Agent”。

写：

> 面向垂直科研领域的自学习证据驱动论文检索系统，通过Workspace知识记忆、Query Planning、多源检索、Section-aware RAG和Evidence Judgment，实现复杂科研约束下论文高召回、高准确检索。

真正有技术深度的是：

1. Workspace Knowledge Memory
2. Query Planning + Retrieval Feedback Loop
3. Section-aware Evidence Retrieval
4. Constraint Coverage-based Search Control
5. Evidence-backed Paper Ranking

这五个才是区别普通Semantic Scholar套壳的地方。你现在的方向是对的，但需要把“知识沉淀”从一个summary升级成**检索控制状态（Retrieval State）**，它才真正会让系统越用越懂。