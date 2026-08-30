"""
ScholarSpace ORM 模型统一导出。

为什么存在:
    所有 ORM 模型在此统一导出，便于:
        1. Alembic env.py 只需 `import app.models` 即可让 Base.metadata
           收集到全部表结构，自动生成迁移脚本。
        2. Service / Agent 层通过 `from app.models import Paper, User` 统一入口。
        3. 集中维护模块依赖关系，避免循环导入。

导入顺序:
    按"被引用 -> 引用方"顺序导入，保证 SQLAlchemy mapper 配置阶段
    外键目标表已加载。模块间无循环依赖。
"""

# 基类与 Mixin（其他模块继承）
from app.models.base import Base, IdMixin, TimestampMixin

# 用户模块（被 Workspace / Search / Learning 引用）
from app.models.user import User, UserSession

# Workspace 模块（依赖 User / Paper）
from app.models.workspace import Workspace, WorkspaceMember, WorkspaceLibrary

# 论文资产模块（依赖 VenueMaster；被 Workspace / Search / Evidence / Knowledge 引用）
from app.models.paper import (
    Paper,
    PaperAuthor,
    PaperSourceRecord,
    PaperAsset,
    PaperSearchProfile,
    PaperSectionProfile,
    VenueMaster,
)

# 论文内容模块（依赖 Paper）
from app.models.paper_content import PaperSection, PaperChunk

# 论文笔记与思维导图模块（依赖 Paper / User / Workspace）
from app.models.note import PaperNote, PaperMindmap

# 搜索模块（依赖 User / Workspace / Paper）
from app.models.search import (
    SearchSession,
    SearchIntent,
    SearchRequirement,
    SearchQuery,
    SearchCandidate,
    RankingResult,
    AbstractJudgement,
)

# Evidence 模块（依赖 SearchSession / Paper / PaperChunk）
from app.models.evidence import (
    EvidenceRequirement,
    PaperEvidence,
    EvidenceJudgement,
)

# Knowledge 模块（依赖 Workspace / Paper）
from app.models.knowledge import (
    PaperKnowledgeCard,
    WorkspaceConcept,
    WorkspaceMethod,
    WorkspaceTopic,
    WorkspacePaperRelation,
    KnowledgeSnapshot,
)

# Learning 模块（依赖 User / Paper / SearchSession / PaperFeedback）
from app.models.learning import (
    PaperFeedback,
    FeedbackFeatureEvent,
    UserPreference,
    UserRankingWeight,
    QueryMemory,
    ProviderStatistics,
)

__all__ = [
    # 基类
    "Base",
    "IdMixin",
    "TimestampMixin",
    # 用户
    "User",
    "UserSession",
    # Workspace
    "Workspace",
    "WorkspaceMember",
    "WorkspaceLibrary",
    # 论文资产
    "Paper",
    "PaperAuthor",
    "PaperSourceRecord",
    "PaperAsset",
    "PaperSearchProfile",
    "PaperSectionProfile",
    "VenueMaster",
    # 论文内容
    "PaperSection",
    "PaperChunk",
    # 论文笔记与思维导图
    "PaperNote",
    "PaperMindmap",
    # 搜索
    "SearchSession",
    "SearchIntent",
    "SearchRequirement",
    "SearchQuery",
    "SearchCandidate",
    "RankingResult",
    "AbstractJudgement",
    # Evidence
    "EvidenceRequirement",
    "PaperEvidence",
    "EvidenceJudgement",
    # Knowledge
    "PaperKnowledgeCard",
    "WorkspaceConcept",
    "WorkspaceMethod",
    "WorkspaceTopic",
    "WorkspacePaperRelation",
    "KnowledgeSnapshot",
    # Learning
    "PaperFeedback",
    "FeedbackFeatureEvent",
    "UserPreference",
    "UserRankingWeight",
    "QueryMemory",
    "ProviderStatistics",
]
