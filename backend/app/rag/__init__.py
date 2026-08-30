"""
RAG（Retrieval-Augmented Generation）内容处理模块。

为什么存在:
    Abstract Judge 只能基于摘要判断，摘要可能夸大或遗漏。
    Evidence 模块需要论文正文做 Section-aware RAG：
    把论文拆成 Section → Chunk → Embedding → 向量检索召回证据片段。

子模块职责:
    pdf_parser        : 获取/解析论文正文（mock：无 PDF 时用 abstract 降级）。
    section_parser    : 正文 → 结构化 Section（abstract/intro/method/results/conclusion）。
    chunker           : Section 正文 → 检索 Chunk。
    embedding         : 文本 → 伪向量（骨架阶段，未来接真实模型）。
    evidence_retriever: 需求文本 → 召回相关 Chunk 作为证据。

骨架策略:
    全链路无外部依赖（无 PDF / 无 GPU / 无 Qdrant 必需），
    Qdrant 不可达时降级为内存余弦相似度检索。
"""
