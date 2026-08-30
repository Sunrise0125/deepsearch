"""
Chunker：章节正文 → 检索 Chunk。

为什么存在:
    向量检索的最小单元是 Chunk，不是整篇论文。
    Chunker 把 Section.text 按句子边界切分成多个 Chunk，
    每个 Chunk 保留所属 Section 上下文，便于 Evidence 加权。

切分策略（语义友好）:
    1. 不跨 section：每个 section 独立切分。
    2. 不断句：以完整句子为最小单元累积，绝不截断句子中间。
    3. 几句话一组：默认目标 3-5 句一组（max_chars=500），兼顾上下文和精度。
    4. 尾部合并：如果最后一个 chunk 只有 1 句且过短，合并到前一个 chunk。
    5. 清洗：切分前去除 NUL 字节、归一化连续空白。

章节过滤:
    只对 section_type 属于 6 种有效章节（introduction/method/results/
    discussion/conclusion/acknowledgements）的 Section 切 chunk。
    discard / 未知章节直接跳过（不入 paper_chunk / Qdrant），减少噪声。

调用流程:
    EvidenceWorkflow → Chunker.chunk_section(section) → list[Chunk]
    EvidenceWorkflow 在循环中跳过 is_valid_section=False 的 Section

数据库: 无（纯计算）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from app.rag.section_parser import Section, _split_sentences, is_valid_section


@dataclass
class Chunk:
    """切分出的检索 Chunk。"""
    section_type: str
    section_order: int
    chunk_index: int
    text: str
    char_count: int


class Chunker:
    """章节正文 → Chunk 列表。"""

    def __init__(self, max_chars: int = 500, min_chars: int = 120):
        """
        :param max_chars: 单个 Chunk 目标最大字符数（约 3-5 句）。
        :param min_chars: 低于此长度的尾部 chunk 合并到前一个，避免碎片。
        """
        self.max_chars = max_chars
        self.min_chars = min_chars

    def chunk_section(self, section: Section) -> List[Chunk]:
        """
        把一个 Section 切成多个 Chunk。

        输入: Section 对象。
        输出: list[Chunk]；Section 无效或 section_type 非系统保留章节时返回空列表。

        调用流程:
            1. 检查 section_type 是否为 6 种有效章节之一（is_valid_section）。
               非有效章节（discard/unknown）→ 跳过，返回空列表。
            2. 清洗文本（去 NUL、归一化空白）。
            3. 按句子切分 Section.text。
            4. 累积句子到 max_chars 上限，超限则产出 Chunk。
            5. 尾部合并：最后 1 个 chunk 如果过短则并入前一个。
            6. 记录 chunk_index 从 1 开始。

        数据库: 无。
        """
        # 章节过滤：只对 6 种有效章节切 chunk
        if not is_valid_section(section.section_type):
            return []

        if not section.text or not section.text.strip():
            return []

        # 清洗文本
        raw = section.text.replace("\x00", "")
        raw = re.sub(r"[ \t]{2,}", " ", raw)  # 归一化连续空格/tab
        raw = raw.strip()
        if not raw:
            return []

        sentences = _split_sentences(raw)
        if not sentences:
            return []

        chunks: List[Chunk] = []
        current: List[str] = []
        current_len = 0
        idx = 1

        for sent in sentences:
            # 单句超长：独立成 Chunk（无法再切）
            if len(sent) >= self.max_chars:
                if current:
                    chunks.append(self._make(current, section, idx))
                    idx += 1
                    current = []
                    current_len = 0
                chunks.append(self._make([sent], section, idx))
                idx += 1
                continue

            if current_len + len(sent) + 1 > self.max_chars and current:
                chunks.append(self._make(current, section, idx))
                idx += 1
                current = []
                current_len = 0

            current.append(sent)
            current_len += len(sent) + 1

        if current:
            chunks.append(self._make(current, section, idx))

        # 尾部合并：如果最后一个 chunk 过短且前面有 chunk 可合并
        if len(chunks) >= 2:
            last = chunks[-1]
            if last.char_count < self.min_chars:
                prev = chunks[-2]
                merged_text = prev.text + " " + last.text
                chunks[-2] = Chunk(
                    section_type=prev.section_type,
                    section_order=prev.section_order,
                    chunk_index=prev.chunk_index,
                    text=merged_text,
                    char_count=len(merged_text),
                )
                chunks.pop()

        return chunks

    @staticmethod
    def _make(sentences: List[str], section: Section, idx: int) -> Chunk:
        text = " ".join(sentences)
        return Chunk(
            section_type=section.section_type,
            section_order=section.order,
            chunk_index=idx,
            text=text,
            char_count=len(text),
        )
