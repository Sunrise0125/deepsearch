"""
Section 解析器：正文文本 → 结构化章节。

责任:
    把 PdfParser 产出的 full_text 拆成带 section_type 的章节列表，
    供 Chunker 切片、Evidence Judge 按章节类型给证据加权
    （Method/Results 章节证据权重更高）。

系统只保留 6 种章节（其他章节舍弃不入库）:
    introduction / method / results / discussion / conclusion / acknowledgements
    原因: Abstract 已存入 paper.abstract 列（AbstractJudge 直接用），
          Related Work / Evaluation 等对证据验证价值低，舍弃以减少噪声。

实现策略（两级分类 + 三级降级）:
    1. 一级规则匹配: 按章节标题正则识别
       （Introduction/Method(s)/Result(s)/Conclusion/Discussion/Acknowledgement(s)
        /Experiments/Abstract/Approach/Background）。
       能映射到 6 种标准 section_type 的直接确定；其余映射为 None（舍弃）。
    2. 二级 LLM 分类: 仅对规则未识别的章节调用 llm.chat_json() 分类——
       (a) 某个章节标题无法映射到标准 section_type（如 Approach/Background）；
       (b) 全文是连续文本无任何标题，按段切分后逐段调 LLM 判类型。
    3. 三级降级: llm 不可用（API Key 未配置，模块单例为 None）时，
       保留原有按句子轮询分配 section_type 的逻辑，保证骨架环境跑通。

调用流程:
    EvidenceWorkflow → SectionParser.parse(full_text) → list[Section]
    Chunker 跳过 section_type 不在 _VALID_SECTION_TYPES 的章节（不入 paper_chunk/Qdrant）

数据库: 无（纯计算 + LLM 调用）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from app.agents.llm_gateway import llm

# 系统保留的 6 种 section_type（其他全部舍弃，不入 paper_chunk / Qdrant）
_VALID_SECTION_TYPES = {
    "introduction",
    "method",
    "results",
    "discussion",
    "conclusion",
    "acknowledgements",
}

# 降级轮询时使用的章节顺序（只含 6 种）
_SECTION_TYPES = [
    "introduction",
    "method",
    "results",
    "discussion",
    "conclusion",
    "acknowledgements",
]

# 章节标题匹配正则（真实 PDF 场景）。匹配到即视为章节标题。
_SECTION_HEADER_RE = re.compile(
    r"^\s*(\d+\.?\s*)?(abstract|introduction|related work|methods?|"
    r"experiments?|results?|discussion|conclusion|evaluation|"
    r"acknowledgements?|approach|background|preliminaries)\b",
    re.IGNORECASE,
)

# 标题关键词 → 标准 section_type 映射。
# "discard" 表示显式舍弃（不调 LLM，不入库）；
# experiments 合并到 results（论文中 Experiments 和 Results 常重叠）；
# approach / background / preliminaries 不在 map 中，返回 None，交由 LLM 兜底。
_HEADER_KEYWORD_MAP = {
    "abstract": "discard",       # 舍弃：已存入 paper.abstract
    "introduction": "introduction",
    "related work": "discard",    # 舍弃：证据价值低
    "method": "method",
    "methods": "method",
    "experiment": "results",     # 合并到 results
    "experiments": "results",
    "result": "results",
    "results": "results",
    "discussion": "discussion",
    "conclusion": "conclusion",
    "evaluation": "discard",     # 舍弃
    "acknowledgement": "acknowledgements",
    "acknowledgements": "acknowledgements",
}

# LLM 可识别的 section_type 集合（用于校验 LLM 返回值，只含 6 种 + discard）
_LLM_SECTION_TYPES = {
    "introduction", "method", "results", "discussion",
    "conclusion", "acknowledgements", "discard",
}

# LLM 分类 system 提示词
_LLM_SYSTEM = (
    "你是论文章节分类助手。根据章节标题和内容，判断章节类型。"
    "系统只保留 6 种章节: introduction/method/results/discussion/conclusion/acknowledgements。"
    "其他章节（如 abstract/related work/evaluation/background）输出 discard。输出 JSON。"
)


def is_valid_section(section_type: str) -> bool:
    """
    判断 section_type 是否为系统保留的 6 种之一。

    Chunker 调用此函数决定是否对该章节切 chunk 并入库：
        is_valid_section(s) = True  → 切 chunk + 入 paper_chunk + 入 Qdrant
        is_valid_section(s) = False → 跳过（不入库，减少噪声）
    """
    return section_type in _VALID_SECTION_TYPES


@dataclass
class Section:
    """解析出的章节。

    字段:
        - section_type: 章节 类型（abstract/introduction/method/...）。
        - title: 章节标题原文。
        - text: 章节正文。
        - order: 章节顺序，从 1 开始。
    """
    section_type: str
    title: str
    text: str
    order: int


# 学术论文中常见的缩写，避免在缩写句点处误切分
_ABBREVIATIONS = [
    "et al", "e.g", "i.e", "cf", "vs", "Fig", "Table", "Tab",
    "Eq", "Eqs", "Sec", "Sect", "Ref", "Refs", "No", "Vol",
    "pp", "Ch", "al",  # "et al." 的 "al"
]

# 构造保护模式：匹配缩写 + 句点（如 "et al." → 临时替换占位符）
_PROTECT_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(ab) for ab in _ABBREVIATIONS) + r")\.",
    flags=re.IGNORECASE,
)


def _split_sentences(text: str) -> List[str]:
    """
    按句子边界切分，过滤空句。

    策略:
        1. 先保护学术缩写中的句点（et al. / e.g. / Fig. 等）→ 占位符。
        2. 按句末标点（.。!？?）+ 空白/换行 切分。
        3. 还原占位符。
        4. 过滤空句。

    数据库: 无。
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    # 保护缩写句点
    protected = _PROTECT_PATTERN.sub(
        lambda m: m.group(1) + "\x00DOT\x00", cleaned
    )

    # 按句末标点 + 空白/换行 切分
    parts = re.split(r"(?<=[.。!？?])\s+|\n+", protected)

    # 还原占位符 + 清理
    sentences: List[str] = []
    for p in parts:
        p = p.replace("\x00DOT\x00", ".").strip()
        if p:
            sentences.append(p)
    return sentences


class SectionParser:
    """
    正文 → 结构化章节。

    设计目的:
        优先用规则识别章节标题（真实 PDF 场景）；规则无法覆盖的部分
        （标题无法映射 / 全文无标题）用 DeepSeek LLM 兜底分类；
        LLM 不可用时退化为句子轮询分配，保证流水线在无 LLM 环境也能跑通。
    """

    def parse(self, full_text: str) -> List[Section]:
        """
        把正文文本拆成章节列表。

        输入: full_text 论文正文。
        输出: list[Section]（无文本时返回空列表）。

        调用流程:
            1. 一级: _parse_by_headers 规则匹配章节标题，返回 (sections, header_matched)。
            2. 二级:
               - header_matched=True → _enhance_with_llm 对未映射标准类型的章节调 LLM。
               - header_matched=False（全文无标题连续文本）→
                 llm 可用时 _parse_continuous_with_llm 切分后逐段调 LLM 分类。
            3. 三级: header_matched=False 且 LLM 不可用 → _parse_by_round_robin 句子轮询。

        数据库: 无。
        """
        if not full_text or not full_text.strip():
            return []

        # 一级：规则匹配
        sections, header_matched = self._parse_by_headers(full_text)
        if header_matched:
            # 二级：对规则未映射的章节调 LLM 兜底
            self._enhance_with_llm(sections)
            return sections

        # 无标题连续文本 → 用 LLM 切分 + 分类
        if llm is not None:
            llm_sections = self._parse_continuous_with_llm(full_text)
            if llm_sections:
                return llm_sections

        # 三级降级：句子轮询
        return self._parse_by_round_robin(full_text)

    # ==================== 一级：规则匹配 ====================

    def _parse_by_headers(self, text: str) -> tuple[List[Section], bool]:
        """按章节标题正则识别（真实 PDF 场景）。

        调用流程:
            1. 逐行扫描，命中 _SECTION_HEADER_RE 视为章节标题（header_matched=True）。
            2. 命中标题且已积累正文 → 保存上一章节（标题、正文、order），开启新章节。
            3. 新章节的 section_type 由 _classify_header 判定；
               返回 None（无法映射）时暂存空串 ""，留给 _enhance_with_llm 调 LLM。

        输入: text 正文文本。
        输出: (sections, header_matched)。
            - sections: list[Section]（至少含前导段落，即使无标题命中）。
            - header_matched: 是否有任何一行命中章节标题正则。
              为 False 时上层应走 LLM 连续分类 / 轮询降级路径。

        数据库: 无。
        """
        lines = text.split("\n")
        sections: List[Section] = []
        header_matched = False
        # 前导内容（未遇到标题前的正文，通常为 abstract/title）→ discard
        current_type = "discard"
        current_title = "Abstract"
        current_lines: List[str] = []
        order = 1

        for line in lines:
            m = _SECTION_HEADER_RE.match(line)
            if m:
                header_matched = True
            if m and current_lines:
                sections.append(Section(
                    section_type=current_type,
                    title=current_title,
                    text="\n".join(current_lines).strip(),
                    order=order,
                ))
                order += 1
                current_title = line.strip()
                # None（无法映射）→ 暂存空串，交由 LLM 兜底
                current_type = self._classify_header(current_title) or ""
                current_lines = []
            else:
                current_lines.append(line)

        if current_lines:
            sections.append(Section(
                section_type=current_type,
                title=current_title,
                text="\n".join(current_lines).strip(),
                order=order,
            ))
        return sections, header_matched

    @staticmethod
    def _classify_header(title: str) -> Optional[str]:
        """标题文本 → section_type。

        输入: title 章节标题原文。
        输出: 标准 section_type；无法映射返回 None（交由 LLM）。
        """
        t = title.lower().strip()
        # 去掉前导编号（如 "1. Introduction"）
        t = re.sub(r"^\d+\.?\s*", "", t)
        for keyword, stype in _HEADER_KEYWORD_MAP.items():
            if keyword in t:
                return stype
        return None

    # ==================== 二级：LLM 分类 ====================

    def _enhance_with_llm(self, sections: List[Section]) -> None:
        """对 section_type 为空的章节调 LLM 分类（就地修改）。

        调用流程:
            - LLM 可用: 逐个空类型章节调 _classify_with_llm，失败回填 introduction。
            - LLM 不可用: 直接回填 introduction。

        输入: sections 由 _parse_by_headers 产出的章节列表。
        输出: 无（就地修改 section_type）。

        数据库: 无。
        """
        for sec in sections:
            if sec.section_type:  # 已由规则确定
                continue
            sec.section_type = self._classify_with_llm(sec.title, sec.text) or "introduction"

    def _classify_with_llm(self, title: str, text: str) -> Optional[str]:
        """调 llm.chat_json 分类单个章节。

        输入:
            title: 章节标题（无标题时传空串）。
            text: 章节正文（取前 200 字喂给 LLM）。
        输出: 标准 section_type；LLM 不可用/异常/返回非法值时返回 None。

        调用流程:
            1. 拼装 user 消息（章节标题 + 内容前 200 字 + 期望 JSON 格式）。
            2. llm.chat_json() 获取 {"section_type": "..."}。
            3. 校验返回值在 _LLM_SECTION_TYPES 内。

        数据库: 无。
        """
        if llm is None:
            return None
        try:
            user_msg = (
                f"章节标题: {title or '(未识别标题)'}\n"
                f"章节内容前200字: {text[:200]}\n\n"
                f"分类（只输出以下之一）:\n"
                f'{{"section_type": "introduction|method|results|'
                f'discussion|conclusion|acknowledgements|discard"}}'
            )
            result = llm.chat_json(
                messages=[{"role": "user", "content": user_msg}],
                system=_LLM_SYSTEM,
                temperature=0.1,
            )
            stype = (result.get("section_type") or "").strip().lower()
            if stype in _LLM_SECTION_TYPES:
                return stype
        except Exception:
            return None
        return None

    def _parse_continuous_with_llm(self, full_text: str) -> List[Section]:
        """无标题连续文本：切分为段落，逐段调 LLM 分类。

        调用流程:
            1. _split_into_chunks 优先按空行切段，段太少则按句子合并到 ~4 段。
            2. 每段调 _classify_with_llm 判 section_type；LLM 失败回填 introduction。

        输入: full_text 无标题的连续正文。
        输出: list[Section]；切分失败返回空列表（由上层走轮询降级）。

        数据库: 无。
        """
        chunks = self._split_into_chunks(full_text)
        if not chunks:
            return []

        sections: List[Section] = []
        for idx, chunk in enumerate(chunks):
            stype = self._classify_with_llm("", chunk) or "introduction"
            sections.append(Section(
                section_type=stype,
                title=stype.replace("_", " ").title(),
                text=chunk,
                order=idx + 1,
            ))
        return sections

    @staticmethod
    def _split_into_chunks(text: str, target: int = 4) -> List[str]:
        """把连续文本切成若干段。

        调用流程:
            1. 优先按双换行（段落）切；段数 >=2 直接返回段落。
            2. 段落太少 → 按句子均匀切到 ~target 段（末段兜底收剩余句）。

        输入: text 连续正文；target 期望段数。
        输出: list[str] 切分后的段落。
        """
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        if len(paragraphs) >= 2:
            return paragraphs

        sentences = _split_sentences(text)
        if not sentences:
            return []
        n = min(target, len(sentences))
        per = max(1, len(sentences) // n)
        chunks: List[str] = []
        idx = 0
        for i in range(n):
            end = idx + per if i < n - 1 else len(sentences)
            piece = sentences[idx:end]
            idx = end
            if piece:
                chunks.append(" ".join(piece))
        return chunks

    # ==================== 三级：降级轮询 ====================

    def _parse_by_round_robin(self, text: str) -> List[Section]:
        """降级：按句子轮询分配到常见章节类型。

        调用流程:
            1. _split_sentences 切句。
            2. 均匀分到 min(_SECTION_TYPES, 句数) 个章节，按典型顺序赋类型。

        输入: text 正文文本。
        输出: list[Section]。

        数据库: 无。
        """
        sentences = _split_sentences(text)
        if not sentences:
            return []

        n_sections = min(len(_SECTION_TYPES), max(1, len(sentences)))
        per = max(1, len(sentences) // n_sections)

        sections: List[Section] = []
        idx = 0
        for i in range(n_sections):
            chunk = sentences[idx: idx + per]
            idx += per
            if not chunk and i == n_sections - 1:
                chunk = sentences[idx:]
            if chunk:
                sec_type = _SECTION_TYPES[i]
                sections.append(Section(
                    section_type=sec_type,
                    title=sec_type.capitalize(),
                    text=" ".join(chunk),
                    order=i + 1,
                ))
        return sections
