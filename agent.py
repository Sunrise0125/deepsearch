# agent.py
import json
import os
from typing import List, Dict, Any
from llm import LLMWrapper
from tools import search_serper
from utils import normalize_query, safe_text, token_set_similarity
from state import AgentState
import random
import math

# config
MAX_LOOPS = int(os.getenv("MAX_LOOPS", "6"))
MAX_STEPS_PER_PATH = 10
TOP_K_PER_STEP = 2
GLOBAL_EVIDENCE_LIMIT = 10
SIMILARITY_THRESHOLD = 0.7  # token-set similarity threshold for query-level dedup

llm = LLMWrapper()

# ---------------------------
# 1) Narrative Parser
# ---------------------------
def narrative_parse(question: str) -> Dict[str, Any]:
    prompt = f"""
请把下面的题目解析成结构化的叙事信息。

题目：
{question}

输出一个 JSON 对象，包含：
- time_anchor: 题目中的时间锚（如“某一年”或具体年份）；若无请置空字符串
- events: 事件链数组，按题中出现顺序，例如["法国天文学家观测彗星","太阳黑子照片展出","创业者创办公司"]
- final_target: 最终要找的实体类型（如 "出版公司名称"）

只返回JSON，不要多余说明。
"""
    res = llm.safe_invoke(prompt)
    try:
        parsed = json.loads(res)
    except:
        # fallback: naive extraction
        parsed = {"time_anchor": "", "events": [question], "final_target": ""}
    print("narrative_parse:", parsed)
    return parsed

# ---------------------------
# 2) Multi-Plan Generator
# ---------------------------
def generate_plans(parsed: Dict[str, Any], question: str, n_plans: int = 3) -> List[List[str]]:
    # generate n different plans using LLM; each plan is list of step templates
    prompt = f"""
基于下面的结构化信息，生成 {n_plans} 条不同的检索路径（每条路径最多 {MAX_STEPS_PER_PATH} 步）。
每步写成一句可用于搜索的自然语言短句（简洁）。输出 JSON: {{ "plans": [ ["step1","step2"], ... ] }}
结构信息：
{json.dumps(parsed, ensure_ascii=False)}

题目原文：
{question}
"""
    res = llm.safe_invoke(prompt)
    try:
        out = json.loads(res)
        plans = out.get("plans", [])
        # sanitize
        clean_plans = []
        for p in plans:
            if isinstance(p, list):
                clean = [str(s).strip() for s in p if str(s).strip()]
                if clean:
                    clean_plans.append(clean[:MAX_STEPS_PER_PATH])
        if not clean_plans:
            raise ValueError("empty")
    except Exception:
        # fallback: simple linear plan from events
        events = parsed.get("events", [question])
        linear = [[f"查找：{e}" for e in events][:MAX_STEPS_PER_PATH]]
        clean_plans = [linear[0]]
        # duplicate to n_plans
        while len(clean_plans) < n_plans:
            clean_plans.append(linear[0])
    # ensure number of plans
    if len(clean_plans) < n_plans:
        while len(clean_plans) < n_plans:
            clean_plans.append(clean_plans[-1])
    print('generate_plans:',clean_plans[:n_plans])
    return clean_plans[:n_plans]

# ---------------------------
# 3) Query Rewriter (improve hit-rate)
# ---------------------------
def rewrite_query(step: str, state_vars: Dict[str, Any], history_context: List[str]) -> List[str]:
    """
    生成 3 个不同维度的搜索词：
    1. 强约束：包含所有已知变量（最精准）。
    2. 松弛约束：故意去掉年份/地点限制（防止上一步变量提取错误导致死胡同）。
    3. 关联探索：直接搜索步骤中两个实体的关系。
    """
    
    context_text = "\n".join(history_context[-2:]) if history_context else "暂无"
    vars_json = json.dumps(state_vars, ensure_ascii=False)

    prompt = f"""
你是一个搜索策略大师。请将思考步骤转化为 **3个策略不同** 的 Google 搜索关键词。

【步骤】"{step}"
【已知变量】{vars_json}

请生成 JSON 格式的 "queries" 列表，包含以下三种策略：
1. **精准利用 (Strict)**: 使用所有相关变量（特别是年份、人名）。例如："pirate captain executed 1721"
2. **松弛探索 (Relaxed)**: 假设已知变量（如年份）可能是错的。去掉具体的年份或人名，只搜核心特征。例如：只搜 "famous French astronomer nebula catalogue birth date"，不要带 "1721"。
3. **关系突破 (Relation)**: 直接搜两个实体的关系。例如："privateer captain executed same year Charles Messier born"

输出示例：
{{
    "queries": [
        "Charles Vane execution 1721",
        "Who is the French astronomer famous for nebula catalogue?",
        "pirate executed same year astronomer Messier born"
    ]
}}
"""
    res = llm.safe_invoke(prompt)
    
    queries = []
    try:
        clean_json = res.replace("```json", "").replace("```", "").strip()
        if clean_json.startswith("["):
            queries = json.loads(clean_json)
        else:
            data = json.loads(clean_json)
            queries = data.get("queries", [])
    except:
        queries = [step]

    # 去重并保留顺序
    unique_queries = []
    seen = set()
    for q in queries:
        q_str = str(q).strip()
        if q_str and q_str not in seen:
            unique_queries.append(q_str)
            seen.add(q_str)
            
    print(f"🔀 Rewrite Strategies: {unique_queries}")
    return unique_queries[:3]

# ---------------------------
# 4) Path Executor (Sequential with Feedback Loop)
# ---------------------------
def execute_plan(plan: List[str], question: str, global_evidences: List[Dict], state_vars: Dict[str, Any]) -> Dict[str, Any]:
    path_evidences = []
    extracted = dict(state_vars)
    history_context = []
    context_for_answer = ""

    for step_idx, step in enumerate(plan[:MAX_STEPS_PER_PATH]):#对于每plan里的每一个检索目标
        print(f"\n--- Step {step_idx + 1}: {step} ---")
        
        # 1. 获取多策略 Query (含松弛策略)
        candidate_queries = rewrite_query(step, extracted, history_context)#获得该检索目标对应的三种类型的检索词
        
        step_snippets = []
        
        # 2. 执行搜索
        for q in candidate_queries: #对于1.中生成的每一个检索词
            q_norm = normalize_and_protect(q)
            # 简单查重
            if any(token_set_similarity(q_norm, ev.get("query", "")) >= SIMILARITY_THRESHOLD for ev in global_evidences):
                continue

            print(f"🔍 Searching: {q_norm}")
            snippet = search_serper(q_norm) #返回搜索结果的文本片段
            
            if snippet and len(snippet) > 50:
                step_snippets.append(snippet)
                global_evidences.append({"query": q_norm, "snippet": snippet})
                path_evidences.append({"query": q_norm, "snippet": snippet, "facts": {}})
        
        if not step_snippets:
            print("❌ No results found.")
            continue

        # 3. 智能融合与冲突修正
        combined_text = "\n\n".join(step_snippets)[:3500]
        
        # 将当前的变量状态告诉 LLM，让它做“审计”
        current_vars_json = json.dumps(extracted, ensure_ascii=False)
        
        extract_prompt = f"""
综合搜索结果，提取事实并**修正**已知变量。

【当前任务】: {step}
【已知变量(可能是错的)】: {current_vars_json}
【搜索结果聚合】:
{combined_text}

请执行以下逻辑：
1. **提取**：从文本中提取新的实体（人名、年份、书名）。
2. **验证与修正**：
   - 如果新发现的信息与【已知变量】冲突（例如已知年份是1721，但搜索结果说该天文学家生于1730），请**信任搜索结果**，并在 summary 中指出修正。
   - 必须找到最符合描述的实体。

输出 JSON：
{{
    "new_variables": {{"birth_year": "1730", "astronomer": "Charles Messier"}},
    "correction_note": "之前年份1721有误，梅西耶生于1730，因此对应的船长处决年份也应调整为1730。", 
    "summary": "发现著名星云表作者是Charles Messier，他生于1730年。"
}}
"""
        extract_res = llm.safe_invoke(extract_prompt)
        
        try:
            clean_json = extract_res.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(clean_json)
            
            new_vars = parsed.get("new_variables", {})
            correction = parsed.get("correction_note", "")
            summary = parsed.get("summary", "")
            
            # 更新变量 (覆盖旧值)
            if new_vars:
                print(f"✅ Extracted: {new_vars}")
                for k, v in new_vars.items():
                    if v and str(v).lower() not in ["unknown", "none"]:
                        extracted[k] = v
            
            # 记录修正日志
            if correction:
                print(f"⚠️ Correction: {correction}")
                history_context.append(f"**修正**: {correction}")
            
            if summary:
                history_context.append(f"第{step_idx+1}步: {summary}")
                
            context_for_answer += combined_text + "\n"
            
        except Exception as e:
            print(f"⚠️ Extraction Error: {e}")
        
    # End Loop

    answer_prompt = f"""
基于检索路径回答问题。

问题：{question}
推理链：
{chr(10).join(history_context)}

提取变量：
{json.dumps(extracted, ensure_ascii=False)}

请给出最终答案。
"""
    answer = llm.safe_invoke(answer_prompt).strip()
    print(f"🏁 Path Answer: {answer}")
    return {"answer": answer, "evidences": path_evidences, "extracted": extracted}

# small helper
def normalize_and_protect(q: str) -> str:
    q = (q or "").strip()
    # truncate to reasonable length for search
    if len(q) > 300:
        q = q[:300]
    return q

# ---------------------------
# 5) Evidence Scoring & Ranking
# ---------------------------
def score_evidences(evidences: List[Dict[str, Any]], question: str) -> List[Dict[str, Any]]:
    scored = []
    for ev in evidences:
        snippet = ev.get("snippet", "")
        # quick heuristic scoring: token-set overlap with question + length
        sim = token_set_similarity(snippet, question)
        score = sim * 7 + min(len(snippet)/400, 3)  # scale to approx 0-10
        # clamp
        score = max(0.0, min(score, 10.0))
        ev_copy = dict(ev)
        ev_copy["score"] = round(score, 3)
        scored.append(ev_copy)
    # sort desc
    scored = sorted(scored, key=lambda x: x["score"], reverse=True)
    return scored[:GLOBAL_EVIDENCE_LIMIT]

# ---------------------------
# 6) Self-Consistency Voting + Final Verifier
# ---------------------------
def aggregate_answers(answers: List[str], evidences_by_path: List[List[Dict[str,Any]]], question: str) -> str:
    # simple majority vote among non-empty answers
    candidates = [a.strip() for a in answers if a and a.strip()]
    if not candidates:
        return ""

    # normalize answers (lower, remove punctuation)
    def norm(a):
        return "".join(c for c in a.lower() if c.isalnum() or c.isspace()).strip()

    normed = {norm(a): [] for a in candidates}
    for a in candidates:
        normed[norm(a)].append(a)

    # choose most common normalized token
    best_norm = max(normed.keys(), key=lambda k: len(normed[k]))
    chosen_examples = normed[best_norm]
    # pick the longest example (more informative)
    final = max(chosen_examples, key=lambda s: len(s))
    # final verification: ask verifier LLM if the final answer is supported by best evidence
    # build brief evidence context: top 3 evidences across paths
    merged = []
    for evs in evidences_by_path:
        merged.extend(evs)
    scored = score_evidences(merged, question)
    top_context = "\n".join([ev.get("snippet","") for ev in scored[:3]])
    verify_prompt = f"""
候选答案：
{final}

问题：
{question}

支持该答案的证据（片段）：
{top_context}

请简短回答：该答案是否被证据支持？回答 YES 或 NO，并给出一句简短理由。
"""
    vres = llm.safe_invoke(verify_prompt)
    if "YES" in vres.upper():
        return final
    # fallback: return final anyway but mark unsure
    return final + "（未经强证据确认）"

# ---------------------------
# 7) Top-level run function
# ---------------------------
def run_agent(question: str, n_paths: int = 3) -> Dict[str, Any]:
    state = {
        "question": question,
        "parsed": None,
        "plans": [],#每条路径的步骤列表
        "plan_index": 0,
        "answers": [],
        "evidences": [],#全局证据池，供不同路径共享和最终汇总
        "vars": {},#全局变量存储，供不同路径共享和更新
        "loop_count": 0,
        "no_new_info": 0,#连续多少轮没有新信息了（用于早停）
        "final_answer": ""
    }

    parsed = narrative_parse(question)
    state["parsed"] = parsed

    plans = generate_plans(parsed, question, n_plans=n_paths)
    state["plans"] = plans

    all_evidences_by_path = []
    answers = []
    global_evidences = []

    for idx, plan in enumerate(plans):
        if idx >= n_paths:
            break
        state["plan_index"] = idx
        result = execute_plan(plan, question, global_evidences, state_vars=state.get("vars", {}))
        answers.append(result.get("answer",""))
        all_evidences_by_path.append(result.get("evidences", []))
        # quick early stop if we got a high-quality non-empty answer (heuristic: length>3 and not too generic)
        a = result.get("answer","").strip()
        if a and len(a) > 3:
            # we still collect other paths for voting but can optionally break early or reduce search depth
            pass

        # update loop counters, stop if too many global loops
        state["loop_count"] += 1
        if state["loop_count"] >= MAX_LOOPS:
            break

    final = aggregate_answers(answers, all_evidences_by_path, question)
    state["answers"] = answers
    state["evidences"] = global_evidences
    state["final_answer"] = final
    return state
