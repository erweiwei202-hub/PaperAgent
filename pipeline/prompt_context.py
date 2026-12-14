"""为各阶段整理所需的记忆视图，保留已存储的事实和对话。"""

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from pipeline.citations import CITATION_PATTERN


def prompt_json(value: Any) -> str:
    """紧凑序列化模型数据，去掉字符串以外的空白并保留各字段值。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def scope_memory(memory: Mapping[str, Any]) -> dict[str, Any]:
    """主题路由只需要相关实体和约束，无需发送完整主张历史。"""
    active = memory.get("active", {})
    return {key: value for key, value in active.items() if key != "citations"}


def _without_citations(text: str) -> str:
    # 只移除引用标记和空白，保留数字、否定、限定词和标点，
    # 避免将不同表述误判为同一句话。
    text = CITATION_PATTERN.sub("", text)
    return re.sub(r"\s+", "", re.sub(r"\[\d+\]", "", text))


def nlu_memory(memory: Mapping[str, Any], history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """引用近期回答中逐字相同的主张，避免重复发送文本。

    每条引用保留来源。旧事实和摘要仍发送完整文本，包括其他论文中
    表述相近的主张。
    """
    titles = {p["paper_id"]: p["title"] for p in memory.get("active", {}).get("papers", [])}
    messages = [(i, str(m.get("content", ""))) for i, m in enumerate(history)
                if m.get("role") == "assistant"]
    result = dict(memory)
    result.pop("user_declared_focus", None)
    for field in ("facts", "summary"):
        if field not in memory:
            continue
        entries = []
        for fact in memory[field]:
            entry = dict(fact)
            text = _without_citations(fact["text"])
            papers = fact.get("source_paper_ids", [])
            for index, content in reversed(messages):
                # 在本轮回答中核对论文标题或原始引用，
                # 避免仅凭对话其他位置出现过的来源建立关联。
                attributed = papers and all(
                    (titles.get(paper) and titles[paper] in content)
                    or any(p == paper for p, _ in CITATION_PATTERN.findall(content))
                    for paper in papers
                )
                if attributed and text and text in _without_citations(content):
                    entry.pop("text")
                    entry["history_message"] = index
                    break
            entries.append(entry)
        result[field] = entries
    return result


def question_context(user_message: str, history: Sequence[Mapping[str, Any]], *,
                     nlu: Mapping[str, Any] | None = None,
                     memory: Mapping[str, Any] | None = None,
                     paper_titles: Mapping[str, str] | None = None) -> dict[str, Any]:
    """按意图阶段判定的独立提问或追问选择后续上下文。

    独立提问省略旧对话。追问保留近期窗口，并召回相关论文的旧主张。
    这些主张用于辨认上文讨论内容，是否有依据仍由检索到的段落决定。
    """
    intent = (nlu or {}).get("intent")
    context = {"user_message": user_message,
               "history": [] if intent == "new_search" else list(history[-6:])}
    if intent != "follow_up" or not memory:
        return context

    def identity(text: str) -> str:
        return re.sub(r"[\W_]+", "", text.casefold())

    references = {identity(value) for field in ("resolved_references", "comparison_targets")
                  for value in nlu.get(field, [])}
    query = identity(nlu.get("standalone_query", ""))
    titles = dict(paper_titles or {})
    titles.update({p['paper_id']: p['title'] for p in memory.get('active', {}).get('papers', [])})
    known_ids = {paper for field in ('facts', 'summary') for fact in memory.get(field, [])
                 for paper in fact.get('source_paper_ids', [])}
    known = [{'paper_id': paper, 'title': titles.get(paper, paper)} for paper in sorted(known_ids)]
    papers = [p for p in known
              if identity(p["paper_id"]) in references or identity(p["title"]) in references
              or (identity(p["title"]) and identity(p["title"]) in query)]
    paper_ids = {p["paper_id"] for p in papers}
    projected = nlu_memory({**memory, 'active': {**memory.get('active', {}), 'papers': known}}, context["history"])
    recalled = [
        {"text": CITATION_PATTERN.sub("", item["text"]).strip(),
         "source_paper_ids": item["source_paper_ids"]}
        for field in ("facts", "summary") for item in projected.get(field, [])
        if "text" in item and paper_ids.intersection(item.get("source_paper_ids", []))
    ]
    if recalled:
        context.update(recalled_papers=papers, recalled_facts=recalled)
    return context
