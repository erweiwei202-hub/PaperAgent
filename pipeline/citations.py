"""将通过校验的段落引用转换为面向读者的论文编号。"""

from __future__ import annotations

import json
import re
from pathlib import Path

CITATION_PATTERN = re.compile(r"\[[ \t]*([^\[\]/\s]+)[ \t]*/[ \t]*([^\[\]/\s]+)[ \t]*\]")


# 按论文首次被引用的顺序分配编号，同时保留每篇论文引用的段落标识符。
def format_references(
    answer: str, evidence: list[dict], metadata_path: Path
) -> tuple[str, list[dict]]:
    pairs = list(dict.fromkeys(CITATION_PATTERN.findall(answer)))
    if not pairs:
        return answer, []
    by_pair = {(item["paper_id"], item["chunk_id"]): item for item in evidence}
    metadata = {}
    if metadata_path.exists():
        metadata = {
            item["paper_id"]: item
            for line in metadata_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
            for item in [json.loads(line)]
        }
    references: dict[str, dict] = {}
    for paper, chunk in pairs:
        item = by_pair[(paper, chunk)]
        if paper in references:
            references[paper]["chunk_ids"].append(chunk)
            continue
        meta = metadata.get(paper, {})
        # 自定义语料可能复用同一标识符，只有来源一致才补充元数据。
        if not item.get("source") or item["source"] not in {
            meta.get("source_url"),
            meta.get("pdf_url"),
        }:
            meta = {}
        references[paper] = {
            "number": len(references) + 1,
            "paper_id": paper,
            "chunk_ids": [chunk],
            "title": item.get("title") or meta.get("title") or paper,
            "source": meta.get("source_url") or item.get("source", ""),
            "venue": meta.get("venue") or item.get("venue", ""),
            "published": meta.get("published") or item.get("published", ""),
        }

    def render_group(match: re.Match) -> str:
        papers = dict.fromkeys(paper for paper, _ in CITATION_PATTERN.findall(match[0]))
        return "".join(f"[{references[paper]['number']}]" for paper in papers)

    group_pattern = (
        CITATION_PATTERN.pattern + r"(?:[ \t]*" + CITATION_PATTERN.pattern + r")*"
    )
    body = re.sub(group_pattern, render_group, answer)
    lines = []
    for ref in references.values():
        details = "；".join(
            str(ref[k]) for k in ("title", "venue", "published", "source") if ref[k]
        )
        lines.append(f"[{ref['number']}] {details}")
    return body.rstrip() + "\n\n参考文献\n" + "\n".join(lines), list(
        references.values()
    )
