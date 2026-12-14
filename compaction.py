"""用两层压缩管理长对话的上下文窗口。"""
from __future__ import annotations

import providers


# ── 估算 Token 数 ────────────────────────────────────────────────────────

def estimate_tokens(messages: list) -> int:
    """将消息内容的字符数除以 3.5，估算 Token 数。

    参数：
        messages：消息字典列表，`content` 可以是字符串或字典列表。
    返回：
        估算的 Token 数（整数）。
    """
    total_chars = 0
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    # 累计内容块中所有字符串值的字符数。
                    for v in block.values(): # 字典遍历
                        if isinstance(v, str):
                            total_chars += len(v)
        # 存在工具调用时，也累计其中的字符串值。
        for tc in m.get("tool_calls", []):
            if isinstance(tc, dict):
                for v in tc.values():
                    if isinstance(v, str):
                        total_chars += len(v)
    return int(total_chars / 3.5)


def get_context_limit(model: str) -> int:
    """查询指定模型的上下文窗口上限。

    参数：
        model：模型名称，例如 `claude-opus-4-6` 或 `ollama/llama3.3`。
    返回：
        以 Token 计的上下文上限。
    """
    provider_name = providers.detect_provider(model)
    prov = providers.PROVIDERS.get(provider_name, {})
    return prov.get("context_limit", 128000)

# 两层压缩，第一层纯字符串处理，裁剪旧的工具结果，只保留头尾；第二层使用LLM压缩

# ── 第一层：截短较早的工具结果 ────────────────────────────────────────────

def snip_old_tool_results(
    messages: list,
    max_chars: int = 2000,
    preserve_last_n_turns: int = 6, # 保留最近6条消息不动
) -> list:
    """截短较早且超过字符阈值的工具消息。

    由 `preserve_last_n_turns` 指定末尾保留的消息数。较早的超长工具消息
    保留开头一半和末尾四分之一，中间插入提示，注明省略的字符数。
    直接修改并返回原消息列表。
    """
    cutoff = len(messages) - preserve_last_n_turns
    for i in range(cutoff):
        m = messages[i]
        if m.get("role") != "tool":
            continue
        content = m.get("content", "")
        if not isinstance(content, str) or len(content) <= max_chars:
            continue
        first_half = content[: max_chars // 2]
        last_quarter = content[-(max_chars // 4):]
        snipped = len(content) - len(first_half) - len(last_quarter)
        # 保留开头1000字符和最后500字符
        m["content"] = f"{first_half}\n[... {snipped} chars snipped ...]\n{last_quarter}" 
    return messages


# ── 第二层：用模型自动摘要 ────────────────────────────────────────────────

def find_split_point(messages: list, keep_ratio: float = 0.3) -> int:
    # 找切分点
    """找出分割点，让近期消息约占全部消息 Token 的 `keep_ratio`。

    从末尾向前累计 Token 估算值，达到目标比例后返回索引。
    `messages[:idx]` 是较早的消息，`messages[idx:]` 是近期消息。
    """
    total = estimate_tokens(messages)
    target = int(total * keep_ratio)
    running = 0
    for i in range(len(messages)-1, -1, -1): # 反向遍历
        running += estimate_tokens([messages[i]])
        if running >= target:
            return i
    return 0


def compact_messages(messages: list, config: dict) -> list:
    """调用模型将较早的消息压缩成摘要。

    通过 `find_split_point` 划分消息。返回摘要消息、确认消息和保留的近期消息。
    `config` 必须包含 `model`。
    """
    split = find_split_point(messages)
    if split <= 0:
        return messages

    old = messages[:split]
    recent = messages[split:]

    # 构造发送给摘要模型的请求。
    # 把旧内容拼成old_text
    old_text = ""
    for m in old:
        role = m.get("role", "?")
        content = m.get("content", "")
        if isinstance(content, str):
            old_text += f"[{role}]: {content[:500]}\n"
        elif isinstance(content, list):
            old_text += f"[{role}]: (structured content)\n"

    summary_prompt = (
        "Summarize the following conversation history concisely. "
        "Preserve key decisions, file paths, tool results, and context "
        "needed to continue the conversation:\n\n" + old_text
    )

    # 调用模型生成摘要。
    summary_text = ""
    for event in providers.stream(
        model=config["model"],
        system="You are a concise summarizer.",
        messages=[{"role": "user", "content": summary_prompt}],
        tool_schemas=[],
        config=config,
    ):
        if isinstance(event, providers.TextChunk):
            summary_text += event.text

    summary_msg = {
        "role": "user",
        "content": f"[Previous conversation summary]\n{summary_text}",
    }
    ack_msg = {
        "role": "assistant",
        "content": "Understood. I have the context from the previous conversation. Let's continue.",
    }
    return [summary_msg, ack_msg, *recent]


# ── 上下文压缩入口 ────────────────────────────────────────────────────────

def maybe_compact(state, config: dict) -> bool:
    """检查上下文窗口，在达到阈值时压缩消息。

    先截短旧工具结果，仍超阈值时再用模型摘要。`config` 必须包含 `model`。
    返回是否执行了压缩。
    """
    model = config.get("model", "")
    limit = get_context_limit(model)
    threshold = limit * 0.7

    if estimate_tokens(state.messages) <= threshold:
        return False

    # 第一层：先截短较早的工具结果。
    snip_old_tool_results(state.messages)

    if estimate_tokens(state.messages) <= threshold:
        return True

    # 第二层：剩余内容仍超阈值时生成摘要。
    state.messages = compact_messages(state.messages, config)
    return True
