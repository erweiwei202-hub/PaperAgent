"""测试 Token 估算、上下文上限、旧结果截短和消息分割点。"""

from __future__ import annotations

import os
import sys

# 确保项目根目录在 sys.path 中。
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from compaction import (
    estimate_tokens,
    find_split_point,
    get_context_limit,
    snip_old_tool_results,
)

# ── 测试 Token 数估算（estimate_tokens） ───────────────────────────────────


class TestEstimateTokens:
    def test_simple_messages(self):
        msgs = [
            {"role": "user", "content": "Hello world"},  # 11 个字符。
            {"role": "assistant", "content": "Hi there!"},  # 9 个字符。
        ]
        result = estimate_tokens(msgs)
        # (11 + 9) / 3.5 = 5.71 -> 5
        assert result == int(20 / 3.5)

    def test_empty_messages(self):
        assert estimate_tokens([]) == 0

    def test_empty_content(self):
        msgs = [{"role": "user", "content": ""}]
        assert estimate_tokens(msgs) == 0

    def test_tool_result_messages(self):
        msgs = [
            {
                "role": "tool",
                "tool_call_id": "abc",
                "name": "Read",
                "content": "x" * 350,
            },
        ]
        result = estimate_tokens(msgs)
        assert result == int(350 / 3.5)

    def test_structured_content(self):
        """测试内容是字典列表的情况，例如 Anthropic 的工具结果块。"""
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "id1", "content": "A" * 70},
                ],
            },
        ]
        result = estimate_tokens(msgs)
        # "tool_result" (11) + "id1" (3) + "A"*70 (70) = 84  -> 84/3.5 = 24
        assert result == int(84 / 3.5)

    def test_with_tool_calls(self):
        msgs = [
            {
                "role": "assistant",
                "content": "ok",
                "tool_calls": [
                    {"id": "c1", "name": "Bash", "input": {"command": "ls"}},
                ],
            },
        ]
        result = estimate_tokens(msgs)
        # 正文 ok 有 2 个字符，工具调用中的 c1 和 Bash 分别有 2 和 4 个，共 8 个。
        assert result == int(8 / 3.5)


# ── 测试上下文窗口上限（get_context_limit） ────────────────────────────────


class TestGetContextLimit:
    def test_anthropic(self):
        assert get_context_limit("claude-opus-4-6") == 200000

    def test_gemini(self):
        assert get_context_limit("gemini-2.0-flash") == 1000000

    def test_deepseek(self):
        assert get_context_limit("deepseek-chat") == 64000

    def test_openai(self):
        assert get_context_limit("gpt-4o") == 128000

    def test_qwen(self):
        assert get_context_limit("qwen-max") == 1000000

    def test_unknown_model_fallback(self):
        # 未知模型使用 OpenAI 的默认上下文上限 128000。
        assert get_context_limit("some-random-model-xyz") == 128000

    def test_explicit_provider_prefix(self):
        assert get_context_limit("ollama/llama3.3") == 128000


# ── 测试旧工具结果截短（snip_old_tool_results） ────────────────────────────


class TestSnipOldToolResults:
    def test_old_tool_results_get_truncated(self):
        long_content = "A" * 5000
        msgs = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "let me check", "tool_calls": []},
            {
                "role": "tool",
                "tool_call_id": "t1",
                "name": "Read",
                "content": long_content,
            },
            {"role": "user", "content": "thanks"},
            {"role": "assistant", "content": "you're welcome"},
            {"role": "user", "content": "bye"},
            {"role": "assistant", "content": "goodbye"},
            {"role": "user", "content": "wait"},
            {"role": "assistant", "content": "yes?"},
            {"role": "user", "content": "never mind"},
        ]
        result = snip_old_tool_results(msgs, max_chars=2000, preserve_last_n_turns=6)
        assert result is msgs  # 原列表已被直接修改。
        tool_msg = msgs[2]
        assert len(tool_msg["content"]) < 5000
        assert "snipped" in tool_msg["content"]

    def test_recent_tool_results_preserved(self):
        long_content = "B" * 5000
        msgs = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "ok", "tool_calls": []},
            {
                "role": "tool",
                "tool_call_id": "t1",
                "name": "Read",
                "content": long_content,
            },
        ]
        # 3 条消息全部落在 preserve_last_n_turns=6 的保留范围内。
        snip_old_tool_results(msgs, max_chars=2000, preserve_last_n_turns=6)
        assert msgs[2]["content"] == long_content  # 消息完整保留。

    def test_short_tool_results_not_touched(self):
        msgs = [
            {"role": "tool", "tool_call_id": "t1", "name": "Bash", "content": "short"},
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "user", "content": "d"},
            {"role": "user", "content": "e"},
            {"role": "user", "content": "f"},
        ]
        snip_old_tool_results(msgs, max_chars=2000, preserve_last_n_turns=6)
        assert msgs[0]["content"] == "short"

    def test_non_tool_messages_untouched(self):
        msgs = [
            {"role": "user", "content": "X" * 5000},
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "user", "content": "d"},
            {"role": "user", "content": "e"},
            {"role": "user", "content": "f"},
        ]
        snip_old_tool_results(msgs, max_chars=2000, preserve_last_n_turns=6)
        assert msgs[0]["content"] == "X" * 5000


# ── 测试消息分割点（find_split_point） ─────────────────────────────────────


class TestFindSplitPoint:
    def test_returns_reasonable_index(self):
        msgs = [
            {"role": "user", "content": "A" * 1000},
            {"role": "assistant", "content": "B" * 1000},
            {"role": "user", "content": "C" * 1000},
            {"role": "assistant", "content": "D" * 1000},
            {"role": "user", "content": "E" * 1000},
        ]
        idx = find_split_point(msgs, keep_ratio=0.3)
        # 消息长度相同且 keep_ratio 为 0.3 时，分割点应在索引 3 到 4 附近。
        assert 2 <= idx <= 4

    def test_single_message(self):
        msgs = [{"role": "user", "content": "hello"}]
        idx = find_split_point(msgs, keep_ratio=0.3)
        assert idx == 0

    def test_empty_messages(self):
        idx = find_split_point([], keep_ratio=0.3)
        assert idx == 0

    def test_split_preserves_recent(self):
        # 近期消息应包含约 30% 的 Token。
        msgs = [{"role": "user", "content": "X" * 100} for _ in range(10)]
        idx = find_split_point(msgs, keep_ratio=0.3)
        total = estimate_tokens(msgs)
        recent = estimate_tokens(msgs[idx:])
        # 近期部分应约占总量的 30%，允许少量偏差。
        assert recent >= total * 0.2
        assert recent <= total * 0.5
