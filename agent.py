"""核心代理循环使用统一的消息格式，支持多个模型提供方的流式输出。"""
from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from typing import Any

from compaction import maybe_compact
from pipeline.trace import Timer, TurnTrace
from providers import AssistantTurn, TextChunk, ThinkingChunk, stream
from tool_registry import get_tool_schemas
from tools import execute_tool

RESEARCH_TOOL_NAMES = ("search_papers", "retrieve_chunk")

__all__ = [
    "RESEARCH_TOOL_NAMES",
    "AgentState",
    "PermissionRequest",
    "TextChunk",
    "ThinkingChunk",
    "ToolEnd",
    "ToolStart",
    "TurnDone",
    "run",
    "run_research",
]


@dataclass
class AgentState:
    """编程模式和研究模式共享的可变状态，与模型提供方无关。"""

    messages: list[dict[str, Any]] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    turn_count: int = 0
    # 追踪记录独立于消息保存，避免上下文压缩移除诊断历史。
    turn_traces: list[TurnTrace] = field(default_factory=list)
    semantic_state: dict[str, Any] = field(default_factory=dict)
    retrieval_state: dict[str, Any] = field(default_factory=dict)
    citations: list[str] = field(default_factory=list)
    research_memory: dict[str, Any] = field(default_factory=dict)
    memory_mode: str = "compressed"


@dataclass
class ToolStart:
    name: str
    inputs: dict[str, Any]


@dataclass
class ToolEnd:
    name: str
    result: str
    permitted: bool = True


@dataclass
class TurnDone:
    input_tokens: int
    output_tokens: int


@dataclass
class PermissionRequest:
    description: str
    granted: bool = False


# 接收模型的流式事件，并将工具结果加入同一轮会话，供模型继续处理。
def run(
    user_message: str,
    state: AgentState,
    config: dict[str, Any],
    system_prompt: str,
    tool_names: Sequence[str] | None = None,
    *,
    tool_executor: Callable[[str, dict], str] | None = None,
    stream_fn: Callable | None = None,
    max_tool_calls: int | None = None,
) -> Generator[object, None, None]:
    """运行一轮代理流程，可限定本轮实际执行的工具。

    `tool_names=None` 时沿用编程代理的工具范围。指定范围后，
    只向提供方发送该范围内的工具声明，每次调用也按同一范围校验后再执行。
    """
    allowed_tool_names = None if tool_names is None else tuple(dict.fromkeys(tool_names))
    if allowed_tool_names is not None and any(
        not isinstance(name, str) or not name for name in allowed_tool_names
    ):
        raise ValueError("tool_names must contain non-empty strings")

    if max_tool_calls is not None and (not isinstance(max_tool_calls, int) or max_tool_calls < 0):
        raise ValueError("max_tool_calls must be a nonnegative integer")
    state.messages.append({"role": "user", "content": user_message})
    trace = TurnTrace(turn_index=len(state.turn_traces), user_message=user_message)

    remaining = max_tool_calls
    while True:
        state.turn_count += 1
        assistant_turn: AssistantTurn | None = None
        if max_tool_calls is None:
            maybe_compact(state, config)

        schemas = get_tool_schemas(names=list(allowed_tool_names) if allowed_tool_names is not None else None)
        prompt = system_prompt
        if remaining == 0:
            schemas = []
            prompt += "\nTool budget exhausted. Return the final decision now."
        try:
            with Timer() as timer:
                for event in (stream_fn or stream)(
                    model=config["model"],
                    system=prompt,
                    messages=state.messages,
                    tool_schemas=schemas,
                    config=config,
                ):
                    if isinstance(event, (TextChunk, ThinkingChunk)):
                        yield event
                    elif isinstance(event, AssistantTurn):
                        assistant_turn = event
        except Exception as exc:
            trace.record(
                "assistant_turn",
                input=user_message,
                output=None,
                duration_ms=timer.elapsed_ms,
                started_at=timer.started_at,
                ended_at=timer.ended_at,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )
            trace.finish("error")
            state.turn_traces.append(trace)
            raise

        trace.record(
            "assistant_turn",
            input=user_message,
            output=assistant_turn.text if assistant_turn else None,
            duration_ms=timer.elapsed_ms,
            started_at=timer.started_at,
            ended_at=timer.ended_at,
            tool_calls=[call["name"] for call in assistant_turn.tool_calls] if assistant_turn else [],
        )

        if assistant_turn is None:
            break

        state.messages.append(
            {
                "role": "assistant",
                "content": assistant_turn.text,
                "tool_calls": assistant_turn.tool_calls,
            }
        )
        state.total_input_tokens += assistant_turn.in_tokens
        state.total_output_tokens += assistant_turn.out_tokens
        yield TurnDone(assistant_turn.in_tokens, assistant_turn.out_tokens)

        if not assistant_turn.tool_calls:
            break

        if remaining == 0:
            raise ValueError("model requested tools during the final tool-free turn")

        for tool_call in assistant_turn.tool_calls:
            name = str(tool_call.get("name", ""))
            inputs = tool_call.get("input", {})
            call_id = str(tool_call.get("id", ""))
            if not isinstance(inputs, dict):
                inputs = {"__invalid_input__": inputs}
            yield ToolStart(name, inputs)

            exhausted = remaining == 0
            if remaining is not None and remaining > 0:
                remaining -= 1
            if exhausted or (allowed_tool_names is not None and name not in allowed_tool_names):
                result = "Error: tool budget exhausted" if exhausted else f"Error: tool '{name}' is not available in this context"
                trace.record(
                    f"tool:{name}",
                    input=inputs,
                    output=result,
                    duration_ms=0.0,
                    permitted=False,
                    blocked_by_whitelist=not exhausted,
                    status="blocked",
                    error=result,
                )
                yield ToolEnd(name, result, permitted=False)
                state.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": result,
                    }
                )
                continue

            normalized_call = {"name": name, "input": inputs}
            permitted = _check_permission(normalized_call, config)
            if not permitted:
                request = PermissionRequest(description=_permission_desc(normalized_call))
                yield request
                permitted = request.granted

            with Timer() as timer:
                if permitted:
                    result = (tool_executor(name, inputs) if tool_executor is not None
                              else execute_tool(name, inputs, permission_mode="accept-all"))
                else:
                    result = "Denied: user rejected this operation"
            stage_status = "blocked" if not permitted else (
                "error" if result.startswith("Error:") else "ok"
            )
            trace.record(
                f"tool:{name}",
                input=inputs,
                output=result,
                duration_ms=timer.elapsed_ms,
                started_at=timer.started_at,
                ended_at=timer.ended_at,
                permitted=permitted,
                status=stage_status,
                error=result if stage_status != "ok" else None,
            )
            yield ToolEnd(name, result, permitted)
            state.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": result,
                }
            )

    trace.finish("degraded" if any(stage.status != "ok" for stage in trace.stages) else "ok")
    state.turn_traces.append(trace)


def run_research(
    user_message: str,
    state: AgentState,
    config: dict[str, Any],
    system_prompt: str,
    *,
    tool_executor: Callable[[str, dict], str] | None = None,
    stream_fn: Callable | None = None,
    max_tool_calls: int | None = None,
) -> Generator[object, None, None]:
    """使用固定的研究工具白名单运行一轮代理流程。"""
    return run(
        user_message,
        state,
        config,
        system_prompt,
        tool_names=RESEARCH_TOOL_NAMES,
        tool_executor=tool_executor, stream_fn=stream_fn, max_tool_calls=max_tool_calls,
    )


def _check_permission(tool_call: dict[str, Any], config: dict[str, Any]) -> bool:
    """判断当前权限模式是否自动批准这次工具调用。"""
    permission_mode = config.get("permission_mode", "auto")
    if permission_mode == "accept-all":
        return True
    if permission_mode == "manual":
        return False

    name = tool_call["name"]
    if name in (
        "Read",
        "Glob",
        "Grep",
        "WebFetch",
        "WebSearch",
        *RESEARCH_TOOL_NAMES,
    ):
        return True
    if name == "Bash":
        from tools import _is_safe_bash

        return _is_safe_bash(tool_call["input"].get("command", ""))
    return False


def _permission_desc(tool_call: dict[str, Any]) -> str:
    name = tool_call["name"]
    inputs = tool_call["input"]
    if name == "Bash":
        return f"Run: {inputs.get('command', '')}"
    if name == "Write":
        return f"Write to: {inputs.get('file_path', '')}"
    if name == "Edit":
        return f"Edit: {inputs.get('file_path', '')}"
    return f"{name}({list(inputs.values())[:1]})"
