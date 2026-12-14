"""nano-claude-code 的工具插件注册表。

统一管理工具定义、查找、声明导出和调用，并处理输出截断。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional
from tool_validation import ToolInputError, validate_tool_input


@dataclass
class ToolDef:
    """单个工具插件的定义。

    字段：
        name：工具的唯一标识符。
        schema：发送给 API 的 JSON Schema，含 name、description 和 input_schema。
        func：接收工具参数和运行配置，返回文本的可调用对象。
        read_only：工具是否始终不修改状态。
        concurrent_safe：工具是否可与其他工具并行执行。
    """
    name: str
    schema: Dict[str, Any]
    func: Callable[[Dict[str, Any], Dict[str, Any]], str]
    read_only: bool = False
    concurrent_safe: bool = False


# --------------- 内部状态 ---------------

_registry: Dict[str, ToolDef] = {}


# --------------- 公共接口 ---------------

def register_tool(tool_def: ToolDef) -> None:
    """注册工具，并覆盖已有的同名条目。"""
    _registry[tool_def.name] = tool_def


def get_tool(name: str) -> Optional[ToolDef]:
    """按名称查找工具，未注册时返回 `None`。"""
    return _registry.get(name)


def get_all_tools() -> List[ToolDef]:
    """按注册顺序返回全部工具。"""
    return list(_registry.values())


def get_tool_schemas(names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """返回供模型 API 使用的已注册工具声明。

    `names` 指定返回哪些工具及其顺序，默认 `None` 时返回全部。
    研究模式用此参数将提供给模型的工具限定为 `search_papers`、
    `retrieve_chunk` 等研究工具，编程工具仍可通过注册表调用。
    """
    if names is None:
        return [t.schema for t in _registry.values()]
    # 用names给定的顺序取，而不是遍历_registry再过滤——这样调用方传入的顺序
    # 会体现在最终发给模型的schema列表顺序里；名字在registry里不存在就跳过，
    # 不抛异常（比如白名单里手误写错名字，静默跳过好过整个请求失败）
    return [_registry[n].schema for n in names if n in _registry]


def execute_tool(
    name: str,
    params: Dict[str, Any],
    config: Dict[str, Any],
    max_output: int = 32000,
) -> str:
    """按工具名称分派执行。

    `params` 是工具输入，`config` 是运行配置。
    返回工具结果文本，超过 `max_output` 字符时会截断。
    """
    tool = get_tool(name)
    if tool is None:
        return f"Error: tool '{name}' not found."

    try:
        validate_tool_input(tool.schema, params)
        result = tool.func(params, config)
    except ToolInputError as exc:
        return f"Error: invalid arguments for tool '{name}': {exc}"
    except Exception as exc:
        return f"Error: tool '{name}' failed: {type(exc).__name__}: {exc}"

    if len(result) > max_output:
        first_half = max_output // 2
        last_quarter = max_output // 4
        truncated = len(result) - first_half - last_quarter
        result = (
            result[:first_half]
            + f"\n[... {truncated} chars truncated ...]\n"
            + result[-last_quarter:]
        )

    return result


def clear_registry() -> None:
    """移除所有已注册工具，供测试使用。"""
    _registry.clear()
