from __future__ import annotations

import pytest

from tool_registry import (
    ToolDef,
    clear_registry,
    execute_tool,
    get_all_tools,
    get_tool,
    get_tool_schemas,
    register_tool,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    """隔离各测试，并在测试结束后恢复进程级注册表。"""
    original_tools = get_all_tools()
    clear_registry()
    yield
    clear_registry()
    for tool in original_tools:
        register_tool(tool)


def _make_echo_tool(name: str = "echo", read_only: bool = False) -> ToolDef:
    """构造一个简单的回显工具供测试使用。"""
    schema = {
        "name": name,
        "description": f"Echo tool ({name})",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "text to echo"},
            },
            "required": ["text"],
        },
    }

    def func(params: dict, config: dict) -> str:
        return params["text"]

    return ToolDef(
        name=name,
        schema=schema,
        func=func,
        read_only=read_only,
        concurrent_safe=True,
    )


# ------------------------------------------------------------------
# 注册和查找工具。
# ------------------------------------------------------------------

def test_register_and_get():
    tool = _make_echo_tool()
    register_tool(tool)
    result = get_tool("echo")
    assert result is not None
    assert result.name == "echo"


def test_get_unknown_returns_none():
    assert get_tool("no_such_tool") is None


# ------------------------------------------------------------------
# 列出所有已注册工具。
# ------------------------------------------------------------------

def test_get_all_tools_empty():
    assert get_all_tools() == []


def test_get_all_tools():
    register_tool(_make_echo_tool("a"))
    register_tool(_make_echo_tool("b"))
    names = [t.name for t in get_all_tools()]
    assert sorted(names) == ["a", "b"]


# ------------------------------------------------------------------
# 导出工具声明。
# ------------------------------------------------------------------

def test_get_tool_schemas():
    register_tool(_make_echo_tool("echo"))
    schemas = get_tool_schemas()
    assert len(schemas) == 1
    assert schemas[0]["name"] == "echo"


def test_get_tool_schemas_filtered_by_names():
    register_tool(_make_echo_tool("a"))
    register_tool(_make_echo_tool("b"))
    register_tool(_make_echo_tool("c"))

    schemas = get_tool_schemas(names=["c", "a"])
    # 按names给定的顺序返回，不是registry里的注册顺序
    assert [s["name"] for s in schemas] == ["c", "a"]


def test_get_tool_schemas_names_with_unknown_name_is_skipped():
    register_tool(_make_echo_tool("a"))
    schemas = get_tool_schemas(names=["a", "does_not_exist"])
    assert [s["name"] for s in schemas] == ["a"]


def test_get_tool_schemas_none_returns_all_backward_compatible():
    register_tool(_make_echo_tool("a"))
    register_tool(_make_echo_tool("b"))
    assert len(get_tool_schemas(names=None)) == 2
    assert len(get_tool_schemas()) == 2


# ------------------------------------------------------------------
# 执行工具。
# ------------------------------------------------------------------

def test_execute_tool():
    register_tool(_make_echo_tool())
    result = execute_tool("echo", {"text": "hello"}, config={})
    assert result == "hello"


def test_execute_unknown_tool():
    result = execute_tool("missing", {}, config={})
    assert "unknown" in result.lower() or "not found" in result.lower()


# ------------------------------------------------------------------
# 截断工具输出。
# ------------------------------------------------------------------

def test_output_truncation():
    def big_func(params: dict, config: dict) -> str:
        return "x" * 100

    tool = ToolDef(
        name="big",
        schema={"name": "big", "description": "big", "input_schema": {"type": "object", "properties": {}}},
        func=big_func,
        read_only=True,
        concurrent_safe=True,
    )
    register_tool(tool)

    result = execute_tool("big", {}, config={}, max_output=40)
    # 保留开头 20 个字符和末尾 10 个字符，中间插入省略标记。
    assert len(result) < 100
    assert "truncated" in result
    # 检查开头和末尾的保留部分均在结果中。
    assert result.startswith("x" * 20)
    assert result.endswith("x" * 10)


def test_no_truncation_when_within_limit():
    register_tool(_make_echo_tool())
    result = execute_tool("echo", {"text": "short"}, config={})
    assert result == "short"


# ------------------------------------------------------------------
# 重复注册会覆盖同名工具。
# ------------------------------------------------------------------

def test_duplicate_register_overwrites():
    register_tool(_make_echo_tool("dup"))

    def new_func(params: dict, config: dict) -> str:
        return "new"

    replacement = ToolDef(
        name="dup",
        schema={"name": "dup", "description": "new", "input_schema": {"type": "object", "properties": {}}},
        func=new_func,
        read_only=False,
        concurrent_safe=False,
    )
    register_tool(replacement)

    assert len(get_all_tools()) == 1
    result = execute_tool("dup", {}, config={})
    assert result == "new"
