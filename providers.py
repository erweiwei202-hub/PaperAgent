"""nano claude 的多模型提供方适配。

支持的提供方：
  anthropic  — Claude（claude-opus-4-6、claude-sonnet-4-6 等）
  openai     — GPT（gpt-4o、o3-mini 等）
  gemini     — Google Gemini（gemini-2.0-flash、gemini-1.5-pro 等）
  kimi       — Moonshot AI（moonshot-v1-8k/32k/128k）
  qwen       — 阿里云百炼（qwen-max、qwen-plus 等）
  zhipu      — 智谱 GLM（glm-4、glm-4-plus 等）
  deepseek   — DeepSeek（deepseek-chat、deepseek-reasoner 等）
  ollama     — 本地 Ollama（llama3.3、qwen2.5-coder 等）
  lmstudio   — 本地 LM Studio（已加载的模型）
  custom     — 任意兼容 OpenAI 接口的服务

模型名格式：
  "claude-opus-4-6"          自动识别为 anthropic
  "gpt-4o"                   自动识别为 openai
  "ollama/qwen2.5-coder"     显式指定提供方前缀
  "custom/my-model"          使用配置中的 custom_base_url
"""
from __future__ import annotations

import json
from collections.abc import Generator

# ── 模型提供方注册表 ──────────────────────────────────────────────────────

PROVIDERS: dict[str, dict] = {
    "anthropic": {
        "type":       "anthropic",
        "api_key_env": "ANTHROPIC_API_KEY",
        "context_limit": 200000,
        "models": [
            "claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5-20251001",
            "claude-opus-4-5", "claude-sonnet-4-5",
            "claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022",
        ],
    },
    "openai": {
        "type":       "openai",
        "api_key_env": "OPENAI_API_KEY",
        "base_url":   "https://api.openai.com/v1",
        "context_limit": 128000,
        "models": [
            "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
            "gpt-4.1", "gpt-4.1-mini", "gpt-4o", "gpt-4o-mini",
        ],
    },
    "gemini": {
        "type":       "openai",
        "api_key_env": "GEMINI_API_KEY",
        "base_url":   "https://generativelanguage.googleapis.com/v1beta/openai/",
        "context_limit": 1000000,
        "models": [
            "gemini-2.5-pro-preview-03-25",
            "gemini-2.0-flash", "gemini-2.0-flash-lite",
            "gemini-1.5-pro", "gemini-1.5-flash",
        ],
    },
    "kimi": {
        "type":       "openai",
        "api_key_env": "MOONSHOT_API_KEY",
        "base_url":   "https://api.moonshot.cn/v1",
        "context_limit": 128000,
        "models": [
            "moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k",
            "kimi-latest",
        ],
    },
    "qwen": {
        "type":       "openai",
        "api_key_env": "DASHSCOPE_API_KEY",
        "base_url":   "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "context_limit": 1000000,
        "models": [
            "qwen-max", "qwen-plus", "qwen-turbo", "qwen-long",
            "qwen2.5-72b-instruct", "qwen2.5-coder-32b-instruct",
            "qwq-32b",
        ],
    },
    "zhipu": {
        "type":       "openai",
        "api_key_env": "ZHIPU_API_KEY",
        "base_url":   "https://open.bigmodel.cn/api/paas/v4/",
        "context_limit": 128000,
        "models": [
            "glm-4-plus", "glm-4", "glm-4-flash", "glm-4-air",
            "glm-z1-flash",
        ],
    },
    "deepseek": {
        "type":       "openai",
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url":   "https://api.deepseek.com",
        "context_limit": 64000,
        "models": [
            "deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro", "deepseek-v4-flash-vision-exp",
        ],
    },
    "ollama": {
        "type":       "openai",
        "api_key_env": None,
        "base_url":   "http://localhost:11434/v1",
        "api_key":    "ollama",
        "context_limit": 128000,
        "models": [
            "llama3.3", "llama3.2", "phi4", "mistral", "mixtral",
            "qwen2.5-coder", "deepseek-r1", "gemma3",
        ],
    },
    "lmstudio": {
        "type":       "openai",
        "api_key_env": None,
        "base_url":   "http://localhost:1234/v1",
        "api_key":    "lm-studio",
        "context_limit": 128000,
        "models": [],   # 取决于已加载的模型，无法预先固定。
    },
    "custom": {
        "type":       "openai",
        "api_key_env": "CUSTOM_API_KEY",
        "base_url":   None,   # 从 config["custom_base_url"] 读取。
        "context_limit": 128000,
        "models": [],
    },
}

# 每百万 Token 的估算费用，未知模型按 0 计算。
COSTS = {
    "claude-opus-4-6":          (15.0, 75.0),
    "claude-sonnet-4-6":        (3.0,  15.0),
    "claude-haiku-4-5-20251001": (0.8,  4.0),
    "gpt-5.6-sol":              (4.0,  20.0),
    "gpt-5.6-terra":            (2.0,  12.0),
    "gpt-5.6-luna":             (0.2,   1.2),
    "gpt-4o":                   (2.5,  10.0),
    "gpt-4o-mini":              (0.15,  0.6),
    "o3-mini":                  (1.1,   4.4),
    "gemini-2.0-flash":         (0.075, 0.3),
    "gemini-1.5-pro":           (1.25,  5.0),
    "gemini-2.5-pro-preview-03-25": (1.25, 10.0),
    "moonshot-v1-8k":           (1.0,   3.0),
    "moonshot-v1-32k":          (2.4,   7.0),
    "moonshot-v1-128k":         (8.0,  24.0),
    "qwen-max":                 (2.4,   9.6),
    "qwen-plus":                (0.4,   1.2),
    "deepseek-chat":            (0.27,  1.1),
    "deepseek-reasoner":        (0.55,  2.19),
    "glm-4-plus":               (0.7,   0.7),
}

# 根据模型名前缀自动选择提供方。
_PREFIXES = [
    ("claude-",       "anthropic"),
    ("gpt-",          "openai"),
    ("o1",            "openai"),
    ("o3",            "openai"),
    ("gemini-",       "gemini"),
    ("moonshot-",     "kimi"),
    ("kimi-",         "kimi"),
    ("qwen",          "qwen"),  # 匹配 qwen-max、qwen2.5- 等模型。
    ("qwq-",          "qwen"),
    ("glm-",          "zhipu"),
    ("deepseek-",     "deepseek"),
    ("llama",         "ollama"),
    ("mistral",       "ollama"),
    ("phi",           "ollama"),
    ("gemma",         "ollama"),
]


def detect_provider(model: str) -> str:
    """根据模型名返回提供方。
    支持显式 `provider/model` 格式，也可以根据模型名前缀自动识别。
    """
    if "/" in model:
        return model.split("/", 1)[0] # 1为分割次数
    for prefix, pname in _PREFIXES:
        if model.lower().startswith(prefix):
            return pname
    return "openai"   # 未识别时使用默认提供方。


def bare_model(model: str) -> str:
    """移除模型名中显式指定的提供方前缀（如有）。"""
    return model.split("/", 1)[1] if "/" in model else model


def get_api_key(provider_name: str, config: dict) -> str:
    prov = PROVIDERS.get(provider_name, {})
    # 第一步：查配置字典，例如 config["kimi_api_key"]。
    cfg_key = config.get(f"{provider_name}_api_key", "")
    if cfg_key:
        return cfg_key
    # 第二步：查环境变量。
    env_var = prov.get("api_key_env")
    if env_var:
        import os
        return os.environ.get(env_var, "")
    # 第三步：本地提供方使用内置默认值。
    return prov.get("api_key", "")


def calc_cost(model: str, in_tok: int, out_tok: int) -> float:
    ic, oc = COSTS.get(bare_model(model), (0.0, 0.0))
    return (in_tok * ic + out_tok * oc) / 1_000_000


# ── 工具参数声明转换 ──────────────────────────────────────────────────────

def tools_to_openai(tool_schemas: list) -> list:
    """将 Anthropic 工具声明转换为 OpenAI 函数调用格式。"""
    return [
        {
            "type": "function",
            "function": {
                "name":        t["name"],
                "description": t["description"],
                "parameters":  t["input_schema"],
            },
        }
        for t in tool_schemas
    ]


# ── 消息格式转换 ─────────────────────────────────────────────────────────
#
# 内部统一消息格式：
#   {"role": "user",      "content": "text"}
#   {"role": "assistant", "content": "text", "tool_calls": [
#       {"id": "...", "name": "...", "input": {...}}
#   ]}
#   {"role": "tool", "tool_call_id": "...", "name": "...", "content": "..."}

# Anthropic 消息格式：
#   {"role": "user",      "content": "..." | [
#       {"type": "tool_result", "tool_use_id": "...", "content": "..."}]
#   }
#   {"role": "assistant", "content": [
#       {"type": "text", "text": "我来读文件"},
#       {"type": "tool_use", "id": "call_1", "name": "Read", "input": {...}}
#   ]}

def messages_to_anthropic(messages: list) -> list:
    """将内部统一消息转换为 Anthropic API 格式。"""
    '''
    Anthropic 的 API :
    user 消息：内容是字符串，工具结果必须放在 user 消息里作为tool_result 块数组
    assistant 消息：块数组，可以是 text 块，也可以是 tool_use 块
    
    '''
    result = []
    i = 0
    while i < len(messages):
        m = messages[i]
        role = m["role"]

        if role == "user":
            result.append({"role": "user", "content": m["content"]})
            i += 1

        elif role == "assistant":
            blocks = []
            text = m.get("content", "")
            if text:
                blocks.append({"type": "text", "text": text})
            for tc in m.get("tool_calls", []):
                blocks.append({
                    "type":  "tool_use",
                    "id":    tc["id"],
                    "name":  tc["name"],
                    "input": tc["input"],
                })
            result.append({"role": "assistant", "content": blocks})
            i += 1

        elif role == "tool":
            # 将连续的工具结果归入同一条用户消息。
            tool_blocks = []
            while i < len(messages) and messages[i]["role"] == "tool":
                t = messages[i]
                tool_blocks.append({
                    "type":        "tool_result",
                    "tool_use_id": t["tool_call_id"],
                    "content":     t["content"],
                })
                i += 1
            result.append({"role": "user", "content": tool_blocks})

        else:
            i += 1

    return result

# OpenAI 消息格式：
#     {"role": "user", "content": "..." }
#     {"role": "assistant", "content": "..."| None, "tool_calls": [
#        {"id": "...", "type": "function", "function": {"name": "...", "arguments": {"arg1":"...", }}},
#        ]
#     }
#     {"role": "tool", "tool_call_id": "...", "content": "..."}

def messages_to_openai(messages: list) -> list:
    """将内部统一消息转换为 OpenAI API 格式。"""
    result = []
    for m in messages:
        role = m["role"]

        if role == "user":
            result.append({"role": "user", "content": m["content"]})

        elif role == "assistant":
            msg: dict = {"role": "assistant", "content": m.get("content") or None}
            tcs = m.get("tool_calls", [])
            if tcs:
                msg["tool_calls"] = [
                    {
                        "id":   tc["id"],
                        "type": "function",
                        "function": {
                            "name":      tc["name"],
                            "arguments": json.dumps(tc["input"], ensure_ascii=False),
                        },
                    }
                    for tc in tcs
                ]
            result.append(msg)

        elif role == "tool":
            result.append({
                "role":         "tool",
                "tool_call_id": m["tool_call_id"],
                "content":      m["content"],
            })

    return result


# ── 流式输出适配器 ────────────────────────────────────────────────────────

class TextChunk:
    def __init__(self, text): self.text = text

class ThinkingChunk:
    def __init__(self, text): self.text = text

class AssistantTurn:
    """保存模型整轮输出的文本和工具调用。"""
    def __init__(self, text, tool_calls, in_tokens, out_tokens, *, usage_reported=True):
        self.text        = text
        self.tool_calls  = tool_calls   # 包含 id、name、input 字段的字典列表。
        self.in_tokens   = in_tokens
        self.out_tokens  = out_tokens
        self.usage_reported = usage_reported


def stream_anthropic(
    api_key: str,
    model: str,
    system: str,
    messages: list,
    tool_schemas: list,
    config: dict,
) -> Generator:
    """从 Anthropic API 读取流，先产出文本或思考片段，最后产出整轮结果 `AssistantTurn`。"""
    import anthropic as _ant
    client = _ant.Anthropic(api_key=api_key)

    kwargs = {
        "model":      model,
        "max_tokens": config.get("max_tokens", 8192),
        "system":     system,
        "messages":   messages_to_anthropic(messages),
        "tools":      tool_schemas,
    }
    if config.get("thinking"):
        kwargs["thinking"] = {
            "type":          "enabled",
            "budget_tokens": config.get("thinking_budget", 10000),
        }

    tool_calls = []
    text       = ""

    with client.messages.stream(**kwargs) as stream: # **dict : 解包
    # 进入时打开流 退出时自动关闭
        for event in stream:
            etype = getattr(event, "type", None)
            if etype == "content_block_delta":
                delta = event.delta
                dtype = getattr(delta, "type", None)
                if dtype == "text_delta":
                    text += delta.text
                    yield TextChunk(delta.text)
                elif dtype == "thinking_delta":
                    yield ThinkingChunk(delta.thinking)

        final = stream.get_final_message()
        for block in final.content:
            if block.type == "tool_use":
                tool_calls.append({
                    "id":    block.id,
                    "name":  block.name,
                    "input": block.input,
                })

        yield AssistantTurn(
            text, tool_calls,
            final.usage.input_tokens + (final.usage.cache_creation_input_tokens or 0)
            + (final.usage.cache_read_input_tokens or 0),
            final.usage.output_tokens,
        )


def stream_openai_compat(
    api_key: str,
    base_url: str,
    model: str,
    system: str,
    messages: list,
    tool_schemas: list,
    config: dict,
) -> Generator:
    """从 OpenAI 兼容 API 读取流，先产出文本片段，最后产出整轮结果 `AssistantTurn`。"""
    from openai import OpenAI
    client = OpenAI(api_key=api_key or "dummy", base_url=base_url)

    oai_messages = [{"role": "system", "content": system}] + messages_to_openai(messages)

    kwargs: dict = {
        "model":    model,
        "messages": oai_messages,
        "stream":   True,
    }
    if tool_schemas and not config.get("no_tools"):
        kwargs["tools"] = tools_to_openai(tool_schemas)
        # 只有 vLLM 启用了 --enable-auto-tool-choice 时才支持 auto，其他情况省略该参数。
        if not config.get("disable_tool_choice"):
            kwargs["tool_choice"] = "auto"
    if config.get("max_tokens"):
        token_parameter = (
            "max_completion_tokens"
            if model.startswith(("gpt-5", "gpt-6"))
            else "max_tokens"
        )
        kwargs[token_parameter] = config["max_tokens"]
    if model.startswith(("gpt-", "o1", "o3", "o4", "deepseek-")):
        kwargs["stream_options"] = {"include_usage": True}
    if "temperature" in config and not config.get("thinking"):
        kwargs["temperature"] = float(config["temperature"])
    if model.startswith("deepseek-v4-") or model == "deepseek-flash":
        thinking_enabled = bool(config.get("thinking", False))
        kwargs["extra_body"] = {
            "thinking": {"type": "enabled" if thinking_enabled else "disabled"}
        }
        if thinking_enabled:
            requested_effort = str(config.get("reasoning_effort", "high")).lower()
            kwargs["reasoning_effort"] = (
                requested_effort
                if requested_effort in {"low", "high", "max"}
                else "high"
            )

    text          = ""
    tool_buf: dict = {}   # index → {id, name, args_str} 表示第几个工具调用
    in_tok = out_tok = 0
    usage_reported = False

    stream = client.chat.completions.create(**kwargs)
    for chunk in stream:
        usage = getattr(chunk, "usage", None)
        if usage and usage.prompt_tokens is not None and usage.completion_tokens is not None:
            in_tok, out_tok = usage.prompt_tokens, usage.completion_tokens
            usage_reported = True
        if not chunk.choices:
            continue

        choice = chunk.choices[0]
        delta  = choice.delta

        if delta.content:
            text += delta.content
            yield TextChunk(delta.content)

        if delta.tool_calls:
            for tc in delta.tool_calls:
                idx = tc.index
                if idx not in tool_buf:
                    tool_buf[idx] = {"id": "", "name": "", "args": ""}
                if tc.id:
                    tool_buf[idx]["id"] = tc.id
                if tc.function:
                    if tc.function.name:
                        tool_buf[idx]["name"] += tc.function.name
                    if tc.function.arguments:
                        tool_buf[idx]["args"] += tc.function.arguments

    tool_calls = []
    for idx in sorted(tool_buf):
        v = tool_buf[idx]
        try: # 把同理的args（JSON字符串)解析为dict
            inp = json.loads(v["args"]) if v["args"] else {}
        except json.JSONDecodeError:
            inp = {"_raw": v["args"]}
        tool_calls.append({"id": v["id"] or f"call_{idx}", "name": v["name"], "input": inp})

    yield AssistantTurn(text, tool_calls, in_tok, out_tok, usage_reported=usage_reported)


def stream(
    model: str,
    system: str,
    messages: list,
    tool_schemas: list,
    config: dict,
) -> Generator:
    """流式模型调用的统一入口。
    根据模型名判断提供方，依次转发 `TextChunk`、`ThinkingChunk` 或 `AssistantTurn`。
    """
    provider_name = detect_provider(model) # 判断供应商
    model_name    = bare_model(model) # 去掉前缀
    prov          = PROVIDERS.get(provider_name, PROVIDERS["openai"])
    api_key       = get_api_key(provider_name, config) # 拿到key

    if prov["type"] == "anthropic": # 分派
        # 把生成器产出的每一个值原封不动地转发
        yield from stream_anthropic(api_key, model_name, system, messages, tool_schemas, config)
    else:
        import os as _os
        if provider_name == "custom":
            base_url = (config.get("custom_base_url")
                        or _os.environ.get("CUSTOM_BASE_URL", ""))
            if not base_url:
                raise ValueError(
                    "custom provider requires a base_url. "
                    "Set CUSTOM_BASE_URL env var or run: /config custom_base_url=http://..."
                )
        else:
            base_url = (config.get(f"{provider_name}_base_url")
                        or _os.environ.get(f"{provider_name.upper()}_BASE_URL")
                        or prov.get("base_url", "https://api.openai.com/v1"))
        yield from stream_openai_compat(
            api_key, base_url, model_name, system, messages, tool_schemas, config
        )
