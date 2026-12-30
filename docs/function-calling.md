# Function Calling and Tool Use

`nano-server` supports OpenAI-style function calling and structured outputs on `POST /v1/chat/completions` when started with `--jinja` (enabled by default). Implementation lives in [common/chat/chat.h](../common/chat/chat.h), [common/chat/parsers/qwen3-coder.cpp](../common/chat/parsers/qwen3-coder.cpp), [common/chat/chat-peg-parser.h](../common/chat/chat-peg-parser.h), and [common/chat/json-schema-to-grammar.h](../common/chat/json-schema-to-grammar.h).

## Supported Chat Formats

The runtime keeps only the two chat format paths needed for this engine (`enum common_chat_format` in `common/chat/chat.h`):

- `COMMON_CHAT_FORMAT_CONTENT_ONLY`: plain assistant text without tool parsing.
- `COMMON_CHAT_FORMAT_PEG_NATIVE`: PEG-based parsing and GBNF grammar generation for tool calls and reasoning extraction, dispatched through the Qwen3-Coder / Qwen4 dialect (`common_chat_is_qwen3_coder`, `common_chat_params_qwen3_coder`).

Supported Qwen4 / Qwen3-Coder behaviors:
- `<tool_call>` / `</tool_call>` preserved tokens and structured tool-call extraction (including parallel tool calls via `"parallel_tool_calls": true`).
- `<think>` / `</think>` reasoning extraction, including automatic detection of compact layout (`<think>...</think>` with no trailing blank-line separator, as used by Qwen4).
- JSON Schema enforcement for tool arguments and `response_format` via `json-schema-to-grammar`.
- Reasoning token budget enforcement via `common/sampling/reasoning-budget.cpp` and `--reasoning-budget` / `--reasoning-budget-message`.

## Relevant Server Flags

| Flag | Env Var | Notes |
|---|---|---|
| `--jinja` / `--no-jinja` | `NANO_ARG_JINJA` | Enables Jinja chat template rendering and tool-call parsing (default: enabled). |
| `--chat-template-file` | -- | Override template from GGUF metadata with a local `.jinja` file. |
| `-rea, --reasoning [on|off|auto]` | `NANO_ARG_REASONING` | Controls thinking mode passed to template (default: `auto`). |
| `--reasoning-effort LEVEL` | `NANO_ARG_REASONING_EFFORT` | Sets `reasoning_effort` template kwarg (`minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or `default`). |
| `--reasoning-format FORMAT` | `NANO_ARG_THINK` | `auto`, `none` (leave inline), `deepseek` (extract to `reasoning_content`), or `deepseek-legacy` (keep tags and extract). |
| `--reasoning-budget N` | `NANO_ARG_THINK_BUDGET` | Cap reasoning tokens (`-1` unrestricted, `0` immediate end, `N>0` budget; default: `-1`). |
| `--reasoning-budget-message MSG` | `NANO_ARG_THINK_BUDGET_MESSAGE` | Text injected before the end-of-thinking tag when `--reasoning-budget` triggers. |
| `--reasoning-preserve` / `--no-reasoning-preserve` | `NANO_ARG_REASONING_PRESERVE` | Preserve reasoning trace across full conversation history when template supports it (default: enabled). |

## Example Request

```bash
curl http://127.0.0.1:9931/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "qwen4",
        "messages": [
            {"role": "user", "content": "What is the weather in Lisbon?"}
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"}
                        },
                        "required": ["location"]
                    }
                }
            }
        ],
        "tool_choice": "auto",
        "parallel_tool_calls": false
    }'
```

## Caveats and Failure Modes

- **Template compatibility:** Tool calling depends on a Qwen3-Coder / Qwen4-compatible Jinja template exposing `<tool_call>` tags. Incompatible templates fall back to `COMMON_CHAT_FORMAT_CONTENT_ONLY` and will not populate `message.tool_calls`.
- **KV cache quantization:** Keep `-ctk q8_0 -ctv q8_0`. Aggressive quantization (such as `q4_0`) noticeably degrades JSON syntax and tool-call reliability.
- **Ambiguous regex patterns in raw schemas:** Schemas using unbounded patterns like `^.*$` can generate ambiguous grammars under raw string mode; the builder falls back to the underlying parser rule when `.*` is encountered.
- **Reasoning budget and streaming:** When `--reasoning-budget` stops a reasoning block early, the server injects the configured closing transition so the model still completes tool calls or final answers cleanly.
- **No built-in tool execution or MCP client:** `nano-server` parses and returns tool calls to the client; it does not execute shell commands, access files, or spawn MCP servers.
