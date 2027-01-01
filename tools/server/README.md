# `nano-server` HTTP Server Reference

`nano-server` is a single-model HTTP inference server built for `Qwen4-35B-A3B` (`UD-Q4_K_XL`) + official drafter `DFlash v9 Q4_K` (`dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf`, `Hf_Dflash2_V9`) on Linux with an NVIDIA RTX 4070 (`sm_89`) and `AVX2/AVX-VNNI` x86-64 CPU.

It listens on `http://127.0.0.1:9931` by default. It does **not** include built-in TLS, a web UI, router mode (multi-model management), multimodal/vision endpoints, embeddings, reranking, or an MCP/tool-execution runtime.

## Build

```bash
cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89-real \
    -DGGML_CUDA_FA_QUANTS="q8_0-q8_0;f16-f16" \
    -DGGML_CUDA_GRAPHS=ON

cmake --build build --target nano-server -j
```

Binary path: `./build/bin/nano-server`.

## Quickstart (200k Context)

```bash
./build/bin/nano-server \
    -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
    -md /path/to/dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf \
    -ctkd q8_0 -ctvd q8_0 \
    --spec-type draft-dflash2 \
    --spec-draft-n-max 7 \
    --spec-draft-p-path 0.4 \
    -c 204800 -b 512 -ub 512 -np 1 \
    -ctk q8_0 -ctv q8_0 -fa on --jinja \
    -cmoe \
    -lm dio -lzm off \
    --moe-cache-mib 7530 \
    --moe-cache-cpu-share 0.7 \
    -t 6 -tb 10
```

## Key CLI Options

### Model, Context, and Memory

| Flag | Env Var | Default / Notes |
|---|---|---|
| `-m, --model FNAME` | -- | Required target GGUF model path. |
| `-c, --ctx-size N` | `NANO_ARG_CTX_SIZE` | Context size (`204800` for target 200k config). |
| `-b, --batch-size N` | `NANO_ARG_BATCH` | Logical batch size. |
| `-ub, --ubatch-size N` | `NANO_ARG_UBATCH` | Physical batch size. |
| `-np, --parallel N` | `NANO_ARG_N_PARALLEL` | Number of server slots (`-1` auto; keep `1` at 200k on 12 GiB VRAM). |
| `-cb` / `-nocb` (`--cont-batching`) | `NANO_ARG_CONT_BATCHING` | Continuous batching (default: enabled). |
| `-ctk, --cache-type-k TYPE` | `NANO_ARG_CACHE_TYPE_K` | K cache quantization (keep `q8_0`). |
| `-ctv, --cache-type-v TYPE` | `NANO_ARG_CACHE_TYPE_V` | V cache quantization (keep `q8_0`). |
| `-fa, --flash-attn MODE` | `NANO_ARG_FLASH_ATTN` | FlashAttention mode (`on`). |
| `-lm, --load-mode MODE` | `NANO_ARG_LOAD_MODE` | `auto`, `none`, `mmap`, `mlock`, `mmap+mlock`, `dio` (use `dio` for target config). |
| `-lzm, --lazy-mode MODE` | `NANO_ARG_LAZY_MODE` | `auto` (> 4 GiB), `on`, or `off`. |
| `-cmoe, --cpu-moe` | `NANO_ARG_CPU_MOE` | Place routed MoE expert weights in host memory. |
| `-ncmoe, --n-cpu-moe N` | `NANO_ARG_N_CPU_MOE` | Place first `N` MoE layers in host memory. |
| `--no-host` | `NANO_ARG_NO_HOST` | Bypass pinned host buffer (disables in-graph MoE lookup). |
| `--moe-cache-mib N` | `NANO_ARG_MOE_CACHE_MIB` | Dedicated GPU MoE cache size in MiB (default: `0`). |
| `--moe-cache-cpu-share F` | `NANO_ARG_MOE_CACHE_CPU_SHARE` | Fraction (`0.0`-`1.0`) of misses not uploaded once cache is full (default: `0.00`; target: `0.7`). |
| `--cache-prompt` / `--no-cache-prompt` | `NANO_ARG_CACHE_PROMPT` | Prompt prefix caching (default: enabled). |
| `-cram, --cache-ram N` | `NANO_ARG_CACHE_RAM` | Host prompt-cache limit in MiB with Marconi FLOPs-per-byte eviction and atomic admission (default: `8192`, `0` disable, `-1` unlimited). |
| `-ctxcp, --ctx-checkpoints N` | `NANO_ARG_CTX_CHECKPOINTS` | Max context checkpoints per slot (default: `32`). |

### Speculative Decoding (DFlash2)

See [docs/speculative.md](../../docs/speculative.md) for full details.

| Flag | Env Var | Notes |
|---|---|---|
| `--spec-type TYPE` | `NANO_ARG_SPEC_TYPE` | `none` or `draft-dflash2` (auto-selected when `-md` points to a DFlash2 GGUF). |
| `-md, --spec-draft-model FNAME` | `NANO_ARG_SPEC_DRAFT_MODEL` | DFlash2 draft GGUF path (official: `dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf`). |
| `--spec-draft-n-max N` | `NANO_ARG_SPEC_DRAFT_N_MAX` | Max draft tokens (default: `7`, matching `DFlash v9`'s 8-token block). |
| `--spec-draft-n-min N` | `NANO_ARG_SPEC_DRAFT_N_MIN` | Minimum draft tokens (default: `0`). |
| `--spec-draft-n-ubatch N` | `NANO_ARG_SPEC_DRAFT_N_UBATCH` | Draft physical batch size (`0` = same as `--ubatch-size`). |
| `--spec-draft-p-path P` | `NANO_ARG_SPEC_DRAFT_P_PATH` | Truncate draft when cumulative path probability falls below `P` (default: `0.40`; `0` = off). |
| `--spec-draft-vocab-limit N` | `NANO_ARG_SPEC_DRAFT_VOCAB_LIMIT` | `FR-Spec` drafter LM-head vocabulary prefix limit keeping trailing special tokens (default: `131072`; `0` = off). |
| `--spec-draft-freelong N` | `NANO_ARG_SPEC_DRAFT_FREELONG` | Opt-in `FreeLong` distant-context token budget placed inside `DFlash2`'s `SWA = 2048` window at prefill end (default: `0` = off; typical `256`). |
| `--spec-draft-p-min P` | `NANO_ARG_SPEC_DRAFT_P_MIN` | Per-step minimum selector probability (default: `0.00`). |
| `--spec-draft-sampling MODE` | `NANO_ARG_SPEC_DRAFT_SAMPLING` | `greedy` (default) or `probabilistic`. |

### Chat, Tool Calling, and Reasoning

See [docs/function-calling.md](../../docs/function-calling.md) for details.

| Flag | Env Var | Notes |
|---|---|---|
| `--jinja` / `--no-jinja` | `NANO_ARG_JINJA` | Jinja chat templates & Qwen3-Coder/Qwen4 tool parser (default: enabled). |
| `--chat-template-file FNAME` | -- | Override model template with a local `.jinja` file. |
| `-rea, --reasoning [on\|off\|auto]` | `NANO_ARG_REASONING` | Enable/disable template thinking (default: `auto`). |
| `--reasoning-effort LEVEL` | `NANO_ARG_REASONING_EFFORT` | Template `reasoning_effort` kwarg (`default`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`). |
| `--reasoning-format FORMAT` | `NANO_ARG_THINK` | `auto`, `none`, `deepseek`, or `deepseek-legacy`. |
| `--reasoning-budget N` | `NANO_ARG_THINK_BUDGET` | Max thinking tokens (`-1` unrestricted, `0` immediate end; default: `-1`). |
| `--reasoning-budget-message MSG` | `NANO_ARG_THINK_BUDGET_MESSAGE` | Text injected before closing thinking tag on budget exhaustion. |
| `--reasoning-preserve` / `--no-reasoning-preserve` | `NANO_ARG_REASONING_PRESERVE` | Keep reasoning trace across conversation turns (default: enabled). |

### HTTP Listener, Auth, and CORS

| Flag | Env Var | Default / Notes |
|---|---|---|
| `--host HOST` | `NANO_ARG_HOST` | Comma-separated IPs or `.sock` paths (default: `127.0.0.1`). |
| `--port PORT` | `NANO_ARG_PORT` | TCP listen port (default: `9931`). |
| `--reuse-port` | `NANO_ARG_REUSE_PORT` | Set `SO_REUSEPORT` on listener socket. |
| `--api-key KEY` | -- | Comma-separated bearer API keys (default: none). |
| `--api-key-file FNAME` | `NANO_ARG_API_KEY_FILE` | File with one API key per line (`#` comments ignored). |
| `--cors-origins ORIGINS` | `NANO_ARG_CORS_ORIGINS` | Allowed origins CSV, `*`, or `localhost` (same-origin only; default: `*`). |
| `--cors-methods METHODS` | `NANO_ARG_CORS_METHODS` | Allowed CORS methods for `OPTIONS` preflight. |
| `--cors-headers HEADERS` | `NANO_ARG_CORS_HEADERS` | Allowed CORS headers for `OPTIONS` preflight. |
| `--cors-credentials` | `NANO_ARG_CORS_CREDENTIALS` | Control `Access-Control-Allow-Credentials`. |
| `-to, --timeout N` | `NANO_ARG_TIMEOUT` | HTTP read/write timeout in seconds (default: `3600`). |

## HTTP API Endpoints

All routes except `GET /health` require `Authorization: Bearer <key>` when API keys are configured and return `503` (`{"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}`) until the model finishes loading.

| Method & Path | Auth | Description |
|---|---|---|
| `GET /health` | Public | Readiness check. Returns `{"status":"ok"}` once loaded (`503` while loading). |
| `GET /v1/models` | API key | Returns OpenAI-compatible metadata (`{"object":"list","data":[...]}`) for the single loaded model. |
| `POST /v1/chat/completions` | API key | OpenAI-compatible chat completion (`messages`, `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, `reasoning_format`, `stream`). |

### Error Response Format

Errors follow the OpenAI error envelope:

```json
{
    "error": {
        "code": 400,
        "message": "Invalid filename",
        "type": "invalid_request_error"
    }
}
```

Status codes produced by `ex_wrapper` and middleware:
- `400`: invalid JSON, invalid argument, or bad request parameter.
- `401`: missing or invalid bearer API key.
- `500`: unhandled runtime exception.
- `503`: model is still loading.

### Example Calls

```bash
# Health check
curl http://127.0.0.1:9931/health

# OpenAI chat completion
curl http://127.0.0.1:9931/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "qwen4", "messages": [{"role": "user", "content": "Write a fib(n) function in Python."}], "max_tokens": 64, "temperature": 0.0}'
```

## Diagnostic Environment Variables

| Variable | Effect |
|---|---|
| `NANO_TRACE` | Verbose trace logging in model loader and server context. |
| `NANO_SERVER_SLOTS_DEBUG` | Debug logging for slot state transitions. |
| `NANO_SERVER_SLOTS_N_DIFF` | Override diff limit printed by slot debugging. |
| `NANO_MOE_CACHE_WARMUP` / `IN_GRAPH` / `DIRECT_IO` / `TRACE` | MoE cache behavior overrides (see [docs/moe-cache.md](../../docs/moe-cache.md)). |
| `NANO_SHARE_COMPUTE_BUFFERS` | `0` disables borrowing decode MoE banks from prefill scratch. |
| `NANO_SPEC_TAPE` / `NANO_SPEC_TAPE_TEXT` | Record or replay fixed speculative draft tapes for A/B tests. |
| `NANO_GDN_STATE_TYPE` | Override GDN recurrent state dtype (keep `F32` in normal operation). |
| `NANO_KV_CACHE_DEBUG` / `NANO_BATCH_DEBUG` / `NANO_GRAPH_RESULT_DEBUG` / `NANO_GRAPH_INPUT_DEBUG` | Low-level runtime debug dumps. |
| `GGML_SCHED_DEBUG` / `GGML_SCHED_DEBUG_REALLOC` / `GGML_NO_BACKTRACE` | GGML scheduler and crash-handling diagnostics. |

## Operational Pitfalls

- **No TLS built in:** Never expose `--host 0.0.0.0` directly without an external TLS reverse proxy and `--api-key`.
- **Single-model, tight-VRAM process:** Keep `-np 1` at `-c 204800` on a 12 GiB RTX 4070; concurrent GPU apps or higher `-np` risk OOM or graph eviction.
- **CORS default:** `--cors-origins` defaults to `*` and logs a warning if no API key is configured. Set `--cors-origins localhost` or an explicit origin list when serving browser clients.
- **Graceful shutdown:** First `SIGINT`/`SIGTERM` calls `terminate()` so the server drains and cleans up cleanly; a second signal exits immediately via `_exit(1)`.
