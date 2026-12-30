# `nano-server` Developer Guide

Internal architecture notes for maintaining `tools/server/`. For end-user CLI flags and HTTP endpoints, see [README.md](README.md).

## Source Layout

| File(s) | Responsibility |
|---|---|
| `server.cpp` | Entrypoint (`main`), `server_signal_thread`, `ex_wrapper`, route registration (`3` routes), startup/shutdown lifecycle. |
| `server-http.{h,cpp}` | `cpp-httplib` wrapper, TCP/UNIX listener setup, readiness (`503`) middleware, bearer API-key auth, CORS/Host checks. |
| `server-routes.cpp` | Request handlers (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`). |
| `server-schema.{h,cpp}` | OpenAI-compatible JSON schema/request parsing and validation. |
| `server-chat.{h,cpp}` | Thin bridge into `common/chat/` templates and Qwen3-Coder/Qwen4 parsing. |
| `server-queue.{h,cpp}` | Thread-safe `server_queue` (HTTP -> engine) and `server_response` (engine -> HTTP) channels. |
| `server-task.{h,cpp}` | `server_task` / `server_task_result` definitions, sampling/grammar/reasoning task parameters. |
| `server-context.h`, `server-context-impl.h`, `server-context.cpp` | Single-threaded inference engine owner (`nano_context`, slots, model loading, checkpoints, prompt cache). |
| `server-loop.cpp` | Main `start_loop()` / `update_slots()` decode loop and task state machine. |
| `server-slot.h`, `server-slot-sched.{h,cpp}` | Per-sequence `server_slot` state and batch/prefix scheduling. |
| `server-spec.h` | DFlash2 speculative decoding integration plus `NANO_SPEC_TAPE` / `NANO_SPEC_TAPE_TEXT` replay hooks. |
| `server-common.{h,cpp}` | Shared JSON/UTF-8/tokenization/error-formatting helpers. |

## Request and Threading Architecture

```mermaid
graph TD
    Client["HTTP Client"] <--> HTTP["server_http_context (cpp-httplib workers)"]
    HTTP --> Routes["server_routes (JSON parse, Jinja, tokenize, error wrap)"]
    Routes -- "server_task" --> Queue["server_queue"]
    subgraph Engine ["Single-Threaded server_context"]
        Queue --> Slots["server_slot[] + server_slot_sched"]
        Slots --> Spec["server-spec.h (DFlash2 draft/verify)"]
        Spec --> Decode["nano_decode() (CUDA0 graph + MoE cache)"]
        Decode --> Resp["server_response"]
    end
    Resp --> Routes
```

### Thread Ownership Rules

- **HTTP worker threads (`server-http.cpp`, `server-routes.cpp`):** Perform JSON parsing, Jinja template rendering, tokenization, incremental tool-call/reasoning parsing, and JSON response serialization. Keep all JSON work off the inference thread.
- **Single inference thread (`server-context.cpp`, `server-loop.cpp`):** Owns `nano_context`, all `server_slot` objects, speculative state (`server-spec.h`), and prompt checkpoints. Never block this thread on network I/O or slow post-processing.
- **Signal thread (`server_signal_thread` in `server.cpp`):** Masks `SIGINT` and `SIGTERM` before spawning any other thread, then awaits signals with `sigwait`. The first signal triggers `ctx_server.terminate()` (unblocking `start_loop()` even while loading); a second signal calls `_exit(1)` immediately if shutdown hangs.

## Request Lifecycle

1. `server_http_context` applies CORS/Host validation, readiness check (`is_ready`, returning `503` except on `/health`), and optional bearer API-key auth.
2. `ex_wrapper` wraps every route handler so `std::invalid_argument` / `common_json_error` map to HTTP `400`, other exceptions map to HTTP `500`, and no exception escapes into `cpp-httplib`.
3. `server_routes` parses the OpenAI chat body into native C++ `server_task` fields, tokenizes the rendered Jinja prompt via `tokenize_chat_prompt()`, pushes it to `server_queue`, and listens via `server_res_generator`.
4. `update_slots()` schedules active slots, runs prompt prefill or DFlash2 speculative draft/verify via `server-spec.h`, invokes `nano_decode()`, samples tokens, and pushes `server_task_result` items to `server_response`.
5. `server_res_generator` converts incremental results to SSE or final JSON responses and cancels the task if `req.should_stop()` becomes true.

## Speculative Tape Hooks (`server-spec.h`)

For deterministic A/B benchmarking without draft-model nondeterminism:
- `NANO_SPEC_TAPE=<path>`: records or replays draft token tapes.
- `NANO_SPEC_TAPE_TEXT`: restricts tape replay to text-mode verification rounds.

Never leave these variables set in production server units.

## Maintainer Pitfalls

- **Route additions:** Register every route in `server_register_routes()` (`server.cpp`) wrapped in `ex_wrapper(...)`, and keep public unauthenticated endpoints limited strictly to `/health`.
- **Signal mask ordering:** Keep `server_signal_thread` constructed at the top of `main()` before `common_init()` or any thread creation so all workers inherit the blocked `SIGINT`/`SIGTERM` mask.
- **Do not pass raw JSON into `server_slot`:** Parse request fields into typed `server_task` structs in `server-routes.cpp` / `server-schema.cpp` so the inference loop stays allocation-light.
- **Avoid coupling HTTP workers to `nano_context`:** Read immutable model metadata via `meta` snapshot populated by `routes.update_meta(ctx_server)` after model load.
- **Keep `server-spec.h` graph-friendly:** Variable draft lengths rely on stable batch/shape keys matching the target's bounded CUDA graph cache (`<= 16` graphs). Avoid dynamic per-round allocations or host round trips inside the verify loop.
