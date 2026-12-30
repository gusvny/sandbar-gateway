# GitHub Copilot provider for sandbar-gateway

sandbar-gateway can serve GitHub Copilot models over the gateway's normal OpenAI-compatible `POST /v1/chat/completions` endpoint while holding short-lived Copilot OAuth access tokens itself. Agents (including sandbar's `rpi-ai` `openai_completions` client) see nothing Copilot-specific: they use a gateway-issued task token, and the gateway supplies the Copilot bearer token, headers, API origin and upstream wire protocol per model.

This provider was built **offline** against `@earendil-works/pi-ai` 1.12.0's implementation (`github-copilot.js`, `device-code.js`, `github-copilot-headers.js`, `openai-completions.js`, `anthropic-messages.js`, `openai-responses*.js`), with local mock-server tests only. It was **not** tested against live GitHub/Copilot endpoints yet. Read "Assumptions to verify on the first live run" below before trusting a model with real work.

## 1. Build the binary

On the company computer (macOS or Windows), from the `sandbar-gateway` repository worktree that contains `kind = "copilot"`:

```sh
cargo build --release
# binary: target/release/sandbar-gateway
```

You can either invoke that binary directly (the commands below write `sandbar-gateway`, so use the full path `./target/release/sandbar-gateway` or put it on `PATH`) or use a sandbar release build that already includes this gateway binary. Check which gateway binary sandbar itself launches: sandbar starts `sandbar-gateway` for its model gateway, so the running `serve` process must be this build before `copilot/...` models can serve traffic.

No GitHub token is stored in `model-gateway.toml`. `kind = "copilot"` providers **reject** `api_key` and `api_key_env` in configuration.

## 2. Where credentials live and file permissions

- Default credentials path: **`copilot-oauth.json` in the same directory as the gateway TOML file** that declares the provider (`<config parent>/copilot-oauth.json`). When `--config` is not passed to a CLI subcommand, the fallback is `<state-dir>/copilot-oauth.json` (or a custom `credentials_file` on the `[[provider]]` table).
- For sandbar's gateway TOML — typically `$H/secrets/model-gateway.toml` (inside sandbar's data directory) — passing `--config <path-to-model-gateway.toml>` to every `copilot` CLI command makes `login` write `<that directory>/copilot-oauth.json` and makes the running gateway read **that exact same file** automatically. If you omit `--config` on the CLI, point `--state-dir` or `credentials_file` at the same file so CLI and gateway agree.
- The file format is versioned (`"version": 1`) and contains:
  - `domain` / optional `enterprise_domain`, `client_id` (public OAuth client id `Iv1.b507a08c87ecfe98`, scope `read:user` by default).
  - `refresh`: the long-lived GitHub OAuth token (`ghu_...`) obtained from the device flow. Refreshing the Copilot access token **never overwrites or clears `refresh`**.
  - `access`: the current Copilot API access token.
  - `expires_at_unix`: integer unix expiry seconds from `/copilot_internal/v2/token`. The safe refresh deadline is `expires_at_unix - 300` (5-minute safety margin, matching pi-ai's `- 5 * 60 * 1000` ms).
- Writes are atomic (temp file in the same directory + rename). On Unix the parent directory is created private (`0700` mode on creation) and the file is `0600` (`chmod 600` verified after rename). Token values are never logged; upstream error bodies echoed back are redacted of known token values before being included in error strings.
- Refresh is single-flight per canonical credentials path (an in-process async mutex plus an interprocess `.lock` file and a disk re-read under the lock). Concurrent requests with an expired access token cause **one** token exchange, and a concurrent CLI refresh is picked up from disk instead of clobbered.
- On an upstream HTTP **401** (before streaming starts), the gateway force-refreshes once under the same lock and retries the upstream request once. Only if the retry is also 401 does the normal `authentication` classification apply.

## 3. Exact commands (run on the company computer)

Let `CFG` be the full path to sandbar's `model-gateway.toml` (for example `~/Library/Application Support/<sandbar dir>/secrets/model-gateway.toml` — use the real path on your machine). If the file does not yet have a `kind = "copilot"` `[[provider]]` section, `login` still works with sensible defaults and writes the credentials file next to `CFG`.

### a) Login (GitHub OAuth device flow)

```sh
sandbar-gateway copilot login --config <path-to-model-gateway.toml>
# GitHub Enterprise domain (OAuth device endpoints use https://<domain>/login/...):
sandbar-gateway copilot login --config <path-to-model-gateway.toml> --domain <github-enterprise-domain>
```

The CLI prints the verification URL and user code in plain text, waits for you to authorize, polls through `authorization_pending` and `slow_down`, exchanges the GitHub token for a Copilot access token, saves `copilot-oauth.json` (`0600`), and then calls `GET {origin}/models` to print a summary (total models, picker-enabled chat models with `id`, `name`, `model_picker_enabled`, `policy.state` and capability hints) plus policy states.

Flags:
- `--no-probe`: skip the `/models` fetch after saving credentials.
- `--enable-unconfigured-policies`: **explicit opt-in only.** By default `login` never mutates model policies. With this flag it enables policy on models whose `/models` policy state is `unconfigured`.

### b) List models and policy states

```sh
sandbar-gateway copilot models --config <path-to-model-gateway.toml>
sandbar-gateway copilot models --config <path-to-model-gateway.toml> --json
```

Loads or refreshes the access token automatically, fetches `GET {origin}/models` (with `Accept: application/json`, `X-GitHub-Api-Version: 2026-06-01` and the Copilot headers), and prints a table or JSON with `id`, name, `model_picker_enabled`, `policy.state` and capability type. Both `{ "data": [...] }` and a bare JSON array are accepted by the parser.

### c) Enable a model policy (explicit, one model)

Some models are listed with `policy.state = "unconfigured"` and cannot be called until enabled on the seat:

```sh
sandbar-gateway copilot policy <model-id> --enable --config <path-to-model-gateway.toml>
```

Uses the exact pi-ai policy endpoint (`POST {copilot-api-origin}/models/{model-id}/policy`, JSON body `{"state":"enabled"}`, headers `openai-intent: chat-policy` and `x-interaction-type: chat-policy`) and prints the resulting state.

### d) Probe models (tiny real requests, offline-independent from sandbar)

Probe reuses the exact same request-building and upstream-sending code as `serve` (`copilot::send_plan` + `translate_copilot_response`), so what probe proves is what the proxy sends.

```sh
sandbar-gateway copilot probe --config <path-to-model-gateway.toml> \
  --model <id> [--model <id2> ...] --try-apis --tools \
  --emit-config copilot-provider.toml
```

- `--model` is repeatable and accepts comma-separated ids (`--model a,b`).
- Each probe sends `"Reply with exactly: OK"` with `max_tokens = 32` and `stream: true`. With `--tools` it also sends one tiny tool-calling probe (`get_weather`) and verifies the streamed `tool_calls` round-trip and JSON `arguments`.
- `--try-apis`: if a model fails on its configured `model_apis` entry (default `completions`) with a **4xx** model/protocol error, automatically tries the other protocols in pi-ai bridge order (`completions` -> `messages` -> `responses` for the remaining candidates) and reports which protocol(s) worked. For example a Claude model that returns 4xx on chat completions will be retried against `/v1/messages` (and `/responses` if needed).
- Concurrency is capped at 3 in-flight model probes with a 200 ms gap after each, to stay polite on seat rate limits.
- Output per model: working protocol, HTTP status, latency ms, stream ok, tool_calls ok (with `--tools`), finish reason, short text snippet and a short classified failure reason on failure. At the end it prints `/models` policy states (and the exact `policy ... --enable` command for `unconfigured` ones) plus a ready-to-paste `[[provider]]` block with `kind = "copilot"`, `base_url`, `models`, proven `model_apis`, `vision_models` (from catalog vision capability when present) and `thinking_format = "openai"`. `--emit-config <path>` also writes that block to a file.
- `--enable-policies` (optional, default off) enables unconfigured policies for the selected models before probing.
- `--all-chat` probes every picker-enabled `chat` model in `/models`. **Quota caution:** `--all-chat` opts into sending tiny (32-token) requests to many models on your seat in one run — run it deliberately, and prefer a few `--model` ids first. Passing neither `--model` nor `--all-chat` is an error.

## 4. Example provider configuration

Merge the block printed by `copilot probe --emit-config` into `model-gateway.toml` (or write it yourself and let `probe` refine `model_apis`). A complete example:

```toml
[[provider]]
name = "copilot"
kind = "copilot"
base_url = "auto"          # "auto" (default when omitted): use token proxy-ep host, fallback individual origin
models = ["claude-sonnet-4.6", "gpt-5.2"]
model_apis = { "claude-sonnet-4.6" = "messages", "gpt-5.2" = "responses" }
vision_models = ["claude-sonnet-4.6"]
thinking_format = "openai"
# Optional overrides (defaults match pi-ai 1.12.0 COPILOT_HEADERS and OAuth settings):
# credentials_file = "copilot-oauth.json"   # relative to this TOML's directory; default <dir>/copilot-oauth.json
# domain = "github.com"                     # or your GitHub Enterprise domain
# oauth_client_id = "Iv1.b507a08c87ecfe98"
# oauth_scope = "read:user"
# user_agent = "GitHubCopilotChat/0.35.0"
# editor_version = "vscode/1.107.0"
# editor_plugin_version = "copilot-chat/0.35.0"
# copilot_integration_id = "vscode-chat"
# max_output_tokens = 16384                 # optional per-provider output clamp
# stream_usage = "include_usage"            # default; applies to chat completions passthrough only
# Advanced / test endpoint overrides (only for mocks or special proxies):
# oauth_login_base = "https://github.com"    # default https://<domain>
# github_api_base = "https://api.github.com" # default https://api.github.com (https://api.<domain> for enterprise)
# copilot_api_base = "https://..."           # wins over token proxy-ep derivation; mainly for tests
# responses_omit_sampling = true            # strip temperature/top_p for Responses models that reject them
```

Rules and behavior:
- `model_apis` keys are the **upstream model id after `rename`**; unlisted models default to `"completions"`. Only `"completions"`, `"messages"`, and `"responses"` are allowed.
- Origin precedence per request: `copilot_api_base` (test override) > token `proxy-ep=proxy.<host>` derived origin (`https://api.<host>`) > `base_url` when non-empty and not `"auto"` > `https://api.individual.githubcopilot.com`.
- Upstream paths (no accidental `/v1` prefix): `completions` -> `{origin}/chat/completions`, `messages` -> `{origin}/v1/messages`, `responses` -> `{origin}/responses` (pi-ai's OpenAI client uses `baseURL = model.baseUrl` without `/v1`, and posts `/responses`).
- `rename` and provider-prefix stripping work exactly as for other providers: a caller asking for `copilot/<model>` (the provider-name pin) or a bare model id in `models` reaches upstream with the unprefixed/renamed id, never `copilot/...`.

## 5. Reload and verify on the running gateway

1. Merge the `[[provider]]` block into `model-gateway.toml` and reload the running gateway (no restart needed; `config` must not go `stale`):

```sh
curl -X POST http://<gateway-admin-addr>/admin/reload
curl http://<gateway-admin-addr>/admin/identity   # check the config field says "reloaded ..." and not "stale: ..."
```

2. Gateway proxy endpoints require a **gateway-issued task token** (not the Copilot token and not `api_key`), even for `GET /v1/models`. Issue one with `sandbar-gateway token issue --task <task> --project <project>` (or reuse sandbar's token if testing from inside a sandbar task) and call:

```sh
curl -H "Authorization: Bearer <gateway-token>" http://<proxy-addr>/v1/models
# Confirm both "copilot/<model>" and bare "<model>" entries are listed.

curl -X POST http://<proxy-addr>/v1/chat/completions \
  -H "Authorization: Bearer <gateway-token>" \
  -H "Content-Type: application/json" \
  -d '{"model":"copilot/<model>","stream":false,"messages":[{"role":"user","content":"Reply with exactly: OK"}]}'
```

`provider/model` pinning (`copilot/<model>`) is supported by the proxy (`Config::sources` splits `<provider>/<rest>` when `provider` names a configured provider), and `GET /v1/models` lists each configured provider's `copilot/<model>` route plus the bare model id.

3. Point one sandbar session at it to test a real agent turn:

```sh
sandbar session model <session-id> copilot/<model>
```

## 6. Limitations and what to check on first live use

Assumptions from pi-ai 1.12.0 to verify on first real run (we had no live Copilot access while building):
- `/models` JSON shape (`data` array, `model_picker_enabled`, `policy.state`, `capabilities.type` and `capabilities.supports.*`) and the policy endpoint path/payload (`{origin}/models/{id}/policy`, `{"state":"enabled"}`). The CLI is defensive, but check `copilot models --json` output against what you expect.
- Token `proxy-ep` substring format (`proxy-ep=proxy.<...>` separated by `;` or whitespace) and the derived `https://api.<host>` origin. Enterprise accounts sometimes fall back to `base_url` or `https://api.individual.githubcopilot.com` if a token has no `proxy-ep`; set `base_url` explicitly if your enterprise account needs a specific origin.
- Wire contracts for the three protocols: `{origin}/chat/completions`, `{origin}/v1/messages` (with `anthropic-version: 2023-06-01`), `{origin}/responses` (`store: false`, `max_output_tokens >= 16`, flat `function` tools, `call_id` round-trip). Run `copilot probe --try-apis --tools` first to find which protocol(s) your seat's models accept before routing sandbar traffic to them.
- Static Copilot client headers default to pi-ai's current values (`GitHubCopilotChat/0.35.0`, `Editor-Version: vscode/1.107.0`, `Editor-Plugin-Version: copilot-chat/0.35.0`, `Copilot-Integration-Id: vscode-chat`). If GitHub changes minimum client versions, override `user_agent`, `editor_version`, `editor_plugin_version` in TOML.

Protocol bridge limitations:
- **`/v1/messages` thinking is intentionally OMITTED (disabled).** Anthropic thinking blocks carry a cryptographic `signature` that must be echoed back on subsequent turns. Our downstream contract is plain OpenAI chat completions; `rpi-ai`'s `openai_completions` client does not round-trip Anthropic thinking signatures, and enabling thinking without signature echo breaks multi-turn tool calls on Anthropic. If upstream still emits `thinking_delta` events, the bridge passes them through as `delta.reasoning_content` so nothing panics, but no `thinking` block is requested.
- `/responses` requests do **not** send `include: ["reasoning.encrypted_content"]` (the bridge does not round-trip encrypted reasoning items), and maps `reasoning_effort` (except `"off"`) to `reasoning: {effort: ...}`. `reasoning_text` / `reasoning_summary_text` deltas are surfaced as `reasoning_content`.
- `call_id` / `tool_use.id` are used verbatim as OpenAI chat `tool_calls[].id` (never `fc_...` item ids), and streaming `tool_calls[].index` values are always consecutive `0, 1, 2...` even when upstream content block indices or Responses `output_index` values are non-contiguous or interleaved with text.

`X-Initiator` and billing / premium requests:
- Dynamic headers follow pi-ai: `X-Initiator` is `"user"` when the last message role is `user` (or `messages` is empty) and `"agent"` when the last role is `tool` or `assistant`; `Openai-Intent: conversation-edits` is always sent; `Copilot-Vision-Request: true` is sent when user or tool content contains an image part.
- GitHub's Copilot billing treats user-initiated vs agent-initiated requests differently for premium-request accounting (multi-turn agent tool loops marked `X-Initiator: agent` may be billed/counted differently from interactive turns, depending on model multiplier and your plan's rules). Watch your GitHub Copilot usage / premium-request dashboard on GitHub after the first few real tests to see how your seat is charged.
