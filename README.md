# klava

_README file written by hands primarily_

Klava is a CLI tool for using code agents with any provider. Use Claude Code with your OpenAI-compatible provider. Make code agents more secure by filtering out leaked secret keys and cryptographic keys from your filesystem.

## Features

- **Fast & Lightweight**: Written in Rust with async I/O
- **Universal**: Works with any OpenAI-compatible API (OpenRouter, Qwen, Cloud.ru, local LLMs)
- **Security Guardrails**: Filters out leaked secret keys and cryptographic keys from your filesystem before sending requests to LLM APIs

## Installation

You can install klava from [pip](https://pypi.org/project/klava/),
[npm](https://www.npmjs.com/package/@zatsepin/klava),
[cargo](https://doc.rust-lang.org/cargo/getting-started/installation.html) or
[mise](https://github.com/jdx/mise)!

```bash
# Python (uvx and uv tool run it without a permanent install)
pip install klava
uv tool install klava
uvx klava --help

# Node (npx runs it without a permanent install)
npm install --global @zatsepin/klava
npx @zatsepin/klava --help

# Rust
cargo install klava --locked
mise use -g cargo:klava
```

Prebuilt binaries ship for linux x86_64/arm64 (glibc ≥ 2.17), macOS
(universal2: Intel + Apple Silicon) and Windows x86_64, so neither pip nor npm
needs a Rust toolchain. Alpine/musl and other platforms fall back to
`cargo install klava`.

Or you can build klava from source. You need to install rustup, clone the repository and then

```bash
cargo install --path . --locked
```

### Upgrading

`klava upgrade` detects how klava was installed — cargo, npm, uv, or pip —
prints the exact install command it would run, and asks once before running it
(`--yes` skips the prompt). `klava upgrade --check` only reports what is
available. An install done in any other way (a source build outside a package
manager, a manually placed binary) is left alone, with the documented commands
printed instead.

### Releasing (maintainers)

One command bumps `Cargo.toml [package]`, `pyproject.toml`, `npm/package.json`
and `CHANGELOG.md`, verifies they agree, commits and creates the tag:

```bash
bash scripts/release.sh 0.5.0 --notes "short release summary"
# push branch + tag to trigger the Woodpecker publish pipeline:
bash scripts/release.sh 0.5.0 --notes "short release summary" --push
```

Use `--dry-run` to preview, `--no-commit` to prepare files only, and
`--allow-dirty` if the tree already has deliberate changes. The Woodpecker
pipelines build and publish PyPI wheels/sdist and the npm platform packages per
agent OS; both registries skip files that already exist, so a re-run of the same
tag is safe.

### Launch AI Code Agent

The `launch` command starts the proxy server and launches an AI code agent with appropriate environment variables:

```bash
klava launch
klava launch claude
klava launch claude --provider ~deepseek/deepseek-flash-latest
klava launch claude --effort max
klava launch opencode
klava launch pi
klava launch freehand
```

The first run has no models yet: `klava launch` (or `klava providers add`)
opens the onboarding wizard, which logs in to a provider, lists its models,
checks the connection and writes the ones you pick.

`--provider <model>` uses that configured model for this launch.

Harnesses see the **real model names** (`~deepseek/deepseek-flash-latest`,
`glm-5.1`, …) — the proxy advertises them on `GET /v1/models` and each agent's
config lists them, so the model picker and the model label in the UI show what
actually answers. A request picks the model named in its body; a name that is
not configured falls back to the configured defaults.

`klava launch freehand` writes FreeHand's gateway configuration to
`$FREEHAND_HOME/config.json` (default `~/.freehand/config.json`) and starts
FreeHand through klava. It sets `gateway.api_base` to the proxy's `/v1`
endpoint, `gateway.api_key_env` to `KLAVA_GATEWAY_KEY`, the active klava model
and klava's configured reasoning effort, while preserving unrelated FreeHand
settings. FreeHand routes model names containing `claude-` through the
Anthropic Messages API, `gemini-` through Chat Completions and everything else
through the Responses API; all three are served by klava, and FreeHand's
`/model` picker lists klava's configured models from `/v1/models`. The launcher
exports `KLAVA_GATEWAY_KEY=klava` for FreeHand; when starting a configured
FreeHand yourself, export that variable (or save the same dummy key with
`freehand login --key-env KLAVA_GATEWAY_KEY`).

When several `[[models]]` entries share a name they form a pool. Pick how it is
used with `routing`:

| `routing`          | Behaviour                                                          |
| ------------------ | ------------------------------------------------------------------ |
| `"shuffle"` (default) | random entry per request — spreads load/cost across endpoints   |
| `"round_robin"`    | cycles through the pool in declaration order                       |
| `"first"`          | always the first entry (declaration order = failover priority)     |

Entries that cannot be used without a network round trip are skipped when
another member of the pool is usable: a `type = "klava"` entry while logged
out, a Qwen entry without a saved session, or an OpenAI-compatible entry whose
`api_key_name` variable is unset. With `"first"`, that means the first *usable*
entry. Startup readiness checks only the completion/reasoning defaults (plus
the search model when web search is actually on), so a custom OpenAI-compatible
setup keeps working — and starts without a login prompt — while Klava is logged
out or its API is unavailable.

#### Web search

`enable_websearch = true` (default) offers agents a `web_search` tool. Search
runs through the Klava gateway when a signed-in `type = "klava"` search model is
available. Without a gateway it can run directly:

- **CommandCode**: uses the same model entry's key and
  `https://api.commandcode.ai/v1/web-search` (Exa-backed);
- **Web fetch**: when a CommandCode search key is configured, the CLI also
  injects a `web_fetch` tool (`url`, optional `format`) and executes it through
  CommandCode's `/v1/web-fetch` route (`COMMANDCODE_WEB_FETCH_URL` overrides the
  derived URL). Results are fed back to the model in the same search loop;
- **OpenRouter**: sends the search plugin to the OpenRouter model itself;
- **Yandex**: uses `YANDEX_SEARCH_API_KEY` + `YANDEX_FOLDER_ID` (or the
  `search_yandex_*` config fields) against Yandex Search API v2.

`search_backend` selects `auto` (default), `gateway`, `openrouter`,
`commandcode` or `yandex`. `search_engine` still chooses the retrieval family
(`web_fast`, `web_deep`, `yandex`, ...), and synthesis uses a configured model
with no gateway required. A direct search is billed by the provider that
serves it, exactly like a normal chat request.

A no-gateway CommandCode setup:

```toml
completion_model = "cmd/deepseek"
reasoning_model = "cmd/deepseek"
enable_websearch = true
search_backend = "commandcode"   # or "auto"

[[models]]
name = "cmd/deepseek"
model = "deepseek/deepseek-v4.1-flash"
type = "openai-compatible"
base_url = "https://api.commandcode.ai/provider"
api_key_name = "CMD_API_KEY"
```

CommandCode's Provider API requires a per-conversation
`CommandCode-Session-Id` on chat, responses and messages endpoints. klava
derives one from the conversation's first user turn (or forwards the session
headers sent by coding agents) and sends it on requests to CommandCode or the
Klava gateway, including nested web-search synthesis calls.

#### Managed background service (Linux/systemd, macOS/launchd)

`klava launch` (and `klava up --daemon`) manage the proxy as a per-port
background service whenever a supported service manager is available:

- **Linux**: systemd user unit `klava-<port>.service` — auto-started at
  login, `Restart=always` on crash;
- **macOS**: launchd LaunchAgent `~/Library/LaunchAgents/klava-<port>.plist`
  — `RunAtLoad` at login, `KeepAlive` on crash.

In both cases the unit/plist is created on first use and kept up to date
(binary path, port, env keys), the service is started idempotently and
health-checked via `/health`, and each port is its own instance — so several
proxies can run side by side. A running instance is restarted when its
unit/plist changes, or when the binary or config file on disk is newer than
the proxy process, so an upgrade or a config edit never leaves it serving a
stale model table. Since the service takes over the port, agents started later
just reuse it — no per-session proxy spawn, no "proxy is dead" surprises.

```bash
klava status                                   # list managed instances
klava restart                                  # restart the proxy on the configured port
klava stop                                     # stop the proxy on the configured port
systemctl --user status klava-48017            # Linux: unit status
journalctl --user -u klava-48017 -f            # Linux: live proxy logs
launchctl list | grep klava                    # macOS: instance state
tail -f ~/Library/Logs/klava-48017.log         # macOS: live proxy logs
```

Pass `--no-service` to `klava launch` (or use plain `klava up`) to run a
short-lived child/foreground proxy instead — e.g. for CI or custom ports.
On Windows the managed service is not available yet; `klava up` keeps
working there.

#### Checking the proxy end to end

`klava check` verifies the local proxy before it tests any provider, because a
working upstream API does not mean the thing your agent talks to is working:

```
✓ proxy (~deepseek/deepseek-flash-latest) → http://127.0.0.1:48017 → 1217ms
  ✓ klava-48017.service is running
  ✓ something answers on http://127.0.0.1:48017
  ✓ proxy routed a completion: "verified"
```

The three layers are reported separately, so the failure names the fix:

| Layer   | What it proves                     | When it fails                                      |
| ------- | ---------------------------------- | -------------------------------------------------- |
| Service | the unit/agent is running          | `klava restart` (or `klava launch` if absent)      |
| Port    | the process answers `GET /health`  | wrong port, dead process, unit points elsewhere    |
| Routing | a real `POST /v1/chat/completions` | broken auth, hooks/extensions, upstream errors     |

Only the routing step decides success. The proxy probe runs before the
per-model upstream tests, so a dead proxy fails in milliseconds instead of
after the 30-second provider timeout. The command exits non-zero if any layer
fails.

Supported code agents:

| Agent      | Description    | Link                      |
| ---------- | -------------- | ------------------------- |
| `claude`   | Claude Code    | <https://code.claude.com> |
| `opencode` | OpenCode Agent | <https://opencode.ai/>    |
| `pi`       | Pi Agent       | <https://pi.dev>          |
| `freehand` | FreeHand Agent | <https://github.com/microsoft/FreeHand> |

### Configuration File Location

To find the config file path on your system, run:

```bash
klava config
```

Platform-specific config file locations:

- **Linux and macOS**: `~/.config/klava/config.toml`
- **Windows**: `%APPDATA%\klava\config\config.toml`

Set `KLAVA_CONFIG_FILE=/path/to/config.toml` to use another file (a second
profile, or a throwaway config for tests and CI).

#### Config file

```bash
klava providers add       # onboarding wizard: Klava, OpenRouter, Cloudflare, Qwen, custom
klava providers list      # what is configured, which model is the default
klava providers check     # one tiny completion per model
klava providers set       # choose the default model
klava providers remove m  # drop a model (all entries with that name)
```

The wizard writes self-contained `[[models]]` entries — each carries its own
connection (type, base URL, key), so the same name on two endpoints is a pool
and no global "active provider" switch exists:

```toml
port = 48017
verbose = false
completion_model = "~deepseek/deepseek-flash-latest"
reasoning_model = "~deepseek/deepseek-flash-latest"
reasoning_effort = "high"                # default when the client asks for none
reasoning_effort_cap = "max"             # clamp every request to this level
routing = "shuffle"                      # shuffle | round_robin | first
decide_model = "typesafe/jev-1.13"       # one entry; backend auto-detected

[[models]]
name = "~deepseek/deepseek-flash-latest"
type = "klava"                           # klava login, no key in the file
reasoning_effort = "max"                 # per-model override of the default

[[models]]
name = "~deepseek/deepseek-flash-latest"  # same name = pool with the entry above
type = "openai-compatible"
base_url = "https://openrouter.ai/api"
api_key_name = "OPENROUTER_API_KEY"

[[models]]
name = "glm-5.1"
type = "openai-compatible"
base_url = "https://foundation-models.api.cloud.ru"
api_key_name = "CLOUD_RU_KEY"

[[models]]
name = "deepseek-v4-flash"
type = "openai-compatible"
base_url = "https://chat.immers.cloud"
api_key_name = "IMMERSE_TOKEN"
chat_completions_path = "/v1/endpoints/generate/chat/completions"

[[models]]
name = "qwen3-coder-plus"
type = "qwen-code"
```

Notice: base_url should not include /v1 at the end!

#### Reasoning effort

`reasoning_effort` is the level sent upstream as `reasoning_effort`
(`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`). It exists
because most harnesses never send one: Claude Code only adds
`output_config.effort` when it recognises the model, and opencode/pi depend on
a per-model variant the user may never pick. klava fills that gap, and gets out
of the way when the client does have an opinion:

| Who asks | What klava sends |
| --- | --- |
| the client (opencode variant `high`, Claude Code `/effort max`, codex `reasoning.effort`) | that level, clamped by the cap |
| the client explicitly disables reasoning (`reasoning_effort: "none"`, `thinking.type: "disabled"`) | nothing is added; the config default does not re-enable it |
| nobody | the `[[models]]` level, else the top-level one, then clamped |
| nobody, and neither is configured | no `reasoning_effort` field at all |

The last row matters: the field is omitted rather than defaulted, so local
endpoints that reject it (Ollama, llama.cpp, some vLLM builds) keep working.

`reasoning_effort_cap` is a ceiling, not a default — it clamps both the
configured level and whatever the client asks for, which is how one config can
serve a model that accepts `max` next to one that only accepts `high`.
`klava launch --effort <level>` overrides the top-level default for one launch
(it still cannot exceed a per-model cap); the managed service renders the same
flag into its unit/plist, so a launch-scoped level applies for as long as that
service config is in place.

klava also mirrors the policy into the harness where it has a config hook:
`klava launch opencode` writes each klava model's effort variants explicitly
(`none` through `max`), so the picker offers the full scale even for a generic
openai-compatible provider, and omits the variants above the configured cap.
A variant you pick in opencode is sent as `reasoning_effort` and wins over
klava's default, exactly as the table above says.

Notice: `xhigh` and `max` are extensions, not universal OpenAI values. The
klava gateway advertises `reasoning_effort` for its models, but a plain
OpenAI-compatible endpoint may 400 on them — set `reasoning_effort_cap = "high"`
for those, or keep the higher level on the specific entry that supports it.

Notice: If your provider exposes the chat completions endpoint at a nested
path (e.g. `…/v1/endpoints/generate/chat/completions`), set
`chat_completions_path` to that absolute path. It defaults to
`/v1/chat/completions` otherwise.

Notice: You can use api_key_name if you have the api_key in your environment,
if you want you can set api_key in the toml file with the api_key variable.
For `type = "klava"` no key is needed: the wizard uses `klava login` and klava
reads the saved session.

Notice: an entry with neither `api_key` nor `api_key_name` sends no
`Authorization` header — that is how a local server (Ollama, llama.cpp) is
configured. Naming an `api_key_name` whose variable is empty is an error.

Notice: `model` is the real upstream model id sent to the provider. `name` is
the public alias agents send and see; when `model` is omitted, `name` is also
sent upstream. The old `upstream_model` key is still accepted when loading an
existing config, but klava writes new configs with `model`.

Notice: `supports_cache_control = true` on a `[[models]]` entry forwards
Anthropic `cache_control` hints from `/v1/messages` requests into the converted
Chat Completions text content parts. Leave it off (default) for ordinary
OpenAI-compatible endpoints that reject unknown content-part fields; enable it
for OpenRouter/Anthropic-compatible gateways that understand the hints.

Notice: `protocol = "messages"` or `protocol = "responses"` on a `[[models]]`
entry makes klava forward a matching client request (`/v1/messages` or
`/v1/responses`) to the provider's native `/v1/messages` or `/v1/responses`
endpoint unchanged (only `model` is switched to the upstream id) instead of
translating it to Chat Completions. CommandCode entries whose upstream model id
contains `claude` select `messages` automatically. A client API whose shape
does not match the entry's protocol returns `400 unsupported_feature`; native
forwarding is also skipped when extensions are installed (they operate on the
normalized OpenAI payload). Default is `chat`.

Notice: klava model names may start with `~`, which the shell expands. Quote
them on the command line: `klava providers set '~deepseek/deepseek-flash-latest'`.

Notice: The type can be `openai-compatible`, `klava` or `qwen-code`.
qwen-code uses an authentication flow involving reverse engineering of the Qwen Code application. You can use 1000 free requests per day of the great large model, but with risks due to this being an unofficial implementation of qwen-code.

#### Cloudflare Workers AI

Cloudflare has no OpenAI-style `/v1/models` listing, so the wizard asks for the
account id and stores the account-scoped endpoint:

```toml
[[models]]
name = "@cf/meta/llama-4-scout-17b-16e-instruct"
type = "openai-compatible"
base_url = "https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/ai/v1"
api_key_name = "CLOUDFLARE_AUTH_TOKEN"
```

#### Decide model (System One / jigor)

`decide_model` names exactly one `[[models]]` entry. Every classifier call
klava makes — the web-search tuning and any extension that asks for a `decide` —
uses it. The jigor backend is **detected from that entry**, so there is no
backend switch to set:

| Entry type / URL                                        | Backend                |
| ------------------------------------------------------- | ---------------------- |
| `type = "klava"` (the default)                          | klava gateway          |
| host `openrouter.ai`                                    | OpenRouter             |
| host `api.cloudflare.com` (`…/accounts/<id>/ai/…`)      | Cloudflare Workers AI  |
| host `commandcode.ai` (`…/provider` or `…/inference`)   | CommandCode (`/v1/systemone`) |
| any other OpenAI-compatible gateway                     | klava wire (default)   |

Credentials come from the entry (`api_key` / `api_key_name`), falling back to
the saved `klava login`. Without a configured entry the built-in klava gateway
is used, so `decide` works out of the box after `klava login`. Set `jigor =`
on the entry only for a self-hosted gateway that cannot be recognised.

Because a classifier must be deterministic, a `decide_model` name shared by
several entries is rejected with an error — unlike regular models, which pool.

### Manual Claude Execution

If you run `klava up`, and you want to run claude manually use this command

```
ANTHROPIC_BASE_URL=http://localhost:48017 claude
```

Don't forget to change the port to your klava proxy server port.

### View Proxy Logs

View or follow proxy server logs:

```bash
klava logs          # View recent logs
klava logs -f       # Follow logs (like tail -f)
klava logs --follow # Follow logs (long form)
```

Note: The `-v` flag works only with the `klava up` command to enable verbose logging. When used with `klava logs`, it doesn't change the output. To see verbose logs, start the server with `klava up -v` first, then view the logs.

## Known Limitations

The following Anthropic API features are **not supported** currently (Claude Code and similar tools work without these parameters):
Many features like images are not ready yet...
It's a work-in-progress tool.

## Troubleshooting & Known Pitfalls

- ❌ Wrong: `https://openrouter.ai/api/v1`
- ✅ Correct: `https://openrouter.ai/api`
- The proxy automatically adds `/v1/chat/completions`
- Claude Code says auto mode's classifier requests "aren't eligible" for the
  no-charge change? That notice is expected behind any gateway: the server-side
  review only exists on Anthropic's API, while klava forwards to other
  providers. `klava launch claude` sets `CLAUDE_CODE_AUTO_MODE_SERVER=0` (and
  persists it into `~/.claude/settings.json`) so the notice is skipped. Auto
  mode keeps working and its classifier requests are billed as before.
- Seeing `the prompt's ids are outside what its maker reaches` mid-stream? An
  alias such as `~deepseek/deepseek-flash-latest` resolves to many upstream
  providers, and one conversation can be served by several of them. The
  tool-call ids in the prompt were minted by an earlier provider, so the next
  one rejects them as foreign (`prompt_bound`). It is **transient** — the
  routing decision is per request, so retrying usually lands on a provider that
  accepts the ids. The session itself is fine; there is nothing to repair.
  Behind the klava gateway the client sees a generic `response_interrupted`
  with a `request_id` once the redaction fix is deployed, because vendor error
  text is never forwarded.
  If you run your own OpenAI-compatible proxy in front of a multi-provider
  router, note that this error arrives inside a `200` SSE stream, so a status
  check will not catch it.

## Roadmap & Contributing

Contributions welcome!

Current vision is:

- Refactoring -> split codebase into many crates like proxy, cli, providers ...)
- Add more Guardrails
- Add Token optimization algorithms. Reduce cost is a crucial goal
- Extensions: installable at runtime, in any language. See [EXTENSIONS.md](EXTENSIONS.md).
- Add more providers and agents
- Add benchmark wars between agents
- Add remote hand control using Telegram and Mobile

If you like it you can support me:

- Subscribe -> <https://zatsepin.dev/subscribe>
