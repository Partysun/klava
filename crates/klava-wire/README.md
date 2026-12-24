# klava-wire

Shared wire contract for both Klava hosts (`klava-cli` and the website proxy):

- `protocol` — endpoint surfaces, stream schemas, passthrough allowlist and mount-prefix stripping
- `providers` — provider kinds, path mapping, catalog policy flags and pure request/response dialect transforms
- `usage` — canonical usage parsing/merging across Chat, Anthropic Messages, Responses and Decisions
- `session` — CommandCode session-id extraction and deterministic derivation
- `search` — shared CommandCode search/fetch backend
- `stream` — byte-safe SSE event/line framing helpers shared by the CLI adapters and website billing tee
- `fixtures` — conformance fixture data embedded from `fixtures/*.json` (including request/response/stream translation cases)

Hosts keep auth, billing, catalog, pricing and SQLite state local. Shared wire
rules and fixtures are versioned here and run by host conformance tests; `0.3.0`
adds the shared SSE framing module and translation/stream golden fixtures.
