# klava-wire

Shared wire contract for both Klava hosts (`klava-cli` and the website proxy):

- `protocol` — endpoint surfaces, stream schemas, passthrough allowlist and mount-prefix stripping
- `providers` — provider kinds, path mapping, catalog policy flags and pure request/response dialect transforms
- `usage` — canonical usage parsing/merging across Chat, Anthropic Messages, Responses and Decisions
- `session` — CommandCode session-id extraction and deterministic derivation
- `search` — shared CommandCode search/fetch backend
- `fixtures` — conformance fixture data embedded from `fixtures/*.json`

Hosts keep auth, billing, catalog, pricing and SQLite state local. Shared wire
rules and fixtures are versioned here and run by CI tests in both repositories.
