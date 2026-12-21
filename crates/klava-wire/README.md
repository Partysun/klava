# klava-wire

Wire-level helpers shared by `klava-cli` and `klava-website`'s proxy:
CommandCode session-id derivation and the CommandCode web-search backend.

Used as a path dependency:
- `klava-cli`: `klava-wire = { path = "crates/klava-wire" }`
- `klava-website/proxy`: `klava-wire = { path = "../../klava-cli/crates/klava-wire" }`
