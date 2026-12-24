//! Shared conformance fixtures consumed by both host test suites.
//!
//! The JSON is embedded in the crate so the published `klava-wire` package
//! carries the same contract data to crates.io consumers.

pub const PROTOCOL_FIXTURES: &str = include_str!("../fixtures/protocol.json");
pub const USAGE_FIXTURES: &str = include_str!("../fixtures/usage.json");
pub const SSE_FIXTURES: &str = include_str!("../fixtures/sse.json");
pub const TRANSLATION_FIXTURES: &str = include_str!("../fixtures/translation.json");
pub const SESSION_FIXTURES: &str = include_str!("../fixtures/session.json");
