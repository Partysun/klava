//! Shared wire contract used by `klava-cli` and the Klava website proxy.
//!
//! Keep this crate free of host-specific state/config/billing types: it only
//! owns wire shapes, endpoint/provider contracts, usage parsing, session ids,
//! search backends and the conformance fixtures both hosts run in CI.

pub mod fixtures;
pub mod protocol;
pub mod providers;
pub mod search;
pub mod session;
pub mod stream;
pub mod usage;
