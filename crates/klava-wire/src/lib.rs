//! Shared wire helpers used by `klava-cli` and the Klava website proxy.
//!
//! Keep this crate free of host-specific state/config/billing types: it only
//! deals with wire shapes, headers and search backends both proxies share.

pub mod search;
pub mod session;
