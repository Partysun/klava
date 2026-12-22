pub mod agents;
pub mod anthropic;
pub mod config;
pub mod decision;
pub mod diagnostic;
pub mod effort;
pub mod error;
pub mod ext_api;
pub mod ext_cli;
pub mod ext_install;
pub mod ext_setup;
pub mod ext_setup_store;
pub mod ext_update;
pub mod extensions;
pub mod hooks;
pub mod models;
pub mod openai_stream;
pub mod protocol;
pub mod providers;
pub mod proxy;
pub mod responses;
pub mod search;
pub mod self_upgrade;
pub mod server;
pub mod session;
pub mod stream_converter;
pub mod telemetry;
pub mod test_helpers;
pub mod utils;

#[cfg(feature = "qwen-code")]
pub mod qwen_auth;

#[cfg(feature = "klava")]
pub mod klava_auth;

pub use config::Config;

#[cfg(test)]
mod wire_conformance;
