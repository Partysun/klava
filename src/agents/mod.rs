mod claude;

#[cfg(feature = "opencode")]
mod opencode;

#[cfg(feature = "codex")]
mod codex;

#[cfg(feature = "pi")]
mod pi;

#[cfg(feature = "freehand")]
mod freehand;

pub use claude::ClaudeRunner;

#[cfg(feature = "opencode")]
pub use opencode::OpencodeRunner;

#[cfg(feature = "codex")]
pub use codex::CodexRunner;

#[cfg(feature = "pi")]
pub use pi::PiRunner;

#[cfg(feature = "freehand")]
pub use freehand::FreehandRunner;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

pub trait AgentRunner {
    fn name(&self) -> &'static str;
    fn check_installation() -> Result<(), anyhow::Error>;
    fn run(
        &self,
        args: &[String],
        proxy_url: &str,
    ) -> impl std::future::Future<Output = Result<(), anyhow::Error>> + Send;

    /// Setup configuration before running (idempotent)
    fn setup(
        &self,
        _proxy_url: &str,
    ) -> impl std::future::Future<Output = Result<(), anyhow::Error>> + Send {
        async move { Ok(()) }
    }

    /// Get configuration file paths
    fn paths(&self) -> Vec<std::path::PathBuf> {
        Vec::new()
    }
}

#[derive(ValueEnum, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CodeAgents {
    Claude,
    #[cfg(feature = "opencode")]
    Opencode,
    #[cfg(feature = "codex")]
    Codex,
    #[cfg(feature = "pi")]
    Pi,
    #[cfg(feature = "freehand")]
    Freehand,
}

impl CodeAgents {
    pub fn name(&self) -> &'static str {
        match self {
            CodeAgents::Claude => ClaudeRunner::name_static(),
            #[cfg(feature = "opencode")]
            CodeAgents::Opencode => OpencodeRunner::name_static(),
            #[cfg(feature = "codex")]
            CodeAgents::Codex => CodexRunner::name_static(),
            #[cfg(feature = "pi")]
            CodeAgents::Pi => PiRunner::name_static(),
            #[cfg(feature = "freehand")]
            CodeAgents::Freehand => FreehandRunner::name_static(),
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            CodeAgents::Claude => "Claude Code (https://code.claude.com)",
            #[cfg(feature = "opencode")]
            CodeAgents::Opencode => "OpenCode Agent",
            #[cfg(feature = "codex")]
            CodeAgents::Codex => "Codex Agent",
            #[cfg(feature = "pi")]
            CodeAgents::Pi => "Pi Agent (https://pi.dev)",
            #[cfg(feature = "freehand")]
            CodeAgents::Freehand => "FreeHand Agent (https://github.com/microsoft/FreeHand)",
        }
    }

    pub fn all_variants() -> Vec<Self> {
        let variants = vec![CodeAgents::Claude];
        #[cfg(feature = "opencode")]
        let variants = {
            let mut v = variants;
            v.push(CodeAgents::Opencode);
            v
        };
        #[cfg(feature = "codex")]
        let variants = {
            let mut v = variants;
            v.push(CodeAgents::Codex);
            v
        };
        #[cfg(feature = "pi")]
        let variants = {
            let mut v = variants;
            v.push(CodeAgents::Pi);
            v
        };
        #[cfg(feature = "freehand")]
        let variants = {
            let mut v = variants;
            v.push(CodeAgents::Freehand);
            v
        };
        variants
    }

    pub fn check_installation(&self) -> Result<(), anyhow::Error> {
        match self {
            CodeAgents::Claude => ClaudeRunner::check_installation(),
            #[cfg(feature = "opencode")]
            CodeAgents::Opencode => OpencodeRunner::check_installation(),
            #[cfg(feature = "codex")]
            CodeAgents::Codex => CodexRunner::check_installation(),
            #[cfg(feature = "pi")]
            CodeAgents::Pi => PiRunner::check_installation(),
            #[cfg(feature = "freehand")]
            CodeAgents::Freehand => FreehandRunner::check_installation(),
        }
    }

    pub async fn run(&self, args: &[String], proxy_url: &str) -> Result<(), anyhow::Error> {
        match self {
            CodeAgents::Claude => ClaudeRunner::new().run(args, proxy_url).await,
            #[cfg(feature = "opencode")]
            CodeAgents::Opencode => OpencodeRunner::new().run(args, proxy_url).await,
            #[cfg(feature = "codex")]
            CodeAgents::Codex => CodexRunner::new().run(args, proxy_url).await,
            #[cfg(feature = "pi")]
            CodeAgents::Pi => PiRunner::new().run(args, proxy_url).await,
            #[cfg(feature = "freehand")]
            CodeAgents::Freehand => FreehandRunner::new().run(args, proxy_url).await,
        }
    }

    pub async fn setup(&self, proxy_url: &str) -> Result<(), anyhow::Error> {
        match self {
            CodeAgents::Claude => ClaudeRunner::new().setup(proxy_url).await,
            #[cfg(feature = "opencode")]
            CodeAgents::Opencode => OpencodeRunner::new().setup(proxy_url).await,
            #[cfg(feature = "codex")]
            CodeAgents::Codex => CodexRunner::new().setup(proxy_url).await,
            #[cfg(feature = "pi")]
            CodeAgents::Pi => PiRunner::new().setup(proxy_url).await,
            #[cfg(feature = "freehand")]
            CodeAgents::Freehand => FreehandRunner::new().setup(proxy_url).await,
        }
    }

    /// Setup using the effective config of this launch (so launch-scoped
    /// `--provider` / `--effort` overrides reach the agent's generated config
    /// where the runner supports them).
    pub async fn setup_with_config(
        &self,
        proxy_url: &str,
        config: &crate::config::Config,
    ) -> Result<(), anyhow::Error> {
        match self {
            #[cfg(feature = "freehand")]
            CodeAgents::Freehand => {
                FreehandRunner::new()
                    .setup_with_config(proxy_url, config)
                    .await
            }
            _ => self.setup(proxy_url).await,
        }
    }
}
