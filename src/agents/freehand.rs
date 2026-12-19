use crate::agents::AgentRunner;
use crate::utils::{ask_user_approval, generate_diff, write_with_backup};
use serde_json::{Map, Value, json};
use std::path::PathBuf;
use std::process::Stdio;
use tokio::process::Command as TokioCommand;
use which::which;

/// Dummy key required by the Anthropic SDK FreeHand uses for the Messages
/// route. The klava proxy ignores Authorization headers.
const KLAVA_GATEWAY_KEY: &str = "klava";
/// Environment variable referenced by FreeHand's `gateway.api_key_env`.
const KLAVA_GATEWAY_KEY_ENV: &str = "KLAVA_GATEWAY_KEY";

/// FreeHand Runner
///
/// FreeHand (https://github.com/microsoft/FreeHand) uses a single gateway
/// configuration in `$FREEHAND_HOME/config.json` (default
/// `~/.freehand/config.json`):
///
/// ```json
/// {
///   "gateway": {
///     "api_base": "http://localhost:48017/v1",
///     "api_key_env": "KLAVA_GATEWAY_KEY"
///   },
///   "model": "<active klava model>",
///   "reasoning_effort": "high"
/// }
/// ```
///
/// The model name chooses the API: names containing `claude-` use the
/// Anthropic Messages API, names containing `gemini-` use Chat Completions,
/// and everything else uses the OpenAI Responses API. klava serves all three
/// endpoints and advertises its configured model names on `/v1/models`, so
/// FreeHand's `/model` picker lists the models klava can route.
pub struct FreehandRunner;

impl FreehandRunner {
    pub const fn name_static() -> &'static str {
        "freehand"
    }

    pub fn new() -> Self {
        Self
    }

    /// FreeHand home: `$FREEHAND_HOME` or `~/.freehand`.
    fn home_dir() -> Option<PathBuf> {
        if let Ok(home) = std::env::var("FREEHAND_HOME")
            && !home.is_empty()
        {
            return Some(PathBuf::from(home));
        }
        dirs::home_dir().map(|home| home.join(".freehand"))
    }

    /// Path of FreeHand's user-level `config.json`.
    fn settings_config_path() -> Option<PathBuf> {
        Self::home_dir().map(|home| home.join("config.json"))
    }

    /// The model FreeHand should start on: klava's active completion model,
    /// falling back to the placeholder `klava` when none is configured.
    fn active_model_for(config: &crate::config::Config) -> String {
        config
            .resolve_completion_model()
            .unwrap_or_else(|| "klava".to_string())
    }

    /// The effort klava would send when a client does not ask for one.
    ///
    /// FreeHand always includes a reasoning effort in its requests, so its
    /// configured level is the one klava receives. Writing klava's effective
    /// default here lets the configured default (including a per-model
    /// override and cap) drive FreeHand instead of FreeHand's own `high`
    /// default silently winning over it.
    fn configured_effort(config: &crate::config::Config) -> Option<String> {
        let name = config.resolve_completion_model()?;
        let entry = config.pool(&name).into_iter().next()?;
        let level = crate::effort::EffortPolicy::for_entry(config, entry).default_level()?;
        let name = level.variant_name();
        // FreeHand's effort vocabulary is none/low/medium/high/xhigh/max;
        // `minimal` is a legacy klava level FreeHand would have to clamp.
        (name != "minimal").then(|| name.to_string())
    }

    /// Merge klava's gateway settings into an existing FreeHand config object,
    /// preserving unrelated user settings.
    fn configure_config(
        &self,
        config: &mut Map<String, Value>,
        proxy_url: &str,
        model: &str,
        reasoning_effort: Option<&str>,
    ) {
        let api_base = format!("{}/v1", proxy_url.trim_end_matches('/'));
        // Replace the gateway object as a whole: stale `accounts` or
        // `anthropic_api_base` entries belong to a previous gateway and would
        // rewrite model names into a form klava cannot route.
        config.insert(
            "gateway".to_string(),
            json!({
                "api_base": api_base,
                "api_key_env": KLAVA_GATEWAY_KEY_ENV,
            }),
        );
        config.insert("model".to_string(), json!(model));
        if let Some(effort) = reasoning_effort.map(str::trim).filter(|e| !e.is_empty()) {
            config.insert("reasoning_effort".to_string(), json!(effort));
        }
    }

    /// Serialize a FreeHand config in the same layout FreeHand itself writes
    /// (`indent=1`, trailing newline), so diffs stay focused on the keys that
    /// actually changed.
    fn serialize_config(config: &Map<String, Value>) -> Result<String, serde_json::Error> {
        let mut out = Vec::new();
        let mut serializer = serde_json::Serializer::with_formatter(
            &mut out,
            serde_json::ser::PrettyFormatter::with_indent(b" "),
        );
        serde::Serialize::serialize(config, &mut serializer)?;
        let mut text = String::from_utf8(out).expect("serde_json emits UTF-8");
        text.push('\n');
        Ok(text)
    }
}

impl Default for FreehandRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentRunner for FreehandRunner {
    fn name(&self) -> &'static str {
        Self::name_static()
    }

    fn paths(&self) -> Vec<PathBuf> {
        Self::settings_config_path().into_iter().collect()
    }

    fn check_installation() -> Result<(), anyhow::Error> {
        which(Self::name_static()).map_err(|_| {
            anyhow::anyhow!(
                "freehand is not installed. Install from https://github.com/microsoft/FreeHand \
                 (curl -LsSf https://raw.githubusercontent.com/microsoft/FreeHand/main/install.sh | sh) \
                 or pip install freehand-ai"
            )
        })?;
        Ok(())
    }

    async fn run(&self, args: &[String], _proxy_url: &str) -> Result<(), anyhow::Error> {
        let mut cmd = TokioCommand::new(self.name());

        // FreeHand resolves gateway keys from the environment first; klava
        // ignores the value, but the Anthropic SDK refuses to stream without
        // a non-empty token.
        cmd.env(KLAVA_GATEWAY_KEY_ENV, KLAVA_GATEWAY_KEY);
        cmd.args(args)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());

        let status = cmd
            .spawn()
            .map_err(|e| anyhow::anyhow!("Failed to execute freehand: {}", e))?
            .wait()
            .await
            .map_err(|e| anyhow::anyhow!("Failed to wait for freehand: {}", e))?;

        if !status.success() {
            anyhow::bail!("freehand exited with status: {}", status);
        }

        Ok(())
    }

    async fn setup(&self, proxy_url: &str) -> Result<(), anyhow::Error> {
        let config = crate::config::Config::load().unwrap_or_default();
        self.setup_for_config(proxy_url, &config).await
    }
}

impl FreehandRunner {
    /// Configure FreeHand from the launch's effective klava config, including
    /// `--provider` and `--effort` overrides applied for this launch.
    pub async fn setup_with_config(
        &self,
        proxy_url: &str,
        launch_config: &crate::config::Config,
    ) -> Result<(), anyhow::Error> {
        self.setup_for_config(proxy_url, launch_config).await
    }

    async fn setup_for_config(
        &self,
        proxy_url: &str,
        launch_config: &crate::config::Config,
    ) -> Result<(), anyhow::Error> {
        let config_path = Self::settings_config_path()
            .ok_or_else(|| anyhow::anyhow!("Could not find FreeHand config.json config path"))?;

        if let Some(parent) = config_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let old_config_str = if config_path.exists() {
            tokio::fs::read_to_string(&config_path)
                .await
                .map_err(|e| anyhow::anyhow!("Failed to read {}: {}", config_path.display(), e))?
        } else {
            String::new()
        };

        let mut config: Map<String, Value> = if old_config_str.trim().is_empty() {
            Map::new()
        } else {
            // FreeHand refuses to start on a malformed config and never
            // overwrites it; mirror that instead of silently replacing the
            // user's file with defaults.
            serde_json::from_str::<Value>(&old_config_str)
                .map_err(|e| {
                    anyhow::anyhow!(
                        "{} is not valid JSON ({e}); fix it or move it away before configuring FreeHand",
                        config_path.display()
                    )
                })?
                .as_object()
                .cloned()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} must hold a JSON object, not another JSON value",
                        config_path.display()
                    )
                })?
        };
        let old_config = config.clone();

        self.configure_config(
            &mut config,
            proxy_url,
            &Self::active_model_for(launch_config),
            Self::configured_effort(launch_config).as_deref(),
        );

        if config == old_config && !old_config_str.is_empty() {
            return Ok(());
        }

        let new_config_str = Self::serialize_config(&config)?;

        if old_config_str.is_empty() {
            println!(
                "\nNew configuration will be created at {}:",
                config_path.display()
            );
            println!("{}", new_config_str);
        } else {
            let diff = generate_diff(&old_config_str, &new_config_str, &config_path);
            println!("\nProposed changes to {}:", config_path.display());
            println!("{}", diff);
        }

        if !ask_user_approval("Do you want to apply these changes?")? {
            println!("Changes cancelled.");
            return Ok(());
        }

        write_with_backup(&config_path, new_config_str.as_bytes())
            .map_err(|e| anyhow::anyhow!("Failed to write {}: {}", config_path.display(), e))?;
        println!("✓ Configuration updated: {}", config_path.display());

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configure_config_sets_gateway_and_model() {
        let runner = FreehandRunner::new();
        let mut config = Map::new();

        runner.configure_config(
            &mut config,
            "http://localhost:48017",
            "klava/deepseek-flash-latest",
            Some("high"),
        );

        assert_eq!(
            config["gateway"],
            json!({
                "api_base": "http://localhost:48017/v1",
                "api_key_env": "KLAVA_GATEWAY_KEY",
            })
        );
        assert_eq!(config["model"], json!("klava/deepseek-flash-latest"));
        assert_eq!(config["reasoning_effort"], json!("high"));
    }

    #[test]
    fn configure_config_preserves_unrelated_settings() {
        let runner = FreehandRunner::new();
        let mut config: Map<String, Value> = serde_json::from_value(json!({
            "projects": {"/home/user/app": "trusted"},
            "theme": "dark",
            "provider": "openai-responses",
            "stream": false
        }))
        .unwrap();

        runner.configure_config(
            &mut config,
            "http://localhost:48017",
            "model-a",
            Some("medium"),
        );

        assert_eq!(config["projects"], json!({"/home/user/app": "trusted"}));
        assert_eq!(config["theme"], json!("dark"));
        assert_eq!(config["provider"], json!("openai-responses"));
        assert_eq!(config["stream"], json!(false));
        assert_eq!(config["model"], json!("model-a"));
        assert_eq!(config["reasoning_effort"], json!("medium"));
    }

    #[test]
    fn configure_config_replaces_stale_gateway_routing_keys() {
        let runner = FreehandRunner::new();
        let mut config: Map<String, Value> = serde_json::from_value(json!({
            "gateway": {
                "api_base": "https://old-gateway.example/v1",
                "api_key_env": "OLD_GATEWAY_KEY",
                "accounts": {"gw-": "team-a"},
                "anthropic_api_base": "https://old-gateway.example"
            }
        }))
        .unwrap();

        runner.configure_config(&mut config, "http://localhost:48017/", "model-a", None);

        assert_eq!(
            config["gateway"],
            json!({
                "api_base": "http://localhost:48017/v1",
                "api_key_env": "KLAVA_GATEWAY_KEY",
            })
        );
        assert!(config.get("reasoning_effort").is_none());
    }

    #[test]
    fn active_model_and_effort_follow_launch_config_overrides() {
        use crate::config::Config;
        use crate::providers::{Model, Type};

        let mut config = Config {
            completion_model: Some("selected-model".to_string()),
            reasoning_model: Some("selected-model".to_string()),
            reasoning_effort: Some("max".to_string()),
            reasoning_effort_cap: Some("high".to_string()),
            models: vec![
                Model {
                    name: "first-model".to_string(),
                    provider_type: Type::OpenAICompatible,
                    ..Model::default()
                },
                Model {
                    name: "selected-model".to_string(),
                    provider_type: Type::OpenAICompatible,
                    ..Model::default()
                },
            ],
            ..Config::default()
        };

        assert_eq!(FreehandRunner::active_model_for(&config), "selected-model");
        // No per-model default: the global `max` is clamped by the cap.
        assert_eq!(
            FreehandRunner::configured_effort(&config).as_deref(),
            Some("high")
        );

        // A per-model default beats the global one.
        config.models[1].reasoning_effort = Some("low".to_string());
        assert_eq!(
            FreehandRunner::configured_effort(&config).as_deref(),
            Some("low")
        );
    }

    #[test]
    fn configure_config_is_idempotent() {
        let runner = FreehandRunner::new();
        let mut config = Map::new();

        runner.configure_config(
            &mut config,
            "http://localhost:48017",
            "model-a",
            Some("low"),
        );
        let first = config.clone();
        runner.configure_config(
            &mut config,
            "http://localhost:48017",
            "model-a",
            Some("low"),
        );

        assert_eq!(config, first);
        assert_eq!(
            FreehandRunner::serialize_config(&config).unwrap(),
            "{\n \"gateway\": {\n  \"api_base\": \"http://localhost:48017/v1\",\n  \"api_key_env\": \"KLAVA_GATEWAY_KEY\"\n },\n \"model\": \"model-a\",\n \"reasoning_effort\": \"low\"\n}\n"
        );
    }
}
