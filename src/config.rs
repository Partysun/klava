use crate::error::{Error, Result};
use crate::providers::{Config as ProviderConfig, Model};
use serde::{Deserialize, Serialize};
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

/// How klava picks one entry when several `[[models]]` share a name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Routing {
    /// Random pick per request (default).
    #[default]
    Shuffle,
    /// Cycle through the pool in declaration order.
    RoundRobin,
    /// Always the first entry (declaration order = failover priority).
    First,
}

impl Routing {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "shuffle" | "random" | "" => Some(Self::Shuffle),
            "round_robin" | "round-robin" | "rr" => Some(Self::RoundRobin),
            "first" | "failover" => Some(Self::First),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Shuffle => "shuffle",
            Self::RoundRobin => "round_robin",
            Self::First => "first",
        }
    }
}

fn default_routing() -> String {
    Routing::Shuffle.as_str().to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub port: u16,
    #[serde(default)]
    pub verbose: bool,
    /// Log an estimated token count for each request.
    #[serde(default)]
    pub enable_token_stats: bool,

    // ---- Active models ----------------------------------------------------
    /// Model used for ordinary (non-reasoning) requests. Names a `[[models]]`
    /// entry.
    #[serde(default)]
    pub completion_model: Option<String>,
    /// Model used when the client asks for reasoning/thinking. Names a
    /// `[[models]]` entry; falls back to `completion_model`.
    #[serde(default)]
    pub reasoning_model: Option<String>,
    /// Default reasoning effort sent upstream, e.g. `"high"` or `"max"`.
    ///
    /// Applied when the client asks for nothing (many harnesses never send an
    /// effort) and clamped by `reasoning_effort_cap`. A client that explicitly
    /// disables reasoning is never overridden, and when this is unset the
    /// field is omitted from the request entirely — which is what endpoints
    /// that reject `reasoning_effort` need. A `[[models]]` entry may override
    /// it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Highest effort any request may use, e.g. `"high"`. Useful when one
    /// config serves several models and some do not accept `xhigh`/`max`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort_cap: Option<String>,
    /// How duplicate `[[models]]` names are routed: `shuffle` (default),
    /// `round_robin` or `first`.
    #[serde(default = "default_routing")]
    pub routing: String,

    /// The routable models. Each entry carries its own connection settings;
    /// entries that share `name` form a pool.
    #[serde(default)]
    pub models: Vec<Model>,

    // ---- Web search -------------------------------------------------------
    /// Offer a web-search tool to the agent. On by default; it only makes
    /// sense for models that carry a search backend (the klava gateway).
    #[serde(default = "default_enable_websearch")]
    pub enable_websearch: bool,
    /// Model used to run the search request. Defaults to the active
    /// completion model when unset.
    #[serde(default)]
    pub search_model: Option<String>,
    /// Search backend family (klava vocabulary): `web_fast`, `web_deep`,
    /// `web_native`, `exa`, `firecrawl`, `parallel`, `perplexity`, `yandex`,
    /// or `auto`. Maps to the internal engine/mode pair. `yandex` uses the
    /// Yandex Search API when the gateway is unavailable; otherwise the
    /// gateway or the selected direct provider runs the search.
    #[serde(default = "default_search_engine")]
    pub search_engine: String,
    /// How much page context to pull into the answer: `low`, `medium`, `high`.
    #[serde(default = "default_search_context")]
    pub search_context: String,
    /// Upper bound on results the backend may consider.
    #[serde(default = "default_search_max_results")]
    pub search_max_results: u32,
    /// Instruction prepended to the generated search query.
    #[serde(default)]
    pub search_prompt: Option<String>,
    /// Restrict the search to these domains (empty = no restriction).
    #[serde(default)]
    pub search_include_domains: Vec<String>,
    /// Exclude these domains from the search (empty = no restriction).
    #[serde(default)]
    pub search_exclude_domains: Vec<String>,
    /// Let the decision model tune the search settings per query. When off,
    /// the static config values above are used as-is.
    #[serde(default = "default_search_decide")]
    pub search_decide: bool,
    /// Search transport. `auto` keeps the Klava gateway when one is available
    /// and otherwise runs the search directly through the selected model's
    /// provider (OpenRouter or CommandCode) or Yandex. `gateway`,
    /// `openrouter`, `commandcode` and `yandex` force one transport.
    #[serde(default = "default_search_backend")]
    pub search_backend: String,
    /// Override for CommandCode's first-party web-search route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_commandcode_url: Option<String>,
    /// Yandex Search API key. `YANDEX_SEARCH_API_KEY` is used when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_yandex_api_key: Option<String>,
    /// Yandex Cloud folder id. `YANDEX_FOLDER_ID` is used when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_yandex_folder_id: Option<String>,
    /// Yandex Search API base URL. Defaults to the public endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_yandex_url: Option<String>,
    /// Yandex `searchType` (`SEARCH_TYPE_RU`, `SEARCH_TYPE_COM`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_yandex_type: Option<String>,
    /// Yandex `l10n` value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_yandex_l10n: Option<String>,

    // ---- Decision model ---------------------------------------------------
    /// The universal decide model id (jigor / System One), naming exactly one
    /// `[[models]]` entry. Every classifier call klava makes — web-search
    /// tuning, and any extension that asks for a `decide` — uses this one
    /// model, so there is a single place to change it. The entry's type and
    /// URL select the jigor backend automatically.
    ///
    /// `search_decide_model` is accepted as a legacy alias when loading.
    #[serde(default = "default_decide_model", alias = "search_decide_model")]
    pub decide_model: String,

    /// Require an approved `decide` from an extension before the host performs
    /// its `nested_call`.
    #[serde(default = "default_require_decide_for_nested_calls")]
    pub require_decide_for_nested_calls: bool,

    /// Built-in, always-compiled extensions (see `crate::extensions`).
    #[serde(default)]
    pub extensions: ExtensionsConfig,

    // ---- Legacy (pre-[[models]]) ------------------------------------------
    /// Legacy `[[providers]]` tables, read once and migrated into `models`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub providers: Vec<ProviderConfig>,
    /// Legacy `active_provider` name, read once during migration.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub active_provider: String,
}

/// Resolved CommandCode web-search transport.
#[derive(Debug, Clone)]
pub struct CommandCodeSearchConfig {
    /// Bearer key for the web-search route.
    pub key: String,
    /// Full `/v1/web-search` URL.
    pub url: String,
    /// Full `/v1/web-fetch` URL (derived from the search URL or default).
    pub fetch_url: String,
    /// Model entry used to synthesize the answer. It is normally the same
    /// CommandCode entry that supplied the key.
    pub synthesis: Model,
}

/// Resolved Yandex Search API transport.
#[derive(Debug, Clone)]
pub struct YandexSearchConfig {
    pub api_key: String,
    pub folder_id: String,
    /// Base URL, without the `/v2/web/search` path.
    pub url: String,
    pub search_type: String,
    pub l10n: String,
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn nonempty(value: Option<String>) -> Option<String> {
    value.filter(|v| !v.trim().is_empty())
}

/// Derive the first-party web-search URL from a CommandCode base URL.
fn commandcode_web_search_url(entry: &Model) -> Option<String> {
    let base = entry.resolve_base_url()?;
    let parts: Vec<&str> = base.split('/').take(3).collect();
    if parts.len() < 3 {
        return None;
    }
    Some(format!("{}/v1/web-search", parts.join("/")))
}

fn default_yandex_url() -> String {
    "https://searchapi.api.cloud.yandex.net".to_string()
}

/// Extension settings (`[extensions]`).
///
/// Deliberately opaque: klava stores whatever each extension crate declares
/// under `settings.<name>`, so adding an extension never touches this file.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExtensionsConfig {
    /// Per-extension tables, keyed by whatever the user installed.
    ///
    /// Every table may carry `enabled` (the only key the host interprets);
    /// all other keys are opaque and passed to the extension as-is.
    #[serde(default)]
    pub settings: std::collections::BTreeMap<String, serde_json::Value>,
}

fn default_enable_websearch() -> bool {
    true
}

/// Strip a harness-appended context-window tag from a requested model name.
///
/// Claude Code spells a 1M-context request as `<model>[1m]`. The tag is not
/// part of the model id and no `[[models]]` entry carries it, so matching
/// against it always misses — which would silently route the request to the
/// default model instead of the one the user picked.
fn strip_context_suffix(name: &str) -> &str {
    name.strip_suffix("[1m]").unwrap_or(name).trim_end()
}

fn default_search_engine() -> String {
    "auto".to_string()
}

fn default_search_context() -> String {
    "medium".to_string()
}

fn default_search_max_results() -> u32 {
    5
}

fn default_search_decide() -> bool {
    true
}

fn default_search_backend() -> String {
    "auto".to_string()
}

fn default_decide_model() -> String {
    crate::decision::DEFAULT_DECIDE_MODEL.to_string()
}

fn default_require_decide_for_nested_calls() -> bool {
    true
}

impl Default for Config {
    fn default() -> Self {
        Self {
            port: 48017,
            verbose: false,
            enable_token_stats: false,
            completion_model: None,
            reasoning_model: None,
            reasoning_effort: None,
            reasoning_effort_cap: None,
            routing: default_routing(),
            models: vec![],
            enable_websearch: default_enable_websearch(),
            search_model: None,
            search_engine: default_search_engine(),
            search_context: default_search_context(),
            search_max_results: default_search_max_results(),
            search_prompt: None,
            search_include_domains: vec![],
            search_exclude_domains: vec![],
            search_decide: default_search_decide(),
            search_backend: default_search_backend(),
            search_commandcode_url: None,
            search_yandex_api_key: None,
            search_yandex_folder_id: None,
            search_yandex_url: None,
            search_yandex_type: None,
            search_yandex_l10n: None,
            decide_model: default_decide_model(),
            require_decide_for_nested_calls: default_require_decide_for_nested_calls(),
            extensions: ExtensionsConfig::default(),
            providers: vec![],
            active_provider: String::new(),
        }
    }
}

/// Round-robin cursor shared by every config clone in the process.
static ROUND_ROBIN: AtomicUsize = AtomicUsize::new(0);

impl Config {
    pub const APP_NAME: &str = "klava";

    /// Get the config file path
    pub fn get_path() -> std::path::PathBuf {
        // `KLAVA_CONFIG_FILE` pins the config to an explicit path: useful for
        // a second profile (e.g. a test workspace) and for hermetic tests,
        // which must never rewrite a user's real config.
        if let Some(path) = std::env::var_os("KLAVA_CONFIG_FILE").filter(|p| !p.is_empty()) {
            return std::path::PathBuf::from(path);
        }
        confy::get_configuration_file_path(Self::APP_NAME, Some("config"))
            .expect("Failed to get path")
    }

    /// Create the config directory if it doesn't exist
    pub fn ensure_dir() -> Result<()> {
        let path = Self::get_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        Ok(())
    }

    /// Create config file with default values if it doesn't exist
    pub fn ensure_exists(force: bool) -> Result<std::path::PathBuf> {
        let path = Self::get_path();

        if force || !path.exists() {
            Self::ensure_dir()?;
            Self::write_template()?;
            println!("✓ Created config file at: {}", path.display());
            println!();
        } else {
            println!("Config file already exists at: {}", path.display());
            println!();
        }

        // Show configuration details
        Self::show_config_details();

        Ok(path)
    }

    /// Show detailed information about configuration fields
    fn show_config_details() {
        println!("📝 Configuration fields:");
        println!();
        println!("completion_model: Default model for ordinary requests");
        println!("reasoning_model:  Default model when the client asks for reasoning");
        println!("reasoning_effort: Default effort sent upstream: none|minimal|low|");
        println!("                  medium|high|xhigh|max. Omitted when unset.");
        println!("reasoning_effort_cap: Clamp every request to this level or below");
        println!("models:           List of [[models]] entries (name, type, base_url, ...)");
        println!("                  Add entries with 'klava providers add'");
        println!();
        println!("port:             Port to listen on");
        println!("                  (default: 48017), can be set via PORT env var");
        println!();
        println!("verbose:          Enable verbose logging");
        println!("                  Logs full request/response bodies");
        println!();
        println!("enable_websearch: Offer the agent a web-search tool (default: true)");
        println!("                  Uses the Klava gateway when available, otherwise a");
        println!("                  direct OpenRouter/CommandCode model or Yandex Search");
        println!();
    }

    /// Write the config file template with commented examples
    fn write_template() -> Result<()> {
        let path = Self::get_path();
        let template = r#"# Klava Configuration File
#
# Routing is per model: every [[models]] entry is self-contained and the
# model name the agent sends selects its entry. Entries that share a name
# form a pool, picked per request according to `routing`.
#
# The easiest way to fill this in:
#   klava providers add      # Klava, OpenRouter, Cloudflare, Qwen, custom
#   klava providers list
#   klava providers check

# Default models (they name entries below).
#completion_model = "~deepseek/deepseek-flash-latest"
#reasoning_model = "~deepseek/deepseek-flash-latest"

# Default reasoning effort sent upstream when the client does not ask for one.
# A client's own level (opencode variants, Claude Code /effort, codex
# reasoning.effort) always wins; this only fills the gap. Leave it unset to
# send no `reasoning_effort` at all, which is what endpoints that reject the
# field need.
#reasoning_effort = "high"
# Highest level any request may use, clamping both this default and a level the
# client asked for. Useful when one config serves models that reject xhigh/max.
#reasoning_effort_cap = "max"

# How duplicate model names are routed: "shuffle" (default), "round_robin",
# or "first" (declaration order = failover priority).
#routing = "shuffle"

# Klava provider (klava.zatsepin.dev) — sign in with `klava login` (browser
# device OAuth). The key and models are written by `klava providers add klava`.
# [[models]]
# name = "~deepseek/deepseek-flash-latest"
# type = "klava"
# reasoning_effort = "max"       # overrides the top-level default

# OpenAI-compatible model (OpenRouter, Cloudflare, DeepSeek, local LLMs)
# [[models]]
# name = "~deepseek/deepseek-flash-latest"
# type = "openai-compatible"
# base_url = "https://openrouter.ai/api"
# api_key_name = "OPENROUTER_API_KEY"
# # optional: real upstream model id when the public name differs
# # model = "deepseek/deepseek-flash-latest"

# Qwen Code model (mimics qwen-code; you need a qwen-code paid plan)
# [[models]]
# name = "qwen3-coder-plus"
# type = "qwen-code"

# Port to listen on (default: 48017)
# Can also be set via PORT env var
#port = 48017

# Enable verbose logging (logs full request/response bodies)
#verbose = false

# Log an estimated token count for each request (default: false)
#enable_token_stats = false

# ---- Web search ----------------------------------------------------------
# Offer a web-search tool to agents (default: true). Search runs through the
# Klava gateway when a klava-type search model is signed in; otherwise it can
# run directly through an OpenRouter/CommandCode model or Yandex Search, so a
# Klava gateway is optional.
#enable_websearch = true

# Model used for search synthesis. Defaults to the completion model. For the
# gateway path it must name a klava-type entry; direct search can use any
# configured model.
#search_model = ""

# Transport: "auto" (default), "gateway", "openrouter", "commandcode" or
# "yandex". `auto` keeps the Klava gateway when available and otherwise picks
# the provider of the search model.
#search_backend = "auto"

# Search backend family: "auto", "web_fast", "web_deep", "web_native", "exa",
# "firecrawl", "parallel", "perplexity" or "yandex".
#search_engine = "auto"

# How much page context to pull into the answer: "low", "medium" or "high".
#search_context = "medium"

# Upper bound on results the backend may consider (default: 5).
#search_max_results = 5

# Instruction prepended to the generated search query.
#search_prompt = ""

# Restrict the search to these domains (empty = no restriction).
#search_include_domains = []

# Exclude these domains from the search (empty = no restriction).
#search_exclude_domains = []

# Let a decision model tune the search settings for each query (default: true).
#search_decide = true

# Direct CommandCode Exa search. The key is taken from the CommandCode model
# entry (api_key or api_key_name), then COMMANDCODE_API_KEY / CMD_API_KEY. The
# URL defaults to https://api.commandcode.ai/v1/web-search.
#search_commandcode_url = ""

# Direct Yandex Search API. Both values are required; the environment
# variables YANDEX_SEARCH_API_KEY and YANDEX_FOLDER_ID work too.
#search_yandex_api_key = ""
#search_yandex_folder_id = ""
#search_yandex_url = "https://searchapi.api.cloud.yandex.net"
#search_yandex_type = "SEARCH_TYPE_RU"
#search_yandex_l10n = "LOCALIZATION_RU"

# ---- Decision model ------------------------------------------------------
# One decide model (jigor / System One) serves every classifier call klava
# makes. It must name exactly one [[models]] entry; the jigor backend
# (klava / openrouter / cloudflare) is detected from that entry's type and
# base URL. Without an entry, the klava gateway is used with the saved login.
#decide_model = "typesafe/jev-1.13"

# Require an approved decide before an extension's nested call runs (default:
# true). The extension supplies the question and threshold; klava only checks
# that one was answered "yes". false marks such calls as unverified in the log.
#require_decide_for_nested_calls = true

# ---- Extensions ----------------------------------------------------------
# klava ships with no extensions. Install one with:
#
#   klava extensions install cargo:<crate> --trust
#
# Extensions live in ~/.local/share/klava/extensions (or the equivalent data
# directory) and are discovered at runtime. See EXTENSIONS.md.
#
# [extensions.settings.<name>]
# enabled = true
"#;

        fs::write(&path, template)?;
        Ok(())
    }

    pub fn load() -> Result<Config> {
        let path = Config::get_path();
        let mut cfg: Config = confy::load_path(&path)?;
        let migrated = cfg.apply_legacy_aliases();
        if migrated && path.exists() {
            // Keep the pre-migration file around: `[[providers]]` entries are
            // rewritten as `[[models]]` and cannot be recovered by hand.
            let backup = path.with_extension("toml.bak");
            let _ = fs::copy(&path, &backup);
            if let Err(e) = cfg.save() {
                tracing::warn!("could not write migrated config: {e}");
            }
        }
        Ok(cfg)
    }

    /// Normalise a loaded config in place.
    ///
    /// Translates deprecated settings and migrates the pre-`[[models]]`
    /// `[[providers]]` + `active_provider` layout into self-contained model
    /// entries. Returns `true` when the config should be written back.
    pub fn apply_legacy_aliases(&mut self) -> bool {
        let mut changed = false;

        if !self.providers.is_empty() {
            self.migrate_providers();
            changed = true;
        }

        // A malformed routing value must not make every request fail.
        if Routing::parse(&self.routing).is_none() {
            tracing::warn!(
                "unknown routing '{}'; falling back to shuffle",
                self.routing
            );
            self.routing = default_routing();
            changed = true;
        }

        changed
    }

    /// Turn legacy `[[providers]]` entries into `[[models]]` entries.
    ///
    /// Every distinct model id a provider named (completion and reasoning)
    /// becomes one self-contained entry with that provider's connection
    /// settings. The active provider supplies the top-level defaults.
    fn migrate_providers(&mut self) {
        let active_name = self.active_provider.clone();
        let providers = std::mem::take(&mut self.providers);

        let active_models: Option<(Option<String>, Option<String>)> = providers
            .iter()
            .find(|p| p.name == active_name)
            .map(|p| (p.completion_model(), p.reasoning_model()));

        for provider in &providers {
            let mut ids: Vec<String> = Vec::new();
            for id in [provider.completion_model(), provider.reasoning_model()]
                .into_iter()
                .flatten()
            {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            // A provider with no model ids is not routable; keep it under its
            // provider name so its connection settings survive the migration.
            if ids.is_empty() {
                ids.push(provider.name.clone());
            }

            for id in ids {
                let entry = Model {
                    name: id,
                    provider_type: provider.provider_type.clone(),
                    base_url: provider.base_url.clone(),
                    chat_completions_path: provider.chat_completions_path.clone(),
                    api_key: provider.api_key.clone(),
                    api_key_name: provider.api_key_name.clone(),
                    ..Model::default()
                };
                // A provider configured with several ids maps to several
                // entries; upstream ids stay as written.
                if !self
                    .models
                    .iter()
                    .any(|m| m.name == entry.name && m.base_url == entry.base_url)
                {
                    self.models.push(entry);
                }
            }
        }

        if let Some((completion, reasoning)) = active_models {
            self.completion_model = self.completion_model.take().or(completion);
            self.reasoning_model = self.reasoning_model.take().or(reasoning);
        }
        if self.reasoning_model.is_none() {
            self.reasoning_model = self.completion_model.clone();
        }
        self.active_provider = String::new();

        if !providers.is_empty() {
            tracing::info!(
                "migrated {} provider(s) into {} model entr{}",
                providers.len(),
                self.models.len(),
                if self.models.len() == 1 { "y" } else { "ies" }
            );
        }
    }

    /// Every entry named `name`, in declaration order (the pool).
    pub fn pool(&self, name: &str) -> Vec<&Model> {
        self.models.iter().filter(|m| m.name == name).collect()
    }

    /// The routing strategy in effect.
    pub fn routing_strategy(&self) -> Routing {
        Routing::parse(&self.routing).unwrap_or_default()
    }

    /// Apply the routing strategy to one pool. `first` always takes the first
    /// entry; the other strategies spread across the whole pool.
    fn pick_from<'a>(&self, pool: &[&'a Model]) -> Option<&'a Model> {
        match pool.len() {
            0 => None,
            1 => Some(pool[0]),
            len => {
                let index = match self.routing_strategy() {
                    Routing::First => 0,
                    Routing::RoundRobin => ROUND_ROBIN.fetch_add(1, Ordering::Relaxed) % len,
                    Routing::Shuffle => {
                        // uuid v4 gives cheap per-process entropy without a
                        // dedicated RNG dependency.
                        (uuid::Uuid::new_v4().as_u128() as usize) % len
                    }
                };
                Some(pool[index])
            }
        }
    }

    /// Pick one entry from the pool named `name` according to `routing`.
    pub fn pick(&self, name: &str) -> Option<&Model> {
        self.pick_from(&self.pool(name))
    }

    /// Pick an entry that can be used without a network round trip.
    ///
    /// A model name may be shared by several endpoints (a pool). When one of
    /// them is missing local credentials (a logged-out Klava entry, a Qwen
    /// session, an unset API-key env var), routing skips it instead of sending
    /// the request into a guaranteed auth failure. If *no* member is usable,
    /// the normal pick is returned so the request fails with that provider's
    /// own, specific error rather than a generic "no model" one.
    pub fn pick_usable(&self, name: &str) -> Option<&Model> {
        let pool = self.pool(name);
        let usable: Vec<&Model> = pool.iter().copied().filter(|m| m.is_usable()).collect();
        if usable.is_empty() {
            self.pick_from(&pool)
        } else {
            self.pick_from(&usable)
        }
    }

    /// The entries `pick` may select for `name`: with `routing = "first"` the
    /// later members of a pool are unreachable — except that an unusable first
    /// member is skipped, exactly like [`Self::pick_usable`] does.
    pub fn routable_pool(&self, name: &str) -> Vec<&Model> {
        let pool = self.pool(name);
        if pool.len() > 1 && self.routing_strategy() == Routing::First {
            let usable: Vec<&Model> = pool.iter().copied().filter(|m| m.is_usable()).collect();
            if let Some(first) = usable.first() {
                return vec![*first];
            }
            pool.into_iter().take(1).collect()
        } else {
            pool
        }
    }

    /// Entries that provider readiness must check before the proxy starts.
    ///
    /// Only providers that may actually serve this run are included: the
    /// completion and reasoning defaults, plus the search model when web
    /// search is actually available (which already implies a usable Klava
    /// session). Entries that cannot be used locally (for example a
    /// logged-out `type = "klava"` entry) are skipped when another pool member
    /// is usable, because routing will not pick them. If a whole pool is
    /// unusable, one entry is still returned so the login flow can repair it.
    ///
    /// Unused `[[models]]` entries are deliberately absent: a custom
    /// OpenAI-compatible setup must keep working with Klava logged out or
    /// with the Klava API down. Web search is optional and fail-open, so a
    /// logged-out search entry never blocks startup either.
    pub fn startup_entries(&self) -> Vec<&Model> {
        let mut names: Vec<String> = Vec::new();
        for name in [
            self.resolve_completion_model(),
            self.resolve_reasoning_model(),
        ]
        .into_iter()
        .flatten()
        {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        if self.websearch_available() {
            let engine = crate::search::settings::Engine::parse(&self.search_engine);
            let search_name = match crate::search::backend::resolve(self, engine) {
                Some(crate::search::backend::Backend::Gateway) => self.resolve_search_model(),
                Some(crate::search::backend::Backend::CommandCode) => self
                    .commandcode_search_config()
                    .map(|cfg| cfg.synthesis.name),
                Some(crate::search::backend::Backend::OpenRouter) => {
                    self.openrouter_entry().map(|m| m.name.clone())
                }
                Some(crate::search::backend::Backend::Yandex) => {
                    self.native_search_entry().map(|m| m.name.clone())
                }
                None => None,
            };
            if let Some(name) = search_name
                && !names.contains(&name)
            {
                names.push(name);
            }
        }

        let mut entries = Vec::new();
        for name in names {
            let pool = self.routable_pool(&name);
            let usable: Vec<&Model> = pool.iter().copied().filter(|m| m.is_usable()).collect();
            if usable.is_empty() {
                entries.extend(pool.first().copied());
            } else {
                entries.extend(usable);
            }
        }
        entries
    }

    /// Model used for ordinary requests.
    pub fn default_completion(&self) -> Option<&Model> {
        self.completion_model
            .as_deref()
            .and_then(|name| self.pick_usable(name))
            .or_else(|| {
                let first = self.models.first()?;
                self.pick_usable(&first.name)
            })
    }

    /// Model used for reasoning requests; falls back to the completion one.
    pub fn default_reasoning(&self) -> Option<&Model> {
        self.reasoning_model
            .as_deref()
            .and_then(|name| self.pick_usable(name))
            .or_else(|| self.default_completion())
    }

    /// Resolve the model for one client request.
    ///
    /// A model name the client sent that matches a `[[models]]` entry routes
    /// to that pool; anything else (unknown name, empty, the placeholder ids
    /// some harnesses send) falls back to the configured defaults.
    ///
    /// Claude Code appends a `[1m]` tag to request the 1M-context variant
    /// (`moonshotai/kimi-k3.1-pro[1m]`). The tag is not part of the model id,
    /// so it is stripped before matching — otherwise the request silently
    /// falls back to the default model instead of the one the user picked.
    pub fn resolve_request_model(&self, requested: &str, is_reasoning: bool) -> Option<&Model> {
        let requested = strip_context_suffix(requested.trim());
        if !requested.is_empty()
            && let Some(model) = self.pick_usable(requested)
        {
            return Some(model);
        }
        if is_reasoning {
            self.default_reasoning()
        } else {
            self.default_completion()
        }
    }

    /// The model behind `name` (pool routing applies). Used by nested calls
    /// and extensions that name a model.
    pub fn resolve_model(&self, name: &str) -> Option<&Model> {
        self.pick_usable(strip_context_suffix(name.trim()))
    }

    /// Distinct model names, in declaration order — what harnesses see.
    pub fn model_names(&self) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for model in &self.models {
            if !names.contains(&model.name) {
                names.push(model.name.clone());
            }
        }
        names
    }

    /// The decide model entry. `None` means "use the klava gateway with the
    /// saved login" (the zero-config default); an ambiguous name yields
    /// `Err` because a classifier must be deterministic.
    pub fn decide_entry(&self) -> Result<Option<&Model>> {
        let name = self.resolve_decide_model();
        let pool: Vec<&Model> = self.models.iter().filter(|m| m.name == name).collect();
        match pool.len() {
            0 => Ok(None),
            1 => Ok(Some(pool[0])),
            n => Err(Error::AmbiguousModel(name, n)),
        }
    }

    /// Resolve the active completion model for the default entry.
    pub fn resolve_completion_model(&self) -> Option<String> {
        self.default_completion().map(|m| m.name.clone())
    }

    /// Resolve the active reasoning model for the default entry.
    pub fn resolve_reasoning_model(&self) -> Option<String> {
        self.default_reasoning().map(|m| m.name.clone())
    }

    /// Base URL of the default completion model.
    pub fn resolve_base_url(&self) -> Option<String> {
        self.default_completion()?.resolve_base_url()
    }

    /// API key of the default completion model.
    pub fn resolve_api_key(&self) -> Option<String> {
        self.default_completion()?.api_key()
    }

    pub fn save(&self) -> Result<()> {
        let path = Config::get_path();
        confy::store_path(path, self)?;
        Ok(())
    }

    /// Partial update of config (only writes provided fields)
    pub fn update<F>(mut self, update_fn: F) -> Result<Self>
    where
        F: FnOnce(&mut Self),
    {
        update_fn(&mut self);
        self.save()?;
        Ok(self)
    }

    /// Validate base URL format
    pub fn validate_base_url(&self, base_url: &str) -> Result<()> {
        if !base_url.starts_with("http://") && !base_url.starts_with("https://") {
            return Err(Error::InvalidBaseUrl(base_url.to_string()));
        }
        Ok(())
    }

    /// Validate configuration is complete for running
    pub fn validate_complete(&self) -> Result<()> {
        if self.models.is_empty() {
            return Err(Error::NoModelsConfigured);
        }

        for name in [&self.completion_model, &self.reasoning_model]
            .into_iter()
            .flatten()
        {
            if self.pool(name).is_empty() {
                return Err(Error::MissingModel(name.clone()));
            }
        }

        // Every entry that can actually be picked must be usable, so a broken
        // pool member surfaces at startup instead of on some random request.
        let mut checked: Vec<String> = Vec::new();
        for name in [
            self.resolve_completion_model(),
            self.resolve_reasoning_model(),
            self.resolve_search_model(),
        ]
        .into_iter()
        .flatten()
        {
            if checked.contains(&name) {
                continue;
            }
            let pool = self.pool(&name);
            if pool.is_empty() {
                return Err(Error::MissingModel(name));
            }
            for entry in pool {
                entry.validate_config(self)?;
            }
            checked.push(name);
        }

        // The decide model must be unambiguous when the config names one of
        // the configured entries.
        self.decide_entry()?;

        // Effort values are free-form strings in TOML; catch a typo here
        // rather than silently ignoring it on every request.
        crate::effort::validate(self)?;

        Ok(())
    }

    /// Upstream chat completions URL for the default model.
    pub fn chat_completions_url(&self) -> String {
        self.default_completion()
            .and_then(|m| m.chat_completions_url())
            .expect("Base URL not configured for the default model")
    }

    /// Model used for web-search requests: the explicit `search_model` when
    /// set, otherwise the completion model.
    ///
    /// A name that is not configured is returned as-is (so the caller reports
    /// `MissingModel` instead of silently searching through some other model).
    pub fn resolve_search_model(&self) -> Option<String> {
        if let Some(search) = self.search_model.as_ref().filter(|m| !m.is_empty()) {
            return Some(search.clone());
        }
        if let Some(completion) = self.completion_model.as_ref().filter(|m| !m.is_empty()) {
            return Some(completion.clone());
        }
        self.models.first().map(|m| m.name.clone())
    }

    /// The decide model used by every classifier call (search tuning and the
    /// nested-call gate). Empty falls back to the built-in default.
    pub fn resolve_decide_model(&self) -> String {
        let chosen = self.decide_model.trim();
        if chosen.is_empty() {
            crate::decision::DEFAULT_DECIDE_MODEL.to_string()
        } else {
            chosen.to_string()
        }
    }

    /// Whether web search should be active for this setup: enabled in config
    /// and at least one transport can run (the Klava gateway, a direct
    /// OpenRouter/CommandCode model, or Yandex Search credentials).
    pub fn websearch_available(&self) -> bool {
        self.enable_websearch
            && crate::search::backend::resolve(
                self,
                crate::search::settings::Engine::parse(&self.search_engine),
            )
            .is_some()
    }

    /// The selected search model's routable entry (the search model when
    /// configured, otherwise the completion model).
    pub fn search_model_entry(&self) -> Option<&Model> {
        let name = self.resolve_search_model()?;
        self.resolve_model(&name)
    }

    /// A `type = "klava"` entry from the search model's pool that has
    /// credentials. Pools may mix endpoints, but the plugin search backend is
    /// a klava gateway feature, so this always selects a klava entry.
    pub fn gateway_entry(&self) -> Option<&Model> {
        let name = self.resolve_search_model()?;
        self.pool(&name)
            .into_iter()
            .find(|m| m.is_klava() && m.has_klava_auth())
    }

    /// Backwards-compatible name for [`Self::gateway_entry`].
    pub fn search_entry(&self) -> Option<&Model> {
        self.gateway_entry()
    }

    /// A usable OpenRouter entry for direct plugin search.
    pub fn openrouter_entry(&self) -> Option<&Model> {
        if let Some(entry) = self
            .search_model_entry()
            .filter(|m| m.is_openrouter() && m.api_key().is_some())
        {
            return Some(entry);
        }
        if let Some(entry) = self
            .default_completion()
            .filter(|m| m.is_openrouter() && m.api_key().is_some())
        {
            return Some(entry);
        }
        self.models
            .iter()
            .find(|m| m.is_openrouter() && m.api_key().is_some())
    }

    /// The first usable CommandCode entry, preferring the search and
    /// completion models.
    pub fn commandcode_entry(&self) -> Option<&Model> {
        for entry in [self.search_model_entry(), self.default_completion()]
            .into_iter()
            .flatten()
        {
            if entry.is_commandcode() && entry.is_usable() {
                return Some(entry);
            }
        }
        self.models
            .iter()
            .find(|m| m.is_commandcode() && m.is_usable())
    }

    /// Resolve CommandCode's web-search key and URL. The key comes from the
    /// CommandCode model entry (inline key or `api_key_name`), then
    /// `COMMANDCODE_API_KEY`, then `CMD_API_KEY`.
    pub fn commandcode_search_config(&self) -> Option<CommandCodeSearchConfig> {
        let entry = self.commandcode_entry();
        let key = entry
            .and_then(Model::api_key)
            .or_else(|| env_nonempty("COMMANDCODE_API_KEY"))
            .or_else(|| env_nonempty("CMD_API_KEY"))?;
        let url = nonempty(self.search_commandcode_url.clone())
            .or_else(|| env_nonempty("COMMANDCODE_WEB_SEARCH_URL"))
            .or_else(|| entry.and_then(commandcode_web_search_url))
            .unwrap_or_else(|| "https://api.commandcode.ai/v1/web-search".to_string());
        let fetch_url = env_nonempty("COMMANDCODE_WEB_FETCH_URL").unwrap_or_else(|| {
            if let Some(base) = url.strip_suffix("/web-search") {
                format!("{base}/web-fetch")
            } else if let Ok(parsed) = reqwest::Url::parse(&url) {
                let host = parsed.host_str().map(|h| format!("{}://{}", parsed.scheme(), h));
                host.map(|h| format!("{h}/v1/web-fetch"))
                    .unwrap_or_else(|| "https://api.commandcode.ai/v1/web-fetch".to_string())
            } else {
                "https://api.commandcode.ai/v1/web-fetch".to_string()
            }
        });
        let synthesis = entry
            .cloned()
            .or_else(|| self.native_search_entry().cloned())?;
        Some(CommandCodeSearchConfig {
            key,
            url,
            fetch_url,
            synthesis,
        })
    }

    /// The model used for native-search synthesis. Prefer a non-Klava entry so
    /// search works with no gateway, then fall back to whatever is usable.
    pub fn native_search_entry(&self) -> Option<&Model> {
        if let Some(entry) = self
            .search_model_entry()
            .filter(|m| !m.is_klava() && m.is_usable())
        {
            return Some(entry);
        }
        if let Some(entry) = self
            .default_completion()
            .filter(|m| !m.is_klava() && m.is_usable())
        {
            return Some(entry);
        }
        if let Some(entry) = self.models.iter().find(|m| !m.is_klava() && m.is_usable()) {
            return Some(entry);
        }
        self.search_model_entry()
            .filter(|m| m.is_usable())
            .or_else(|| self.default_completion())
    }

    /// Resolve Yandex Search API credentials from config or the environment.
    /// Both the key and folder id are required.
    pub fn yandex_search_config(&self) -> Option<YandexSearchConfig> {
        let api_key = nonempty(self.search_yandex_api_key.clone())
            .or_else(|| env_nonempty("YANDEX_SEARCH_API_KEY"))?;
        let folder_id = nonempty(self.search_yandex_folder_id.clone())
            .or_else(|| env_nonempty("YANDEX_FOLDER_ID"))?;
        let url = nonempty(self.search_yandex_url.clone())
            .or_else(|| env_nonempty("YANDEX_SEARCH_URL"))
            .unwrap_or_else(default_yandex_url);
        let search_type = nonempty(self.search_yandex_type.clone())
            .or_else(|| env_nonempty("YANDEX_SEARCH_TYPE"))
            .unwrap_or_else(|| "SEARCH_TYPE_RU".to_string());
        let l10n = nonempty(self.search_yandex_l10n.clone())
            .or_else(|| env_nonempty("YANDEX_L10N"))
            .unwrap_or_else(|| "LOCALIZATION_RU".to_string());
        Some(YandexSearchConfig {
            api_key,
            folder_id,
            url: url.trim_end_matches('/').to_string(),
            search_type,
            l10n,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::{JigorBackend, Type as ProviderType};

    fn model(name: &str, base_url: &str) -> Model {
        Model {
            name: name.to_string(),
            provider_type: ProviderType::OpenAICompatible,
            base_url: Some(base_url.to_string()),
            ..Model::default()
        }
    }

    #[test]
    fn test_config_default_creates_empty_models() {
        let config = Config::default();
        assert!(config.models.is_empty());
        assert!(config.completion_model.is_none());
        assert_eq!(config.routing_strategy(), Routing::Shuffle);
    }

    #[test]
    fn the_decide_model_is_shared_and_the_nested_call_proof_is_on_by_default() {
        let config = Config::default();
        assert!(config.require_decide_for_nested_calls);
        assert_eq!(
            config.resolve_decide_model(),
            crate::decision::DEFAULT_DECIDE_MODEL
        );
        // No configured entry: the decide model falls back to the gateway.
        assert!(config.decide_entry().unwrap().is_none());
    }

    #[test]
    fn decide_model_is_universal_and_falls_back_to_the_default() {
        let mut config = Config {
            decide_model: "custom/decider".to_string(),
            ..Config::default()
        };
        assert_eq!(config.resolve_decide_model(), "custom/decider");

        config.decide_model = "  ".to_string();
        assert_eq!(
            config.resolve_decide_model(),
            crate::decision::DEFAULT_DECIDE_MODEL
        );
    }

    #[test]
    fn legacy_search_decide_model_is_accepted_as_an_alias() {
        let config: Config = toml::from_str(
            r#"
port = 48017
search_decide_model = "legacy/decider"
"#,
        )
        .expect("legacy config parses");
        assert_eq!(config.decide_model, "legacy/decider");
        assert_eq!(config.resolve_decide_model(), "legacy/decider");
    }

    #[test]
    fn decide_model_entry_is_found_by_its_model_name() {
        let mut config = Config {
            models: vec![
                model("chat", "https://openrouter.ai/api"),
                model("typesafe/jev-1.13", "https://openrouter.ai/api"),
            ],
            ..Config::default()
        };
        config.decide_model = "typesafe/jev-1.13".to_string();
        let entry = config.decide_entry().unwrap().unwrap();
        assert_eq!(entry.jigor_backend(), Some(JigorBackend::Openrouter));
    }

    #[test]
    fn an_ambiguous_decide_model_is_an_error() {
        let mut config = Config {
            models: vec![
                model("decider", "https://openrouter.ai/api"),
                model(
                    "decider",
                    "https://api.cloudflare.com/client/v4/accounts/a/ai/v1",
                ),
            ],
            ..Config::default()
        };
        config.decide_model = "decider".to_string();
        assert!(matches!(
            config.decide_entry(),
            Err(Error::AmbiguousModel(_, 2))
        ));
    }

    #[test]
    fn request_model_wins_over_the_default() {
        let config = Config {
            completion_model: Some("default".to_string()),
            models: vec![
                model("default", "https://a.example"),
                model("special", "https://b.example"),
            ],
            ..Config::default()
        };
        assert_eq!(
            config
                .resolve_request_model("special", false)
                .unwrap()
                .base_url
                .as_deref(),
            Some("https://b.example")
        );
    }

    #[test]
    fn context_suffix_is_stripped_before_matching() {
        let config = Config {
            completion_model: Some("chat".to_string()),
            reasoning_model: Some("think".to_string()),
            models: vec![
                model("chat", "https://chat.example"),
                model("think", "https://think.example"),
            ],
            ..Config::default()
        };
        // Claude Code appends `[1m]` for 1M-context requests. The tag must not
        // defeat routing: without stripping, this falls back to `chat`.
        assert_eq!(
            config
                .resolve_request_model("think[1m]", false)
                .unwrap()
                .name,
            "think"
        );
        assert_eq!(
            config.resolve_request_model("chat[1m]", true).unwrap().name,
            "chat"
        );
        assert_eq!(config.resolve_model("think[1m]").unwrap().name, "think");
    }

    #[test]
    fn unknown_request_model_falls_back_to_the_active_defaults() {
        let config = Config {
            completion_model: Some("chat".to_string()),
            reasoning_model: Some("think".to_string()),
            models: vec![
                model("chat", "https://chat.example"),
                model("think", "https://think.example"),
            ],
            ..Config::default()
        };
        assert_eq!(
            config.resolve_request_model("klava", false).unwrap().name,
            "chat"
        );
        assert_eq!(
            config
                .resolve_request_model("claude-opus-5", true)
                .unwrap()
                .name,
            "think"
        );
        assert_eq!(
            config.resolve_request_model("", false).unwrap().name,
            "chat"
        );
    }

    #[test]
    fn reasoning_defaults_to_the_completion_model() {
        let config = Config {
            completion_model: Some("chat".to_string()),
            models: vec![model("chat", "https://chat.example")],
            ..Config::default()
        };
        assert_eq!(config.default_reasoning().unwrap().name, "chat");
    }

    #[test]
    fn routing_first_picks_the_first_entry_of_a_pool() {
        let config = Config {
            routing: "first".to_string(),
            models: vec![
                model("dup", "https://one.example"),
                model("dup", "https://two.example"),
            ],
            ..Config::default()
        };
        for _ in 0..5 {
            assert_eq!(
                config.pick("dup").unwrap().base_url.as_deref(),
                Some("https://one.example")
            );
        }
    }

    #[test]
    fn routing_round_robin_cycles_through_the_pool() {
        let config = Config {
            routing: "round_robin".to_string(),
            models: vec![
                model("dup", "https://one.example"),
                model("dup", "https://two.example"),
            ],
            ..Config::default()
        };
        let picks: Vec<String> = (0..4)
            .map(|_| config.pick("dup").unwrap().base_url.clone().unwrap())
            .collect();
        assert_eq!(
            picks,
            vec![
                "https://one.example",
                "https://two.example",
                "https://one.example",
                "https://two.example"
            ]
        );
    }

    #[test]
    fn routing_shuffle_stays_inside_the_pool() {
        let config = Config {
            models: vec![
                model("dup", "https://one.example"),
                model("dup", "https://two.example"),
            ],
            ..Config::default()
        };
        for _ in 0..20 {
            let picked = config.pick("dup").unwrap();
            assert!(
                picked.base_url.as_deref() == Some("https://one.example")
                    || picked.base_url.as_deref() == Some("https://two.example")
            );
        }
    }

    #[test]
    fn model_names_are_distinct_and_ordered() {
        let config = Config {
            models: vec![
                model("b", "https://one.example"),
                model("a", "https://two.example"),
                model("b", "https://three.example"),
            ],
            ..Config::default()
        };
        assert_eq!(config.model_names(), vec!["b", "a"]);
    }

    #[test]
    fn chat_completions_url_uses_the_default_model() {
        let config = Config {
            completion_model: Some("immerse".to_string()),
            models: vec![Model {
                chat_completions_path: Some("/v1/endpoints/generate/chat/completions".to_string()),
                ..model("immerse", "https://chat.immers.cloud/")
            }],
            ..Config::default()
        };
        assert_eq!(
            config.chat_completions_url(),
            "https://chat.immers.cloud/v1/endpoints/generate/chat/completions"
        );
    }

    #[test]
    fn validate_rejects_an_empty_config() {
        let err = Config::default().validate_complete().unwrap_err();
        assert!(matches!(err, Error::NoModelsConfigured));
    }

    #[test]
    fn validate_rejects_a_dangling_default_model_name() {
        let config = Config {
            completion_model: Some("missing".to_string()),
            models: vec![model("chat", "https://chat.example")],
            ..Config::default()
        };
        assert!(matches!(
            config.validate_complete(),
            Err(Error::MissingModel(name)) if name == "missing"
        ));
    }

    #[test]
    fn legacy_providers_migrate_into_models() {
        let mut config: Config = toml::from_str(
            r#"
port = 48017
active_provider = "immers"

[[providers]]
name = "immers"
type = "openai-compatible"
base_url = "https://chat.immers.cloud"
api_key_name = "IMMERSE_TOKEN"
reasoning_model = "deepseek-v4-flash"
completion_model = "deepseek-v4-flash"

[[providers]]
name = "openrouter"
type = "openai-compatible"
base_url = "https://openrouter.ai/api"
api_key_name = "OPENROUTER_API_KEY"
completion_model = "glm-5.1"
reasoning_model = "glm-5.1"
"#,
        )
        .unwrap();

        assert!(config.apply_legacy_aliases());
        assert!(config.providers.is_empty());
        assert!(config.active_provider.is_empty());
        assert_eq!(config.model_names(), vec!["deepseek-v4-flash", "glm-5.1"]);
        assert_eq!(
            config.completion_model.as_deref(),
            Some("deepseek-v4-flash")
        );
        assert_eq!(config.reasoning_model.as_deref(), Some("deepseek-v4-flash"));

        let immersive = config.pick("deepseek-v4-flash").unwrap();
        assert_eq!(
            immersive.base_url.as_deref(),
            Some("https://chat.immers.cloud")
        );
        assert_eq!(immersive.api_key_name.as_deref(), Some("IMMERSE_TOKEN"));
        assert!(
            immersive.reasoning_model.is_none(),
            "legacy fields are cleared"
        );
    }

    #[test]
    fn migration_keeps_an_active_providers_distinct_models() {
        let mut config: Config = toml::from_str(
            r#"
port = 48017
active_provider = "p"

[[providers]]
name = "p"
type = "openai-compatible"
base_url = "https://p.example"
api_key = "k"
completion_model = "chat"
reasoning_model = "think"
"#,
        )
        .unwrap();
        config.apply_legacy_aliases();
        assert_eq!(config.model_names(), vec!["chat", "think"]);
        assert_eq!(config.completion_model.as_deref(), Some("chat"));
        assert_eq!(config.reasoning_model.as_deref(), Some("think"));
    }

    #[test]
    fn migrating_twice_is_a_no_op() {
        let mut config = Config {
            models: vec![model("chat", "https://chat.example")],
            completion_model: Some("chat".to_string()),
            ..Config::default()
        };
        assert!(!config.apply_legacy_aliases());
        assert_eq!(config.models.len(), 1);
    }

    #[test]
    fn model_entries_round_trip_through_toml() {
        let config = Config {
            completion_model: Some("~deepseek/deepseek-flash-latest".to_string()),
            reasoning_model: Some("~deepseek/deepseek-flash-latest".to_string()),
            models: vec![Model {
                model: Some("deepseek/deepseek-flash-latest".to_string()),
                ..model(
                    "~deepseek/deepseek-flash-latest",
                    "https://openrouter.ai/api",
                )
            }],
            ..Config::default()
        };
        let text = toml::to_string_pretty(&config).unwrap();
        let back: Config = toml::from_str(&text).unwrap();
        assert_eq!(back.model_names(), config.model_names());
        assert_eq!(
            back.pick("~deepseek/deepseek-flash-latest")
                .unwrap()
                .upstream_model(),
            "deepseek/deepseek-flash-latest"
        );
        assert!(
            text.contains("model = \"deepseek/deepseek-flash-latest\""),
            "{text}"
        );
        assert!(!text.contains("upstream_model"), "{text}");
        assert!(!text.contains("providers"), "{text}");
    }

    #[test]
    fn legacy_upstream_model_deserializes_as_model() {
        let config: Config = toml::from_str(
            r#"
port = 48017

[[models]]
name = "friendly"
type = "openai-compatible"
base_url = "https://openrouter.ai/api"
upstream_model = "vendor/real-id"
"#,
        )
        .unwrap();

        let entry = &config.models[0];
        assert_eq!(entry.name, "friendly");
        assert_eq!(entry.model.as_deref(), Some("vendor/real-id"));
        assert_eq!(entry.upstream_model(), "vendor/real-id");

        let text = toml::to_string_pretty(&config).unwrap();
        assert!(text.contains("model = \"vendor/real-id\""), "{text}");
        assert!(!text.contains("upstream_model"), "{text}");
    }

    #[test]
    fn an_omitted_model_falls_back_to_the_public_name() {
        let config: Config = toml::from_str(
            r#"
port = 48017

[[models]]
name = "vendor/real-id"
type = "openai-compatible"
base_url = "https://openrouter.ai/api"
"#,
        )
        .unwrap();

        let entry = &config.models[0];
        assert_eq!(entry.model, None);
        assert_eq!(entry.upstream_model(), "vendor/real-id");
        let text = toml::to_string_pretty(&config).unwrap();
        assert!(
            !text.lines().any(|line| line.starts_with("model = ")),
            "{text}"
        );
    }

    #[test]
    fn a_config_with_models_never_serializes_legacy_keys() {
        let config = Config {
            routing: "round_robin".to_string(),
            models: vec![Model {
                api_key_name: Some("OPENROUTER_API_KEY".to_string()),
                ..model("glm-5.1", "https://openrouter.ai/api")
            }],
            completion_model: Some("glm-5.1".to_string()),
            ..Config::default()
        };
        let text = toml::to_string_pretty(&config).unwrap();
        assert!(text.contains("routing = \"round_robin\""), "{text}");
        assert!(text.contains("[[models]]"), "{text}");
        assert!(!text.contains("active_provider"), "{text}");
        assert!(!text.contains("[[providers]]"), "{text}");
    }

    #[cfg(feature = "klava")]
    fn klava_entry(name: &str) -> Model {
        Model {
            name: name.to_string(),
            provider_type: ProviderType::Klava,
            ..Model::default()
        }
    }

    #[cfg(feature = "klava")]
    fn openai_entry(name: &str) -> Model {
        model(name, "https://test.example.com")
    }

    /// Point the saved-login check at a nonexistent file and clear the env key,
    /// so Klava looks logged out in a test.
    #[cfg(feature = "klava")]
    fn simulate_logged_out_klava() -> std::path::PathBuf {
        let missing = std::env::temp_dir().join(format!("klava-noauth-{}", std::process::id()));
        unsafe {
            std::env::set_var("KLAVA_AUTH_FILE", &missing);
            std::env::remove_var("KLAVA_API_KEY");
        }
        missing
    }

    #[cfg(feature = "klava")]
    #[test]
    fn startup_entries_skip_unused_provider_entries() {
        let _guard = AUTH_FILE_TEST_LOCK.lock().unwrap();
        let missing = simulate_logged_out_klava();

        // A custom OpenAI-compatible model is active; the leftover Klava entry
        // is not referenced by any default. It must not force a login.
        let config = Config {
            completion_model: Some("custom".to_string()),
            reasoning_model: Some("custom".to_string()),
            enable_websearch: false,
            models: vec![openai_entry("custom"), klava_entry("klava-model")],
            ..Config::default()
        };
        let names: Vec<&str> = config
            .startup_entries()
            .iter()
            .map(|m| m.name.as_str())
            .collect();
        assert_eq!(names, ["custom"]);

        unsafe {
            std::env::remove_var("KLAVA_AUTH_FILE");
        }
        let _ = std::fs::remove_file(missing);
    }

    #[cfg(feature = "klava")]
    #[test]
    fn startup_entries_skip_a_logged_out_pool_member_when_another_is_usable() {
        let _guard = AUTH_FILE_TEST_LOCK.lock().unwrap();
        let missing = simulate_logged_out_klava();

        // Same model name on Klava and a custom endpoint. Klava is logged out,
        // so routing must pick the custom entry and startup must not prompt.
        let config = Config {
            completion_model: Some("model".to_string()),
            routing: "shuffle".to_string(),
            enable_websearch: false,
            models: vec![openai_entry("model"), klava_entry("model")],
            ..Config::default()
        };
        let entries = config.startup_entries();
        assert_eq!(entries.len(), 1);
        assert!(!entries[0].is_klava());
        assert!(!config.pick_usable("model").unwrap().is_klava());
        assert!(!config.default_completion().unwrap().is_klava());

        unsafe {
            std::env::remove_var("KLAVA_AUTH_FILE");
        }
        let _ = std::fs::remove_file(missing);
    }

    #[cfg(feature = "klava")]
    #[test]
    fn startup_entries_keep_the_only_pool_member_so_login_can_run() {
        let _guard = AUTH_FILE_TEST_LOCK.lock().unwrap();
        let missing = simulate_logged_out_klava();

        let config = Config {
            completion_model: Some("klava".to_string()),
            enable_websearch: false,
            models: vec![klava_entry("klava")],
            ..Config::default()
        };
        let entries = config.startup_entries();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].is_klava());

        unsafe {
            std::env::remove_var("KLAVA_AUTH_FILE");
        }
        let _ = std::fs::remove_file(missing);
    }

    #[cfg(feature = "klava")]
    #[test]
    fn first_routing_ignores_later_pool_members() {
        let config = Config {
            completion_model: Some("model".to_string()),
            routing: "first".to_string(),
            enable_websearch: false,
            models: vec![openai_entry("model"), klava_entry("model")],
            ..Config::default()
        };
        let entries = config.startup_entries();
        assert_eq!(entries.len(), 1);
        assert!(!entries[0].is_klava());
    }

    #[cfg(feature = "klava")]
    #[test]
    fn first_routing_skips_an_unusable_first_member() {
        let _guard = AUTH_FILE_TEST_LOCK.lock().unwrap();
        let missing = simulate_logged_out_klava();

        // Declaration order puts the logged-out Klava entry first, but routing
        // still picks the usable custom entry, so startup must not prompt.
        let config = Config {
            completion_model: Some("model".to_string()),
            routing: "first".to_string(),
            enable_websearch: false,
            models: vec![klava_entry("model"), openai_entry("model")],
            ..Config::default()
        };
        let entries = config.startup_entries();
        assert_eq!(entries.len(), 1);
        assert!(!entries[0].is_klava());

        unsafe {
            std::env::remove_var("KLAVA_AUTH_FILE");
        }
        let _ = std::fs::remove_file(missing);
    }

    #[cfg(feature = "klava")]
    #[test]
    fn startup_entries_include_the_explicit_search_model() {
        let config = Config {
            completion_model: Some("custom".to_string()),
            search_model: Some("search".to_string()),
            enable_websearch: true,
            models: vec![
                openai_entry("custom"),
                Model {
                    api_key: Some("sk-test".to_string()),
                    ..klava_entry("search")
                },
            ],
            ..Config::default()
        };
        let names: Vec<&str> = config
            .startup_entries()
            .iter()
            .map(|m| m.name.as_str())
            .collect();
        assert_eq!(names, ["custom", "search"]);
    }

    #[cfg(feature = "klava")]
    #[test]
    fn startup_entries_skip_a_logged_out_search_model() {
        let _guard = AUTH_FILE_TEST_LOCK.lock().unwrap();
        let missing = simulate_logged_out_klava();

        // Web search explicitly names a Klava entry, but there is no session:
        // search is off, so startup must not force a login for it.
        let config = Config {
            completion_model: Some("custom".to_string()),
            search_model: Some("search".to_string()),
            enable_websearch: true,
            search_backend: "gateway".to_string(),
            models: vec![openai_entry("custom"), klava_entry("search")],
            ..Config::default()
        };
        let names: Vec<&str> = config
            .startup_entries()
            .iter()
            .map(|m| m.name.as_str())
            .collect();
        assert_eq!(names, ["custom"]);
        assert!(!config.websearch_available());

        unsafe {
            std::env::remove_var("KLAVA_AUTH_FILE");
        }
        let _ = std::fs::remove_file(missing);
    }

    #[cfg(feature = "klava")]
    #[test]
    fn websearch_uses_a_klava_entry_from_the_pool() {
        // The same name on klava and OpenRouter: the search backend is the
        // klava entry, not whichever `routing` picks for chat.
        let _guard = AUTH_FILE_TEST_LOCK.lock().unwrap();
        unsafe {
            std::env::set_var("KLAVA_API_KEY", "sk-test");
        }
        let mut klava = klava_entry("model");
        klava.api_key_name = Some("KLAVA_API_KEY".to_string());
        let config = Config {
            completion_model: Some("model".to_string()),
            routing: "first".to_string(),
            models: vec![openai_entry("model"), klava],
            enable_websearch: true,
            ..Config::default()
        };
        assert_eq!(config.pool("model").len(), 2);
        // Despite `routing = "first"` landing on the OpenRouter entry…
        assert!(!config.pick("model").unwrap().is_klava());
        // …the search entry is the klava one.
        assert!(config.search_entry().unwrap().is_klava());
        assert!(config.websearch_available());
        unsafe {
            std::env::remove_var("KLAVA_API_KEY");
        }
    }

    #[cfg(feature = "klava")]
    #[test]
    fn gateway_search_requires_a_klava_search_model() {
        let _guard = AUTH_FILE_TEST_LOCK.lock().unwrap();
        let config = Config {
            completion_model: Some("openai".to_string()),
            models: vec![openai_entry("openai")],
            enable_websearch: true,
            search_backend: "gateway".to_string(),
            ..Config::default()
        };
        // Non-klava active model → no gateway search, even with auth env set.
        unsafe {
            std::env::set_var("KLAVA_API_KEY", "sk-test");
        }
        assert!(!config.websearch_available());
        unsafe {
            std::env::remove_var("KLAVA_API_KEY");
        }
    }

    #[cfg(feature = "klava")]
    #[test]
    fn websearch_available_requires_enable_flag() {
        let config = Config {
            completion_model: Some("klava".to_string()),
            models: vec![Model {
                api_key: Some("sk-test".to_string()),
                ..klava_entry("klava")
            }],
            enable_websearch: false,
            ..Config::default()
        };
        assert!(!config.websearch_available());
    }

    #[cfg(feature = "klava")]
    #[test]
    fn websearch_available_true_with_explicit_key() {
        let config = Config {
            completion_model: Some("klava".to_string()),
            models: vec![Model {
                api_key: Some("sk-test".to_string()),
                ..klava_entry("klava")
            }],
            enable_websearch: true,
            ..Config::default()
        };
        assert!(config.websearch_available());
    }

    #[cfg(feature = "klava")]
    #[test]
    fn websearch_available_true_with_env_key() {
        let _guard = AUTH_FILE_TEST_LOCK.lock().unwrap();
        let config = Config {
            completion_model: Some("klava".to_string()),
            models: vec![Model {
                api_key_name: Some("KLAVA_API_KEY".to_string()),
                ..klava_entry("klava")
            }],
            enable_websearch: true,
            ..Config::default()
        };
        unsafe {
            std::env::set_var("KLAVA_API_KEY", "sk-env-key");
        }
        assert!(config.websearch_available());
        unsafe {
            std::env::remove_var("KLAVA_API_KEY");
        }
    }

    /// Serializes tests that point `KLAVA_AUTH_FILE` at temp files: the env
    /// var is process-global and cargo runs tests in parallel.
    #[cfg(feature = "klava")]
    static AUTH_FILE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(feature = "klava")]
    #[test]
    fn websearch_available_false_without_any_auth() {
        let _guard = AUTH_FILE_TEST_LOCK.lock().unwrap();
        // Point the saved-login check at a nonexistent file so the test is
        // hermetic (the dev machine may have a real ~/.local/share login).
        let missing = std::env::temp_dir().join(format!("klava-noauth-{}", std::process::id()));
        unsafe {
            std::env::set_var("KLAVA_AUTH_FILE", &missing);
        }
        let config = Config {
            completion_model: Some("klava".to_string()),
            models: vec![klava_entry("klava")],
            enable_websearch: true,
            search_backend: "gateway".to_string(),
            ..Config::default()
        };
        // No api_key, no api_key_name, no saved login at the pointed path.
        assert!(!config.websearch_available());
        unsafe {
            std::env::remove_var("KLAVA_AUTH_FILE");
        }
        let _ = std::fs::remove_file(&missing);
    }

    #[cfg(feature = "klava")]
    #[test]
    fn websearch_available_true_with_saved_login() {
        let _guard = AUTH_FILE_TEST_LOCK.lock().unwrap();
        // Simulate a `klava login`: a valid credentials file at the pointed path.
        use std::io::Write;
        let path = std::env::temp_dir().join(format!("klava-auth-{}", std::process::id()));
        let creds = serde_json::json!({
            "api_key": "sk_saved_login",
            "key_preview": "sk_saved…",
            "email": "t@example.com",
            "base_url": "https://klava.zatsepin.dev",
            "created_at": "2026-01-01T00:00:00Z"
        });
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(creds.to_string().as_bytes()).unwrap();
        unsafe {
            std::env::set_var("KLAVA_AUTH_FILE", &path);
        }
        let config = Config {
            completion_model: Some("klava".to_string()),
            models: vec![klava_entry("klava")],
            enable_websearch: true,
            ..Config::default()
        };
        assert!(config.websearch_available());
        unsafe {
            std::env::remove_var("KLAVA_AUTH_FILE");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(feature = "klava")]
    #[test]
    fn websearch_available_with_direct_commandcode() {
        let config = Config {
            completion_model: Some("cmd".to_string()),
            models: vec![Model {
                name: "cmd".to_string(),
                provider_type: crate::providers::Type::OpenAICompatible,
                base_url: Some("https://api.commandcode.ai/provider".to_string()),
                api_key: Some("sk-cc".to_string()),
                model: Some("deepseek/deepseek-v4.1-flash".to_string()),
                ..Model::default()
            }],
            enable_websearch: true,
            ..Config::default()
        };
        assert!(config.websearch_available());
        assert_eq!(
            crate::search::backend::resolve(&config, crate::search::settings::Engine::Auto),
            Some(crate::search::backend::Backend::CommandCode)
        );
    }

    #[cfg(feature = "klava")]
    #[test]
    fn websearch_available_with_direct_openrouter() {
        let config = Config {
            completion_model: Some("or".to_string()),
            models: vec![Model {
                name: "or".to_string(),
                provider_type: crate::providers::Type::OpenAICompatible,
                base_url: Some("https://openrouter.ai/api".to_string()),
                api_key: Some("sk-or".to_string()),
                ..Model::default()
            }],
            enable_websearch: true,
            ..Config::default()
        };
        assert!(config.websearch_available());
        assert_eq!(
            crate::search::backend::resolve(&config, crate::search::settings::Engine::Auto),
            Some(crate::search::backend::Backend::OpenRouter)
        );
    }

    #[cfg(feature = "klava")]
    #[test]
    fn websearch_available_with_yandex_credentials() {
        let config = Config {
            completion_model: Some("custom".to_string()),
            models: vec![openai_entry("custom")],
            enable_websearch: true,
            search_backend: "yandex".to_string(),
            search_yandex_api_key: Some("yandex-key".to_string()),
            search_yandex_folder_id: Some("folder".to_string()),
            ..Config::default()
        };
        assert!(config.websearch_available());
        assert_eq!(
            crate::search::backend::resolve(&config, crate::search::settings::Engine::Auto),
            Some(crate::search::backend::Backend::Yandex)
        );
    }

    #[cfg(feature = "klava")]
    #[test]
    fn direct_commandcode_search_can_use_a_non_active_model() {
        let config = Config {
            completion_model: Some("klava".to_string()),
            models: vec![
                Model {
                    api_key: Some("sk-klava".to_string()),
                    ..klava_entry("klava")
                },
                Model {
                    name: "cmd".to_string(),
                    provider_type: crate::providers::Type::OpenAICompatible,
                    base_url: Some("https://api.commandcode.ai/provider".to_string()),
                    api_key: Some("sk-cc".to_string()),
                    ..Model::default()
                },
            ],
            enable_websearch: true,
            search_backend: "commandcode".to_string(),
            ..Config::default()
        };
        let search = config.commandcode_search_config().unwrap();
        assert_eq!(search.key, "sk-cc");
        assert_eq!(search.synthesis.name, "cmd");
        assert!(config.websearch_available());
    }

    #[cfg(feature = "klava")]
    #[test]
    fn websearch_available_false_when_no_active_model() {
        let config = Config {
            completion_model: Some("missing".to_string()),
            models: vec![klava_entry("klava")],
            enable_websearch: true,
            search_backend: "gateway".to_string(),
            ..Config::default()
        };
        assert!(!config.websearch_available());
    }

    #[cfg(feature = "klava")]
    #[test]
    fn klava_model_resolves_default_base_url_without_config() {
        let config = Config {
            completion_model: Some("klava".to_string()),
            models: vec![klava_entry("klava")],
            ..Config::default()
        };
        assert_eq!(
            config.chat_completions_url(),
            "https://klava.zatsepin.dev/api/v1/chat/completions"
        );
    }

    #[cfg(feature = "klava")]
    #[test]
    fn klava_model_resolves_custom_base_url_when_configured() {
        let config = Config {
            completion_model: Some("klava".to_string()),
            models: vec![Model {
                base_url: Some("https://dev.example.com/api".to_string()),
                ..klava_entry("klava")
            }],
            ..Config::default()
        };
        assert_eq!(
            config.chat_completions_url(),
            "https://dev.example.com/api/v1/chat/completions"
        );
    }
}
