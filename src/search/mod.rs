//! Model-decided web search.
//!
//! klava offers a search tool to the harness model and drives the tool loop
//! itself: when the model calls the tool, klava intercepts the call (it is
//! never sent to the client), optionally asks a decision model to tune the
//! search settings, runs the search, and feeds the result back upstream until
//! the model answers normally.
//!
//! The transport is selected by [`backend`]:
//!
//! * the **Klava gateway** runs the OpenRouter-style search plugin server-side
//!   (Yandex Search + synthesis), as before;
//! * a direct **OpenRouter** model runs the same plugin itself;
//! * a direct **CommandCode** model uses the first-party `/v1/web-search`
//!   route (Exa-backed) and synthesizes locally;
//! * **Yandex Search API** credentials run the search directly and synthesize
//!   locally.
//!
//! The last three make web search work with no Klava gateway at all. When the
//! gateway is available it remains the default, so existing setups are
//! unchanged; `search_backend` can force `commandcode`, `yandex`,
//! `openrouter` or `gateway`.

pub mod backend;
pub mod commandcode;
pub mod routing;
pub mod settings;
pub mod stream;
pub mod synth;
pub mod wire;
pub mod xml;
pub mod yandex;

#[cfg(feature = "decide")]
pub mod decide;

pub mod native;

use crate::config::Config;
use crate::error::{Error, Result};
use crate::models::openai;
use reqwest::Client;
use serde_json::{Value, json};
use settings::SearchSettings;

/// One document returned by a direct search backend.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Document {
    pub url: String,
    pub title: String,
    pub snippet: String,
}

impl Document {
    /// Host of the document URL, lowercased.
    pub fn domain(&self) -> String {
        self.url
            .split("://")
            .nth(1)
            .and_then(|rest| rest.split('/').next())
            .unwrap_or("")
            .split(':')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase()
    }
}

/// Apply include/exclude domain filters to direct search results.
pub(crate) fn filter_documents(
    mut documents: Vec<Document>,
    include: &[String],
    exclude: &[String],
) -> Vec<Document> {
    if !include.is_empty() {
        documents.retain(|doc| {
            include
                .iter()
                .any(|domain| host_matches(&doc.domain(), domain))
        });
    }
    if !exclude.is_empty() {
        documents.retain(|doc| {
            !exclude
                .iter()
                .any(|domain| host_matches(&doc.domain(), domain))
        });
    }
    documents
}

fn host_matches(host: &str, domain: &str) -> bool {
    let domain = domain
        .trim()
        .trim_start_matches("www.")
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if domain.is_empty() {
        return false;
    }
    let host = host.trim_start_matches("www.").trim_end_matches('.');
    host == domain || host.ends_with(&format!(".{domain}"))
}

/// Name of the injected search tool, as the model sees it.
pub const TOOL_NAME: &str = "web_search";

/// Name of the injected page-fetch tool.
pub const FETCH_TOOL_NAME: &str = "web_fetch";

/// Add the page-fetch tool to a request if it isn't already present. Called
/// only when a CommandCode fetch backend is configured.
pub fn inject_fetch_tool(req: &mut openai::OpenAIRequest) -> bool {
    let tools = req.tools.get_or_insert_with(Vec::new);
    if tools.iter().any(|t| t.function.name == FETCH_TOOL_NAME) {
        return false;
    }
    tools.push(openai::Tool {
        tool_type: "function".to_string(),
        function: openai::Function {
            name: FETCH_TOOL_NAME.to_string(),
            description: Some(
                "Fetch a web page's content. Use this when you already have a URL and need its \
                 text; combine with web_search when you need to find URLs first."
                    .to_string(),
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Absolute http(s) URL to fetch."
                    },
                    "format": {
                        "type": "string",
                        "enum": ["markdown", "text", "html"],
                        "description": "Optional response format (default markdown)."
                    }
                },
                "required": ["url"]
            }),
        },
    });
    true
}

/// The search tool definition offered to the model.
pub fn tool_definition() -> openai::Tool {
    openai::Tool {
        tool_type: "function".to_string(),
        function: openai::Function {
            name: TOOL_NAME.to_string(),
            description: Some(
                "Search the web for current information. Use this when the answer depends on \
                 recent events, versions, prices, or facts you are not sure about. Returns an \
                 answer with cited sources."
                    .to_string(),
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query, phrased as a complete question or a set of keywords."
                    }
                },
                "required": ["query"]
            }),
        },
    }
}

/// Add the search tool to a request if it isn't already present. Returns
/// `true` when the tool was added.
pub fn inject_tool(req: &mut openai::OpenAIRequest) -> bool {
    let tools = req.tools.get_or_insert_with(Vec::new);
    if tools.iter().any(|t| t.function.name == TOOL_NAME) {
        return false;
    }
    tools.push(tool_definition());
    true
}

/// A search tool call the model made: its call id and the extracted query.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchCall {
    pub id: String,
    pub query: String,
}

/// A page-fetch tool call the model made: its call id, URL and optional format.
#[derive(Debug, Clone, PartialEq)]
pub struct FetchCall {
    pub id: String,
    pub url: String,
    pub format: Option<String>,
}

/// A klava-owned tool call (search or fetch).
#[derive(Debug, Clone, PartialEq)]
pub enum OwnedCall {
    Search(SearchCall),
    Fetch(FetchCall),
}

impl OwnedCall {
    pub fn id(&self) -> &str {
        match self {
            Self::Search(c) => &c.id,
            Self::Fetch(c) => &c.id,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Search(_) => TOOL_NAME,
            Self::Fetch(_) => FETCH_TOOL_NAME,
        }
    }

    pub fn arguments(&self) -> Value {
        match self {
            Self::Search(c) => json!({ "query": c.query }),
            Self::Fetch(c) => match &c.format {
                Some(format) => json!({ "url": c.url, "format": format }),
                None => json!({ "url": c.url }),
            },
        }
    }

    pub fn is_valid(&self) -> bool {
        match self {
            Self::Search(c) => !c.query.trim().is_empty(),
            Self::Fetch(c) => !c.url.trim().is_empty(),
        }
    }
}

/// The tool calls in one assistant turn, split into owned calls (search /
/// fetch) and everything else the client owns.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolCallSplit {
    /// `web_search` calls, in the order the model emitted them.
    pub searches: Vec<SearchCall>,
    /// `web_fetch` calls, in the order the model emitted them.
    pub fetches: Vec<FetchCall>,
    /// Whether the turn also contained calls for tools klava does not own.
    pub has_other_calls: bool,
}

impl ToolCallSplit {
    /// Whether this turn needs search/fetch execution before the model can continue.
    pub fn needs_execution(&self) -> bool {
        !self.searches.is_empty() || !self.fetches.is_empty()
    }

    /// Whether this turn needs search execution (kept for existing callers).
    pub fn needs_search(&self) -> bool {
        !self.searches.is_empty()
    }

    /// All owned calls in emission order.
    pub fn owned_calls(&self) -> Vec<OwnedCall> {
        let mut calls = Vec::with_capacity(self.searches.len() + self.fetches.len());
        for s in &self.searches {
            calls.push(OwnedCall::Search(s.clone()));
        }
        for f in &self.fetches {
            calls.push(OwnedCall::Fetch(f.clone()));
        }
        calls
    }
}

pub(crate) fn split_fetch_call(id: &str, arguments: &str) -> FetchCall {
    let parsed = serde_json::from_str::<Value>(arguments).ok();
    let url = parsed
        .as_ref()
        .and_then(|v| v.get("url").and_then(Value::as_str))
        .unwrap_or("")
        .trim()
        .to_string();
    let format = parsed
        .as_ref()
        .and_then(|v| v.get("format").and_then(Value::as_str))
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "markdown" | "text" | "html"));
    FetchCall {
        id: id.to_string(),
        url,
        format,
    }
}

/// Split the tool calls of a non-streaming response into owned calls and a
/// flag for any other tools. Handles multiple calls in one turn.
pub fn split_tool_calls(resp: &Value) -> ToolCallSplit {
    let Some(calls) = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
    else {
        return ToolCallSplit::default();
    };

    let mut split = ToolCallSplit::default();
    for call in calls {
        let name = call
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str);
        let id = call
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let arguments = call
            .get("function")
            .and_then(|f| f.get("arguments"))
            .and_then(Value::as_str)
            .unwrap_or("");
        match name {
            Some(TOOL_NAME) => split.searches.push(SearchCall {
                id,
                query: extract_query(arguments),
            }),
            Some(FETCH_TOOL_NAME) => split.fetches.push(split_fetch_call(&id, arguments)),
            _ => split.has_other_calls = true,
        }
    }
    split
}

/// Find the first search tool call in a non-streaming response, if any.
pub fn find_search_call(resp: &Value) -> Option<SearchCall> {
    split_tool_calls(resp).searches.into_iter().next()
}

/// Extract the `query` field from a tool call's JSON arguments. Falls back to
/// the raw argument text when it isn't an object with a `query`.
pub(crate) fn extract_query(arguments: &str) -> String {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .and_then(|v| {
            v.get("query")
                .and_then(Value::as_str)
                .map(|s| s.to_string())
        })
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| arguments.trim().to_string())
}

/// Append one assistant turn containing every owned tool call and its results,
/// followed by one `tool` message per call.
pub fn append_tool_results(req: &mut openai::OpenAIRequest, results: &[(OwnedCall, String)]) {
    if results.is_empty() {
        return;
    }

    let tool_calls = results
        .iter()
        .map(|(call, _)| openai::ToolCall {
            id: call.id().to_string(),
            call_type: "function".to_string(),
            function: openai::FunctionCall {
                name: call.name().to_string(),
                arguments: call.arguments().to_string(),
            },
        })
        .collect();

    req.messages.push(openai::Message {
        role: "assistant".to_string(),
        content: None,
        tool_calls: Some(tool_calls),
        tool_call_id: None,
        name: None,
        extra: Default::default(),
    });

    for (call, result) in results {
        req.messages.push(openai::Message {
            role: "tool".to_string(),
            content: Some(openai::MessageContent::Text(result.clone())),
            tool_calls: None,
            tool_call_id: Some(call.id().to_string()),
            name: None,
            extra: Default::default(),
        });
    }
}

/// Convenience wrapper preserving the original search-only signature.
pub fn append_search_results(req: &mut openai::OpenAIRequest, results: &[(SearchCall, String)]) {
    let owned: Vec<(OwnedCall, String)> = results
        .iter()
        .map(|(call, result)| (OwnedCall::Search(call.clone()), result.clone()))
        .collect();
    append_tool_results(req, &owned);
}

/// Append a single search tool call and its result. Convenience wrapper around
/// [`append_search_results`].
pub fn append_search_result(req: &mut openai::OpenAIRequest, call: &SearchCall, result: &str) {
    append_search_results(req, &[(call.clone(), result.to_string())]);
}

/// Build the base settings from config before any decision tuning.
pub fn settings_from_config(config: &Config) -> SearchSettings {
    SearchSettings {
        engine: settings::Engine::parse(&config.search_engine),
        context: settings::ContextSize::parse(&config.search_context),
        max_results: config.search_max_results,
        search_prompt: config.search_prompt.clone(),
        include_domains: config.search_include_domains.clone(),
        exclude_domains: config.search_exclude_domains.clone(),
    }
    .clamped()
}

/// The user's own wording for the current turn: the last user message of an
/// outgoing request. Used only to detect an explicitly named search provider;
/// conversation history is not consulted so an old "use Yandex" (or "don't")
/// cannot leak into a later turn.
pub fn user_context(req: &openai::OpenAIRequest) -> Option<String> {
    let message = req.messages.iter().rev().find(|m| m.role == "user")?;
    let text = match message.content.as_ref()? {
        openai::MessageContent::Text(text) => text.clone(),
        openai::MessageContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                openai::ContentPart::Text { text } => Some(text.as_str()),
                openai::ContentPart::ImageUrl { .. } | openai::ContentPart::Other(_) => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
    };
    (!text.trim().is_empty()).then_some(text)
}

/// Resolve the settings for one query.
///
/// `context` is the user's own wording for this turn (see [`user_context`]),
/// so an explicit "use Yandex" is honored even when the model rewrites the
/// query into a neutral one.
///
/// Precedence, highest first:
/// 1. an explicit `search_engine` in the config (never overridden);
/// 2. a provider named by the user or the query ("search this on Yandex");
/// 3. the decision model, which may refine `auto` into a family or select
///    Yandex for a Russia/CIS query.
///
/// Every step is fail-open: any decision failure keeps the settings resolved
/// so far, so a search still runs.
pub async fn resolve_settings(
    config: &Config,
    query: &str,
    context: Option<&str>,
) -> SearchSettings {
    let base = settings_from_config(config);
    let context: Vec<&str> = context.into_iter().collect();
    let veto = routing::vetoed(query, &context);
    let base = if base.engine == settings::Engine::Auto {
        match routing::explicit_engine_in(query, &context) {
            Some(engine) => SearchSettings { engine, ..base },
            None => base,
        }
    } else {
        base
    };

    // `decide::apply` only rewrites the engine while it is `auto`, so tuning
    // still refines context/breadth for a provider selected above.
    if !config.search_decide {
        return base;
    }
    #[cfg(feature = "decide")]
    let tuned = decide::tune(config, query, base.clone()).await;
    #[cfg(not(feature = "decide"))]
    let tuned = {
        let _ = query;
        base.clone()
    };

    // A user veto ("don't use Yandex") suppresses an engine the decision model
    // inferred; an explicit config value is still the operator's choice.
    if veto && tuned.engine == settings::Engine::Yandex {
        SearchSettings {
            engine: settings::Engine::Auto,
            ..tuned
        }
    } else {
        tuned
    }
}

/// Fetch one URL through the configured CommandCode `/v1/web-fetch` route.
pub async fn execute_fetch(
    client: &Client,
    config: &Config,
    url: &str,
    format: Option<&str>,
) -> Result<String> {
    let search = config.commandcode_search_config().ok_or_else(|| {
        Error::Internal(
            "Web fetch is not configured. Add a CommandCode search model or set \
             COMMANDCODE_API_KEY."
                .to_string(),
        )
    })?;
    klava_wire::search::commandcode::fetch(client, &search.fetch_url, &search.key, url, format)
        .await
        .map_err(Error::Upstream)
}

/// Run one search through the active provider and return its rendered result.
///
/// If the chosen engine is rejected by the backend (some models only support
/// certain engines), the search is retried once with the backend's default
/// engine so a search still happens.
pub async fn execute(
    client: &Client,
    config: &Config,
    query: &str,
    settings: &SearchSettings,
) -> Result<String> {
    execute_with_session(client, config, query, settings, None).await
}

/// Like [`execute`], carrying the conversation session id to the backend so
/// CommandCode routes can bill cached prompt tokens at the cached rate.
pub async fn execute_with_session(
    client: &Client,
    config: &Config,
    query: &str,
    settings: &SearchSettings,
    session_id: Option<&str>,
) -> Result<String> {
    Ok(
        execute_outcome_with_session(client, config, query, settings, session_id)
            .await?
            .render(),
    )
}

/// Run one search and return its structured outcome (answer text plus cited
/// sources). The transport is selected by [`backend::resolve`]; the gateway
/// and OpenRouter paths send a search plugin, while CommandCode and Yandex run
/// their own API and synthesize locally.
pub async fn execute_outcome(
    client: &Client,
    config: &Config,
    query: &str,
    settings: &SearchSettings,
) -> Result<wire::SearchOutcome> {
    execute_outcome_with_session(client, config, query, settings, None).await
}

/// Like [`execute_outcome`], with the client conversation's session id.
pub async fn execute_outcome_with_session(
    client: &Client,
    config: &Config,
    query: &str,
    settings: &SearchSettings,
    session_id: Option<&str>,
) -> Result<wire::SearchOutcome> {
    let first = backend::resolve(config, settings.engine).ok_or_else(|| {
        Error::Internal(
            "Web search is not configured. Set up a Klava search model, an OpenRouter or \
             CommandCode search model, or Yandex Search credentials."
                .to_string(),
        )
    })?;
    tracing::debug!(
        "web search backend: {} (engine {})",
        first.name(),
        settings.engine.as_str()
    );

    let result = run_backend(client, config, first, query, settings, session_id).await;
    if result.is_ok() || backend::Setting::parse(&config.search_backend) != backend::Setting::Auto {
        return result;
    }

    // `auto` treats the selected transport as a preference: if it fails, try
    // the other local transports before giving up. This is what keeps search
    // working when CommandCode's web-search route is temporarily down.
    let first_error = result.err().unwrap();
    tracing::warn!(
        "web search: {} failed ({first_error}); trying another backend",
        first.name()
    );
    for candidate in [
        backend::Backend::CommandCode,
        backend::Backend::OpenRouter,
        backend::Backend::Yandex,
    ] {
        if candidate == first || !backend_available(config, candidate) {
            continue;
        }
        match run_backend(client, config, candidate, query, settings, session_id).await {
            Ok(outcome) => {
                tracing::info!(
                    "web search: {} succeeded after {} failed",
                    candidate.name(),
                    first.name()
                );
                return Ok(outcome);
            }
            Err(e) => tracing::warn!("web search: {} also failed: {e}", candidate.name()),
        }
    }
    Err(first_error)
}

/// Whether a direct/fallback transport is configured.
fn backend_available(config: &Config, backend: backend::Backend) -> bool {
    match backend {
        backend::Backend::Gateway => config.gateway_entry().is_some(),
        backend::Backend::OpenRouter => config.openrouter_entry().is_some(),
        backend::Backend::CommandCode => config.commandcode_search_config().is_some(),
        backend::Backend::Yandex => {
            config.yandex_search_config().is_some() && config.native_search_entry().is_some()
        }
    }
}

/// Execute one already-selected transport.
async fn run_backend(
    client: &Client,
    config: &Config,
    backend: backend::Backend,
    query: &str,
    settings: &SearchSettings,
    session_id: Option<&str>,
) -> Result<wire::SearchOutcome> {
    match backend {
        backend::Backend::Gateway => {
            let entry = config.gateway_entry().ok_or_else(|| {
                Error::Internal("No authenticated Klava search entry".to_string())
            })?;
            execute_plugin(client, config, query, settings, entry, session_id).await
        }
        backend::Backend::OpenRouter => {
            let entry = config.openrouter_entry().ok_or_else(|| {
                Error::Internal("No usable OpenRouter entry for web search".to_string())
            })?;
            execute_plugin(client, config, query, settings, entry, session_id).await
        }
        backend::Backend::CommandCode => {
            let search = config.commandcode_search_config().ok_or_else(|| {
                Error::Internal("CommandCode web search is not configured".to_string())
            })?;
            let documents = commandcode::search(client, &search.url, &search.key, query, settings)
                .await
                .map_err(Error::Upstream)?;
            Ok(synth::synthesize(
                client,
                config,
                &search.synthesis,
                query,
                settings,
                &documents,
                session_id,
            )
            .await)
        }
        backend::Backend::Yandex => {
            let search = config
                .yandex_search_config()
                .ok_or_else(|| Error::Internal("Yandex Search is not configured".to_string()))?;
            let entry = config.native_search_entry().ok_or_else(|| {
                Error::Internal("No model configured for search synthesis".to_string())
            })?;
            let documents = yandex::search(client, &search, query, settings)
                .await
                .map_err(Error::Upstream)?;
            Ok(synth::synthesize(
                client, config, entry, query, settings, &documents, session_id,
            )
            .await)
        }
    }
}

/// Run a search through a provider that executes the OpenRouter-style search
/// plugin itself (the Klava gateway or OpenRouter).
async fn execute_plugin(
    client: &Client,
    config: &Config,
    query: &str,
    settings: &SearchSettings,
    entry: &crate::providers::Model,
    session_id: Option<&str>,
) -> Result<wire::SearchOutcome> {
    let name = entry.name.clone();
    let url = entry.chat_completions_url().unwrap_or_default();
    tracing::debug!("Running web search via {} for model {}", url, name);

    let req = wire::build_request(query, &entry.upstream_model(), settings);
    let response = crate::proxy::send_openai_request_with_session_via(
        client,
        config,
        &req,
        Some(entry),
        session_id,
    )
    .await?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();

        // An unsupported engine is a configuration mismatch, not a hard
        // failure: fall back to the backend-chosen engine once.
        if status.is_client_error() && settings.engine != settings::Engine::Auto {
            tracing::warn!(
                "web search: engine '{}' rejected ({status}); retrying with the default engine",
                settings.engine.as_str()
            );
            let fallback = SearchSettings {
                engine: settings::Engine::Auto,
                ..settings.clone()
            };
            let req = wire::build_request(query, &entry.upstream_model(), &fallback);
            let response = crate::proxy::send_openai_request_with_session_via(
                client,
                config,
                &req,
                Some(entry),
                session_id,
            )
            .await?;
            if !response.status().is_success() {
                let status = response.status();
                let body = response.text().await.unwrap_or_default();
                return Err(Error::Upstream(format!(
                    "Search backend returned {status}: {body}"
                )));
            }
            let value: Value = response.json().await?;
            return Ok(wire::parse_response(&value));
        }

        return Err(Error::Upstream(format!(
            "Search backend returned {status}: {body}"
        )));
    }

    let value: Value = response.json().await?;
    Ok(wire::parse_response(&value))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_request() -> openai::OpenAIRequest {
        openai::OpenAIRequest {
            model: "m".to_string(),
            messages: vec![],
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            stream: None,
            tools: None,
            tool_choice: None,
            reasoning_effort: None,
            extra: json!({}),
        }
    }

    #[test]
    fn inject_tool_adds_once() {
        let mut req = empty_request();
        assert!(inject_tool(&mut req));
        assert_eq!(req.tools.as_ref().unwrap().len(), 1);
        assert_eq!(req.tools.as_ref().unwrap()[0].function.name, TOOL_NAME);
        // Second injection is a no-op.
        assert!(!inject_tool(&mut req));
        assert_eq!(req.tools.as_ref().unwrap().len(), 1);
    }

    #[test]
    fn inject_tool_preserves_existing_tools() {
        let mut req = empty_request();
        req.tools = Some(vec![openai::Tool {
            tool_type: "function".to_string(),
            function: openai::Function {
                name: "read_file".to_string(),
                description: None,
                parameters: json!({"type": "object"}),
            },
        }]);
        assert!(inject_tool(&mut req));
        let names: Vec<&str> = req
            .tools
            .as_ref()
            .unwrap()
            .iter()
            .map(|t| t.function.name.as_str())
            .collect();
        assert_eq!(names, vec!["read_file", TOOL_NAME]);
    }

    #[test]
    fn inject_fetch_tool_adds_once_alongside_search() {
        let mut req = empty_request();
        assert!(inject_tool(&mut req));
        assert!(inject_fetch_tool(&mut req));
        let names: Vec<&str> = req
            .tools
            .as_ref()
            .unwrap()
            .iter()
            .map(|t| t.function.name.as_str())
            .collect();
        assert_eq!(names, vec![TOOL_NAME, FETCH_TOOL_NAME]);
        assert!(!inject_fetch_tool(&mut req));
        assert!(!inject_tool(&mut req));
    }

    #[test]
    fn split_tool_calls_handles_fetch_and_mixed_owned_calls() {
        let resp = json!({
            "choices": [{
                "message": {
                    "tool_calls": [
                        {"id": "a", "type": "function", "function": {"name": "web_search", "arguments": "{\"query\":\"one\"}"}},
                        {"id": "b", "type": "function", "function": {"name": "web_fetch", "arguments": "{\"url\":\"https://example.test/page\",\"format\":\"text\"}"}},
                        {"id": "c", "type": "function", "function": {"name": "web_fetch", "arguments": "{\"url\":\"https://example.test/x\",\"format\":\"weird\"}"}}
                    ]
                }
            }]
        });
        let split = split_tool_calls(&resp);
        assert_eq!(split.searches.len(), 1);
        assert_eq!(split.fetches.len(), 2);
        assert_eq!(split.fetches[0].url, "https://example.test/page");
        assert_eq!(split.fetches[0].format.as_deref(), Some("text"));
        assert_eq!(split.fetches[1].format, None);
        assert!(!split.has_other_calls);
        assert!(split.needs_execution());

        let mut req = empty_request();
        let results = vec![
            (
                OwnedCall::Search(split.searches[0].clone()),
                "search result".to_string(),
            ),
            (
                OwnedCall::Fetch(split.fetches[0].clone()),
                "page body".to_string(),
            ),
        ];
        append_tool_results(&mut req, &results);
        let assistant = &req.messages[0];
        let calls = assistant.tool_calls.as_ref().unwrap();
        assert_eq!(calls[0].function.name, TOOL_NAME);
        assert_eq!(calls[1].function.name, FETCH_TOOL_NAME);
        assert!(calls[1].function.arguments.contains("https://example.test/page"));
        assert_eq!(req.messages[1].tool_call_id.as_deref(), Some("a"));
        assert_eq!(req.messages[2].tool_call_id.as_deref(), Some("b"));
    }

    #[test]
    fn find_search_call_extracts_query() {
        let resp = json!({
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": "{\"query\":\"rust 1.90\"}"}
                    }]
                }
            }]
        });
        let call = find_search_call(&resp).unwrap();
        assert_eq!(call.id, "call_1");
        assert_eq!(call.query, "rust 1.90");
    }

    #[test]
    fn find_search_call_ignores_other_tools() {
        let resp = json!({
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"}
                    }]
                }
            }]
        });
        assert!(find_search_call(&resp).is_none());
    }

    #[test]
    fn find_search_call_none_without_tool_calls() {
        let resp = json!({"choices": [{"message": {"content": "hi"}}]});
        assert!(find_search_call(&resp).is_none());
    }

    #[test]
    fn split_tool_calls_handles_multiple_searches() {
        let resp = json!({
            "choices": [{
                "message": {
                    "tool_calls": [
                        {"id": "a", "type": "function", "function": {"name": "web_search", "arguments": "{\"query\":\"one\"}"}},
                        {"id": "b", "type": "function", "function": {"name": "web_search", "arguments": "{\"query\":\"two\"}"}}
                    ]
                }
            }]
        });
        let split = split_tool_calls(&resp);
        assert_eq!(split.searches.len(), 2);
        assert_eq!(split.searches[0].query, "one");
        assert_eq!(split.searches[1].query, "two");
        assert!(!split.has_other_calls);
        assert!(split.needs_search());
    }

    #[test]
    fn split_tool_calls_flags_mixed_turns() {
        let resp = json!({
            "choices": [{
                "message": {
                    "tool_calls": [
                        {"id": "a", "type": "function", "function": {"name": "web_search", "arguments": "{\"query\":\"one\"}"}},
                        {"id": "b", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"}}
                    ]
                }
            }]
        });
        let split = split_tool_calls(&resp);
        assert_eq!(split.searches.len(), 1);
        assert!(split.has_other_calls);
    }

    #[test]
    fn extract_query_falls_back_to_raw_arguments() {
        assert_eq!(extract_query("not json"), "not json");
        assert_eq!(extract_query("{\"other\":1}"), "{\"other\":1}");
    }

    #[test]
    fn append_search_result_pairs_call_and_result() {
        let mut req = empty_request();
        let call = SearchCall {
            id: "call_9".to_string(),
            query: "weather".to_string(),
        };
        append_search_result(&mut req, &call, "sunny\n\nSources:\n- https://a.example\n");

        assert_eq!(req.messages.len(), 2);
        let assistant = &req.messages[0];
        assert_eq!(assistant.role, "assistant");
        let tool_calls = assistant.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls[0].id, "call_9");
        assert_eq!(tool_calls[0].function.name, TOOL_NAME);

        let tool = &req.messages[1];
        assert_eq!(tool.role, "tool");
        assert_eq!(tool.tool_call_id.as_deref(), Some("call_9"));
        match tool.content.as_ref().unwrap() {
            openai::MessageContent::Text(text) => assert!(text.contains("sunny")),
            other => panic!("expected text content, got {other:?}"),
        }
    }

    #[test]
    fn append_search_results_groups_calls_in_one_assistant_message() {
        let mut req = empty_request();
        let results = vec![
            (
                SearchCall {
                    id: "a".to_string(),
                    query: "one".to_string(),
                },
                "result one".to_string(),
            ),
            (
                SearchCall {
                    id: "b".to_string(),
                    query: "two".to_string(),
                },
                "result two".to_string(),
            ),
        ];
        append_search_results(&mut req, &results);

        // one assistant message with both calls, then one tool message each.
        assert_eq!(req.messages.len(), 3);
        assert_eq!(req.messages[0].role, "assistant");
        assert_eq!(req.messages[0].tool_calls.as_ref().unwrap().len(), 2);
        assert_eq!(req.messages[1].tool_call_id.as_deref(), Some("a"));
        assert_eq!(req.messages[2].tool_call_id.as_deref(), Some("b"));
    }

    #[test]
    fn append_search_results_noop_when_empty() {
        let mut req = empty_request();
        append_search_results(&mut req, &[]);
        assert!(req.messages.is_empty());
    }

    #[test]
    fn settings_from_config_maps_and_clamps() {
        let config = Config {
            search_engine: "web_deep".to_string(),
            search_context: "high".to_string(),
            search_max_results: 999,
            search_prompt: Some("be concise".to_string()),
            search_include_domains: vec!["docs.rs".to_string()],
            ..Config::default()
        };
        let s = settings_from_config(&config);
        assert_eq!(s.engine, settings::Engine::WebDeep);
        assert_eq!(s.context, settings::ContextSize::High);
        assert_eq!(s.max_results, settings::MAX_RESULTS_MAX);
        assert_eq!(s.search_prompt.as_deref(), Some("be concise"));
        assert_eq!(s.include_domains, vec!["docs.rs".to_string()]);
    }

    #[tokio::test]
    async fn resolve_settings_honors_provider_named_in_query() {
        let config = Config {
            search_decide: false,
            search_engine: "auto".to_string(),
            ..Config::default()
        };
        let s = resolve_settings(&config, "search this on yandex", None).await;
        assert_eq!(s.engine, settings::Engine::Yandex);

        let other = resolve_settings(&config, "latest rust release", None).await;
        assert_eq!(other.engine, settings::Engine::Auto);
    }

    #[tokio::test]
    async fn resolve_settings_honors_provider_named_by_the_user() {
        let config = Config {
            search_decide: false,
            search_engine: "auto".to_string(),
            ..Config::default()
        };
        // The model rewrote the query into something neutral, but the user
        // asked for Yandex by name.
        let s = resolve_settings(
            &config,
            "latest stable Rust release",
            Some("do one web search with yandex please"),
        )
        .await;
        assert_eq!(s.engine, settings::Engine::Yandex);
    }

    #[tokio::test]
    async fn resolve_settings_honors_user_veto() {
        let config = Config {
            search_decide: false,
            search_engine: "auto".to_string(),
            ..Config::default()
        };
        let s = resolve_settings(
            &config,
            "latest rust release on yandex",
            Some("don't use yandex for this"),
        )
        .await;
        assert_eq!(s.engine, settings::Engine::Auto);
    }

    #[test]
    fn user_context_takes_the_last_user_message() {
        let req = openai::OpenAIRequest {
            model: "m".to_string(),
            messages: vec![
                openai::Message {
                    role: "user".to_string(),
                    content: Some(openai::MessageContent::Text("old turn".to_string())),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    extra: Default::default(),
                },
                openai::Message {
                    role: "assistant".to_string(),
                    content: Some(openai::MessageContent::Text("answer".to_string())),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    extra: Default::default(),
                },
                openai::Message {
                    role: "user".to_string(),
                    content: Some(openai::MessageContent::Parts(vec![
                        openai::ContentPart::Text {
                            text: "use yandex".to_string(),
                        },
                    ])),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    extra: Default::default(),
                },
            ],
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            stream: None,
            tools: None,
            tool_choice: None,
            reasoning_effort: None,
            extra: json!({}),
        };
        assert_eq!(user_context(&req).as_deref(), Some("use yandex"));
    }

    #[tokio::test]
    async fn resolve_settings_keeps_explicit_config_engine() {
        let config = Config {
            search_decide: false,
            search_engine: "web_fast".to_string(),
            ..Config::default()
        };
        let s = resolve_settings(&config, "search this on yandex", None).await;
        assert_eq!(s.engine, settings::Engine::WebFast);
    }

    #[tokio::test]
    async fn resolve_settings_returns_config_defaults_without_decide() {
        let config = Config {
            search_decide: false,
            search_max_results: 6,
            ..Config::default()
        };
        let s = resolve_settings(&config, "anything", None).await;
        assert_eq!(s.max_results, 6);
    }
}

#[cfg(test)]
mod integration_tests;
