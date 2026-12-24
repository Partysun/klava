//! Client API protocol adapter layer.
//!
//! One place decides:
//! - whether a client API can use a model's native upstream protocol or must
//!   fall back to the Chat Completions translation adapters (explicit 400 otherwise),
//! - how a lossless JSON envelope is parsed, mutated and forwarded,
//! - which schema adapter converts requests/responses/streams for each client API.
//!
//! New wire fields belong in the `Value` envelope or the schema adapters; they
//! should not require branching in every proxy handler.

use std::pin::Pin;

use bytes::Bytes;

use futures::stream::Stream;
use serde_json::Value;

use crate::error::{Error, Result};
use crate::models::openai;
use crate::providers::{Model, UpstreamProtocol};

mod adapters;
mod envelope;
pub(crate) mod stream;

pub use envelope::Envelope;

/// Client-facing wire API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientApi {
    Chat,
    Messages,
    Responses,
}

impl ClientApi {
    /// Path suffix after `/v1/` for explicit capability errors.
    pub fn path(self) -> &'static str {
        match self {
            Self::Chat => "chat/completions",
            Self::Messages => "messages",
            Self::Responses => "responses",
        }
    }

    /// Map a shared protocol-surface name onto a client API.
    pub fn from_surface(surface: &str) -> Option<Self> {
        match surface {
            "chat" | "chat_completions" => Some(Self::Chat),
            "messages" => Some(Self::Messages),
            "responses" => Some(Self::Responses),
            _ => None,
        }
    }

    /// The upstream protocol that can serve this client API natively.
    pub fn native_protocol(self) -> UpstreamProtocol {
        match self {
            Self::Chat => UpstreamProtocol::Chat,
            Self::Messages => UpstreamProtocol::Messages,
            Self::Responses => UpstreamProtocol::Responses,
        }
    }
}

/// How a routed request reaches its upstream model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteMode {
    /// Forward the raw client envelope to a matching native upstream.
    NativeRaw,
    /// Chat client -> Chat upstream through the lossless Chat adapter.
    ChatAdapter,
    /// Messages/Responses client -> Chat upstream through a schema translator.
    ChatTranslation,
}

/// Result of the capability-map check for one route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutePlan {
    pub upstream: UpstreamProtocol,
    pub client: ClientApi,
    pub mode: RouteMode,
}

/// Decide whether this client API can use the model entry's upstream protocol.
///
/// Supported:
/// - Chat -> Chat (lossless adapter) and Messages/Responses -> Chat (fallback translation)
/// - Messages -> Messages and Responses -> Responses (native raw) when no
///   normalization extensions are installed
///
/// Everything else fails explicitly; never silently rewrite or drop fields.
pub fn plan_route(
    entry: &Model,
    client: ClientApi,
    extensions_installed: bool,
) -> Result<RoutePlan> {
    let upstream = entry.upstream_protocol();
    let mode = match (client, upstream) {
        (ClientApi::Chat, UpstreamProtocol::Chat) => Some(RouteMode::ChatAdapter),
        (ClientApi::Messages, UpstreamProtocol::Messages)
        | (ClientApi::Responses, UpstreamProtocol::Responses)
            if !extensions_installed =>
        {
            Some(RouteMode::NativeRaw)
        }
        (ClientApi::Messages | ClientApi::Responses, UpstreamProtocol::Chat) => {
            Some(RouteMode::ChatTranslation)
        }
        _ => None,
    };
    match mode {
        Some(mode) => Ok(RoutePlan {
            upstream,
            client,
            mode,
        }),
        None => Err(Error::Transform(format!(
            "unsupported_feature: model '{}' is configured for upstream protocol '{}'; \
             use the matching client API (/v1/{}), not /v1/{}",
            entry.name,
            upstream.as_str(),
            upstream.as_str(),
            client.path()
        ))),
    }
}

/// One schema adapter per client API. Hosts call this registry instead of
/// branching on Anthropic/Responses/Chat transforms in proxy handlers.
pub trait ProtocolAdapter: Send + Sync {
    fn api(&self) -> ClientApi;

    /// Lossless Value-based fallback translation into Chat Completions.
    /// Unknown fields are handled explicitly by the adapter (never silently
    /// dropped on the fallback path).
    fn normalize(&self, value: &Value, options: &NormalizeOptions)
        -> Result<openai::OpenAIRequest>;

    /// Render a lossless Chat Completions JSON response into the client API
    /// shape, preserving provider extras where the target schema allows.
    fn render_value(
        &self,
        response: &Value,
        request: Option<&Value>,
    ) -> Result<Value>;
}

struct ChatAdapter;
impl ProtocolAdapter for ChatAdapter {
    fn api(&self) -> ClientApi {
        ClientApi::Chat
    }
    fn normalize(&self, value: &Value, _options: &NormalizeOptions) -> Result<openai::OpenAIRequest> {
        serde_json::from_value(value.clone()).map_err(Into::into)
    }
    fn render_value(
        &self,
        response: &Value,
        request: Option<&Value>,
    ) -> Result<Value> {
        adapters::render_chat_value(response, request)
    }
}

struct MessagesAdapter;
impl ProtocolAdapter for MessagesAdapter {
    fn api(&self) -> ClientApi {
        ClientApi::Messages
    }
    fn normalize(&self, value: &Value, options: &NormalizeOptions) -> Result<openai::OpenAIRequest> {
        adapters::messages_to_chat(value, options)
    }
    fn render_value(
        &self,
        response: &Value,
        _request: Option<&Value>,
    ) -> Result<Value> {
        adapters::render_messages_value(response)
    }
}

struct ResponsesAdapter;
impl ProtocolAdapter for ResponsesAdapter {
    fn api(&self) -> ClientApi {
        ClientApi::Responses
    }
    fn normalize(&self, value: &Value, _options: &NormalizeOptions) -> Result<openai::OpenAIRequest> {
        adapters::responses_to_chat(value)
    }
    fn render_value(
        &self,
        response: &Value,
        request: Option<&Value>,
    ) -> Result<Value> {
        adapters::render_responses_value(response, request)
    }
}

static CHAT_ADAPTER: ChatAdapter = ChatAdapter;
static MESSAGES_ADAPTER: MessagesAdapter = MessagesAdapter;
static RESPONSES_ADAPTER: ResponsesAdapter = ResponsesAdapter;

/// Resolve the schema adapter for one client API.
pub fn adapter(api: ClientApi) -> &'static dyn ProtocolAdapter {
    match api {
        ClientApi::Chat => &CHAT_ADAPTER,
        ClientApi::Messages => &MESSAGES_ADAPTER,
        ClientApi::Responses => &RESPONSES_ADAPTER,
    }
}

/// Normalize a client JSON payload into the canonical Chat Completions request
/// through the schema adapter registry.
pub fn normalize_request(
    api: ClientApi,
    value: &Value,
    options: &NormalizeOptions,
) -> Result<openai::OpenAIRequest> {
    adapter(api).normalize(value, options)
}

/// Options that shape fallback translation into Chat Completions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NormalizeOptions {
    /// Forward Anthropic `cache_control` hints as Chat content-part fields.
    pub cache_control: bool,
}

/// Render a lossless Chat Completions JSON response into the client API shape.
pub fn render_response_value(
    api: ClientApi,
    response: &Value,
    request: Option<&Value>,
) -> Result<Value> {
    adapter(api).render_value(response, request)
}

/// Context needed when adapting a Chat Completions SSE stream to a client API.
#[derive(Debug, Clone, Default)]
pub struct StreamContext {
    /// Client-facing model id to stamp on converted Responses streams.
    pub model: String,
}

/// One adapter-layer stream selection for fallback conversion from Chat SSE.
pub fn convert_chat_stream<S>(
    api: ClientApi,
    ctx: StreamContext,
    stream: S,
) -> Pin<Box<dyn Stream<Item = Result<Bytes>> + Send>>
where
    S: Stream<Item = Result<Bytes>> + Unpin + Send + 'static,
{
    match api {
        ClientApi::Chat => Box::pin(stream::chat_raw_stream(stream)),
        ClientApi::Messages => Box::pin(stream::messages_stream(stream)),
        ClientApi::Responses => Box::pin(stream::responses_stream(stream, ctx.model)),
    }
}

/// Lossless raw Chat SSE passthrough (single protocol entry point).
pub fn raw_chat_stream<S>(stream: S) -> impl Stream<Item = Result<Bytes>> + 'static
where
    S: Stream<Item = Result<Bytes>> + Unpin + 'static,
{
    stream::chat_raw_stream(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::Type as ProviderType;
    use serde_json::json;

    fn entry(base_url: &str, protocol: Option<&str>) -> Model {
        Model {
            name: "m".into(),
            provider_type: ProviderType::OpenAICompatible,
            base_url: Some(base_url.into()),
            protocol: protocol.map(str::to_string),
            ..Model::default()
        }
    }

    #[test]
    fn capability_map_routes_native_fallback_and_explicit_errors() {
        let chat = entry("https://openrouter.ai/api", Some("chat"));
        assert_eq!(
            plan_route(&chat, ClientApi::Chat, false).unwrap().mode,
            RouteMode::ChatAdapter
        );
        assert_eq!(
            plan_route(&chat, ClientApi::Messages, false).unwrap().mode,
            RouteMode::ChatTranslation
        );
        assert_eq!(
            plan_route(&chat, ClientApi::Responses, false).unwrap().mode,
            RouteMode::ChatTranslation
        );

        let messages = entry("https://api.commandcode.ai/provider", Some("messages"));
        assert_eq!(
            plan_route(&messages, ClientApi::Messages, false)
                .unwrap()
                .mode,
            RouteMode::NativeRaw
        );
        let err = plan_route(&messages, ClientApi::Chat, false).unwrap_err();
        assert!(err.to_string().contains("not /v1/chat/completions"));

        let responses = entry("https://api.example/v1", Some("responses"));
        assert_eq!(
            plan_route(&responses, ClientApi::Responses, false)
                .unwrap()
                .mode,
            RouteMode::NativeRaw
        );
        let err = plan_route(&responses, ClientApi::Messages, false).unwrap_err();
        assert!(
            err.to_string()
                .contains("use the matching client API (/v1/responses)")
        );
        // Extensions need normalized Chat payloads; native-only mismatches fail closed.
        assert!(plan_route(&responses, ClientApi::Responses, true).is_err());
        assert!(plan_route(&messages, ClientApi::Responses, false).is_err());
    }

    #[test]
    fn envelope_preserves_unknown_fields_and_raw_bytes() {
        let raw = Bytes::from_static(
            br#"{"model":"m","future_field":{"x":1},"messages":[{"role":"user","content":"hi","new":true}]}"#,
        );
        let mut env = Envelope::parse(raw.clone()).unwrap();
        assert_eq!(env.raw(), &raw);
        assert_eq!(env.model(), Some("m"));
        assert!(!env.stream());
        env.set_model("upstream-m");
        let out = env.into_bytes().unwrap();
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["model"], "upstream-m");
        assert_eq!(v["future_field"]["x"], 1);
        assert_eq!(v["messages"][0]["new"], true);
        assert!(Envelope::parse(Bytes::from_static(b"[]")).is_err());
    }

    #[test]
    fn schema_adapters_normalize_values_and_fail_explicitly() {
        assert_eq!(adapter(ClientApi::Chat).api(), ClientApi::Chat);
        assert_eq!(adapter(ClientApi::Messages).api(), ClientApi::Messages);
        assert_eq!(adapter(ClientApi::Responses).api(), ClientApi::Responses);
        let value = json!({
            "model":"m",
            "max_tokens":100,
            "messages":[{"role":"user","content":"hi"}],
            "metadata":{"user":"u"}
        });
        let chat = normalize_request(ClientApi::Messages, &value, &NormalizeOptions::default())
            .unwrap();
        assert_eq!(chat.messages.len(), 1);
        assert_eq!(chat.extra["metadata"]["user"], "u");

        // Unknown future fields fail explicitly instead of being silently dropped.
        let mut unknown = value.clone();
        unknown["future_knob"] = json!(true);
        let err = normalize_request(
            ClientApi::Messages,
            &unknown,
            &NormalizeOptions::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("future_knob"));

        // Unsupported stateful Responses controls fail explicitly instead of being dropped.
        let err = normalize_request(
            ClientApi::Responses,
            &json!({"model":"m","background":true,"input":"hi"}),
            &NormalizeOptions::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("unsupported_feature"));
    }
}
