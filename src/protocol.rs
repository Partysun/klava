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

use crate::anthropic::AnthropicStreamConverter;
use crate::anthropic::transform::{anthropic_to_openai_with_options, openai_to_anthropic};
use crate::error::{Error, Result};
use crate::models::{anthropic, openai, responses};
use crate::openai_stream::{openai_passthrough, openai_raw_passthrough};
use crate::providers::{Model, UpstreamProtocol};
use crate::responses::{ResponsesStreamConverter, openai_to_responses, responses_to_openai};
use crate::stream_converter::UniversalConverter;

mod adapters;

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

/// Lossless request envelope: parsed JSON `Value` for schema adapters plus the
/// original bytes retained for byte-preserving paths.
#[derive(Debug, Clone)]
pub struct Envelope {
    raw: Bytes,
    value: Value,
}

impl Envelope {
    /// Parse a JSON request body. Requires a JSON object (all three APIs use
    /// object request bodies); unknown fields stay untouched in `value`.
    pub fn parse(raw: Bytes) -> Result<Self> {
        let value: Value = serde_json::from_slice(&raw)?;
        if !value.is_object() {
            return Err(Error::Transform(
                "request body must be a JSON object".to_string(),
            ));
        }
        Ok(Self { raw, value })
    }

    /// Wrap an already-parsed JSON object, keeping a serialized original copy.
    pub fn from_value(value: Value) -> Result<Self> {
        if !value.is_object() {
            return Err(Error::Transform(
                "request body must be a JSON object".to_string(),
            ));
        }
        let raw = Bytes::from(serde_json::to_vec(&value)?);
        Ok(Self { raw, value })
    }

    pub fn value(&self) -> &Value {
        &self.value
    }

    pub fn into_value(self) -> Value {
        self.value
    }

    /// Original bytes as received from the client. Only valid for the parsed
    /// `value`; after mutating `value`, serialize it instead.
    pub fn raw(&self) -> &Bytes {
        &self.raw
    }

    pub fn model(&self) -> Option<&str> {
        self.value.get("model").and_then(Value::as_str)
    }

    pub fn stream(&self) -> bool {
        self.value
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    /// Replace the model id while preserving every unknown field.
    pub fn set_model(&mut self, model: &str) {
        if let Some(obj) = self.value.as_object_mut() {
            obj.insert("model".to_string(), Value::String(model.to_string()));
        }
    }

    /// Serialize the current envelope value after mutation.
    pub fn into_bytes(self) -> Result<Bytes> {
        Ok(Bytes::from(serde_json::to_vec(&self.value)?))
    }
}

/// One schema adapter per client API. Hosts call this registry instead of
/// branching on Anthropic/Responses/Chat transforms in proxy handlers.
pub trait ProtocolAdapter: Send + Sync {
    fn api(&self) -> ClientApi;

    /// Parse a lossless envelope into the typed request schema.
    fn parse(&self, envelope: &Envelope) -> Result<ParsedRequest>;

    /// Lossless Value-based fallback translation into Chat Completions.
    /// Unknown fields are handled explicitly by the adapter (never silently
    /// dropped on the fallback path).
    fn normalize(&self, value: &Value, options: &NormalizeOptions)
        -> Result<openai::OpenAIRequest>;

    /// Fallback-translate a typed client request into Chat Completions.
    fn to_chat(&self, req: ParsedRequest, options: NormalizeOptions)
        -> Result<openai::OpenAIRequest>;

    /// Render a lossless Chat Completions JSON response into the client API
    /// shape, preserving provider extras where the target schema allows.
    fn render_value(
        &self,
        response: &Value,
        request: Option<&Value>,
    ) -> Result<Value>;

    /// Render a Chat Completions upstream response into the client API shape.
    fn render(
        &self,
        response: openai::OpenAIResponse,
        responses_request: Option<&responses::ResponsesRequest>,
    ) -> Result<Value>;
}

struct ChatAdapter;
impl ProtocolAdapter for ChatAdapter {
    fn api(&self) -> ClientApi {
        ClientApi::Chat
    }
    fn parse(&self, envelope: &Envelope) -> Result<ParsedRequest> {
        Ok(ParsedRequest::Chat(serde_json::from_value(
            envelope.value().clone(),
        )?))
    }
    fn normalize(&self, value: &Value, _options: &NormalizeOptions) -> Result<openai::OpenAIRequest> {
        serde_json::from_value(value.clone()).map_err(Into::into)
    }
    fn to_chat(
        &self,
        req: ParsedRequest,
        _options: NormalizeOptions,
    ) -> Result<openai::OpenAIRequest> {
        match req {
            ParsedRequest::Chat(req) => Ok(req),
            other => Err(Error::Internal(format!(
                "chat adapter received a {} request",
                other.api().path()
            ))),
        }
    }
    fn render_value(
        &self,
        response: &Value,
        request: Option<&Value>,
    ) -> Result<Value> {
        adapters::render_chat_value(response, request)
    }
    fn render(
        &self,
        response: openai::OpenAIResponse,
        _responses_request: Option<&responses::ResponsesRequest>,
    ) -> Result<Value> {
        Ok(serde_json::to_value(response)?)
    }
}

struct MessagesAdapter;
impl ProtocolAdapter for MessagesAdapter {
    fn api(&self) -> ClientApi {
        ClientApi::Messages
    }
    fn parse(&self, envelope: &Envelope) -> Result<ParsedRequest> {
        Ok(ParsedRequest::Messages(serde_json::from_value(
            envelope.value().clone(),
        )?))
    }
    fn normalize(&self, value: &Value, options: &NormalizeOptions) -> Result<openai::OpenAIRequest> {
        adapters::messages_to_chat(value, options)
    }
    fn to_chat(
        &self,
        req: ParsedRequest,
        options: NormalizeOptions,
    ) -> Result<openai::OpenAIRequest> {
        match req {
            ParsedRequest::Messages(req) => {
                anthropic_to_openai_with_options(req, None, None, options.cache_control)
            }
            other => Err(Error::Internal(format!(
                "messages adapter received a {} request",
                other.api().path()
            ))),
        }
    }
    fn render_value(
        &self,
        response: &Value,
        _request: Option<&Value>,
    ) -> Result<Value> {
        adapters::render_messages_value(response)
    }
    fn render(
        &self,
        response: openai::OpenAIResponse,
        _responses_request: Option<&responses::ResponsesRequest>,
    ) -> Result<Value> {
        Ok(serde_json::to_value(openai_to_anthropic(response)?)?)
    }
}

struct ResponsesAdapter;
impl ProtocolAdapter for ResponsesAdapter {
    fn api(&self) -> ClientApi {
        ClientApi::Responses
    }
    fn parse(&self, envelope: &Envelope) -> Result<ParsedRequest> {
        Ok(ParsedRequest::Responses(serde_json::from_value(
            envelope.value().clone(),
        )?))
    }
    fn normalize(&self, value: &Value, _options: &NormalizeOptions) -> Result<openai::OpenAIRequest> {
        adapters::responses_to_chat(value)
    }
    fn to_chat(
        &self,
        req: ParsedRequest,
        _options: NormalizeOptions,
    ) -> Result<openai::OpenAIRequest> {
        match req {
            ParsedRequest::Responses(req) => responses_to_openai(req),
            other => Err(Error::Internal(format!(
                "responses adapter received a {} request",
                other.api().path()
            ))),
        }
    }
    fn render_value(
        &self,
        response: &Value,
        request: Option<&Value>,
    ) -> Result<Value> {
        adapters::render_responses_value(response, request)
    }
    fn render(
        &self,
        response: openai::OpenAIResponse,
        responses_request: Option<&responses::ResponsesRequest>,
    ) -> Result<Value> {
        Ok(serde_json::to_value(openai_to_responses(
            response,
            responses_request,
        )?)?)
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

/// Typed client request plus its client API identity.
#[derive(Debug, Clone)]
pub enum ParsedRequest {
    Chat(openai::OpenAIRequest),
    Messages(anthropic::AnthropicRequest),
    Responses(responses::ResponsesRequest),
}

impl ParsedRequest {
    /// Parse the typed schema from a lossless envelope. Fields unknown to the
    /// typed structs remain in their `extra`/`Value` maps.
    pub fn parse(api: ClientApi, envelope: &Envelope) -> Result<Self> {
        adapter(api).parse(envelope)
    }

    /// Rebuild a typed request after a `RequestReceived` hook transformed the
    /// JSON payload.
    pub fn from_value(api: ClientApi, value: Value) -> Result<Self> {
        Ok(match api {
            ClientApi::Chat => Self::Chat(serde_json::from_value(value)?),
            ClientApi::Messages => Self::Messages(serde_json::from_value(value)?),
            ClientApi::Responses => Self::Responses(serde_json::from_value(value)?),
        })
    }

    pub fn api(&self) -> ClientApi {
        match self {
            Self::Chat(_) => ClientApi::Chat,
            Self::Messages(_) => ClientApi::Messages,
            Self::Responses(_) => ClientApi::Responses,
        }
    }

    pub fn model(&self) -> &str {
        match self {
            Self::Chat(req) => &req.model,
            Self::Messages(req) => &req.model,
            Self::Responses(req) => &req.model,
        }
    }

    pub fn stream(&self) -> bool {
        match self {
            Self::Chat(req) => req.stream.unwrap_or(false),
            Self::Messages(req) => req.stream.unwrap_or(false),
            Self::Responses(req) => req.stream.unwrap_or(false),
        }
    }

    pub fn to_value(&self) -> Result<Value> {
        Ok(match self {
            Self::Chat(req) => serde_json::to_value(req)?,
            Self::Messages(req) => serde_json::to_value(req)?,
            Self::Responses(req) => serde_json::to_value(req)?,
        })
    }

    /// Fallback translation into the Chat Completions schema used upstream.
    pub fn to_chat(self, options: NormalizeOptions) -> Result<openai::OpenAIRequest> {
        let api = self.api();
        adapter(api).to_chat(self, options)
    }
}

/// Convert a Chat Completions upstream response into the client API's shape.
/// Callers restoring the client-facing model id/hooks remain host concerns.
pub fn render_response(
    api: ClientApi,
    response: openai::OpenAIResponse,
    responses_request: Option<&responses::ResponsesRequest>,
) -> Result<Value> {
    adapter(api).render(response, responses_request)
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
        ClientApi::Chat => Box::pin(openai_passthrough(stream)),
        ClientApi::Messages => {
            Box::pin(UniversalConverter::new(AnthropicStreamConverter::new()).convert(stream))
        }
        ClientApi::Responses => {
            let response_id = format!("resp_{}", uuid::Uuid::new_v4().as_simple());
            let item_id = format!("msg_{}", uuid::Uuid::new_v4().as_simple());
            let converter = ResponsesStreamConverter::new(response_id, item_id, ctx.model);
            Box::pin(UniversalConverter::new(converter).convert(stream))
        }
    }
}

/// Lossless raw Chat SSE passthrough (single protocol entry point).
pub fn raw_chat_stream<S>(stream: S) -> impl Stream<Item = Result<Bytes>> + 'static
where
    S: Stream<Item = Result<Bytes>> + Unpin + 'static,
{
    openai_raw_passthrough(stream)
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
    fn schema_adapters_preserve_future_fields_and_explicit_failures() {
        assert_eq!(adapter(ClientApi::Chat).api(), ClientApi::Chat);
        assert_eq!(adapter(ClientApi::Messages).api(), ClientApi::Messages);
        assert_eq!(adapter(ClientApi::Responses).api(), ClientApi::Responses);
        let env = Envelope::from_value(json!({
            "model":"m",
            "max_tokens":100,
            "messages":[{"role":"user","content":"hi"}],
            "metadata":{"user":"u"},
            "future_knob":true
        }))
        .unwrap();
        let parsed = ParsedRequest::parse(ClientApi::Messages, &env).unwrap();
        assert_eq!(parsed.model(), "m");
        // Unknown future fields survive the typed adapter round trip.
        assert_eq!(parsed.to_value().unwrap()["future_knob"], true);
        let chat = parsed.to_chat(NormalizeOptions::default()).unwrap();
        assert_eq!(chat.messages.len(), 1);
        assert_eq!(chat.extra["metadata"]["user"], "u");

        // Unsupported stateful Responses controls fail explicitly instead of being dropped.
        let env = Envelope::from_value(json!({
            "model":"m",
            "background":true,
            "input":"hi"
        }))
        .unwrap();
        let parsed = ParsedRequest::parse(ClientApi::Responses, &env).unwrap();
        let err = parsed.to_chat(NormalizeOptions::default()).unwrap_err();
        assert!(err.to_string().contains("unsupported_feature"));
    }
}
