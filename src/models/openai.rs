use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Value, json};

/// Reasoning effort level for reasoning models.
///
/// Exactly the values that travel on the wire. A token budget is a different
/// concept (Anthropic's `thinking.budget_tokens`, Qwen's `thinking_budget`)
/// and deliberately not modelled here: it is not an effort level and would
/// serialize as an invalid `reasoning_effort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
    XHigh,
    Max,

    // Legacy reasoning for <= gpt
    Minimal,
}

impl ReasoningEffort {
    /// Every level, weakest first — the order used for clamping.
    pub const ALL: [ReasoningEffort; 7] = [
        ReasoningEffort::None,
        ReasoningEffort::Minimal,
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::XHigh,
        ReasoningEffort::Max,
    ];

    /// Parse a lowercase effort name (as sent in a Responses `reasoning.effort`
    /// or an OpenAI request). Unknown values yield `None`.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "none" => ReasoningEffort::None,
            "low" => ReasoningEffort::Low,
            "medium" => ReasoningEffort::Medium,
            "high" => ReasoningEffort::High,
            "xhigh" | "x-high" => ReasoningEffort::XHigh,
            "max" => ReasoningEffort::Max,
            "minimal" => ReasoningEffort::Minimal,
            _ => return None,
        })
    }

    /// Returns the lowercase variant name.
    pub fn variant_name(&self) -> &'static str {
        match self {
            ReasoningEffort::None => "none",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
            ReasoningEffort::XHigh => "xhigh",
            ReasoningEffort::Max => "max",
            // Legacy
            ReasoningEffort::Minimal => "minimal",
        }
    }

    /// Position on the effort scale, used to clamp one level by another.
    pub fn rank(&self) -> u8 {
        match self {
            ReasoningEffort::None => 0,
            ReasoningEffort::Minimal => 1,
            ReasoningEffort::Low => 2,
            ReasoningEffort::Medium => 3,
            ReasoningEffort::High => 4,
            ReasoningEffort::XHigh => 5,
            ReasoningEffort::Max => 6,
        }
    }
}

/// OpenAI API request structure
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Passthrough for any request field we don't model explicitly
    /// (e.g. `stream_options`, `parallel_tool_calls`, `metadata`,
    /// `max_completion_tokens`). Kept out of every serialization if empty.
    #[serde(default, flatten)]
    pub extra: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: Option<MessageContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Unknown message-level fields from newer OpenAI/provider APIs
    /// (`cache_control`, `reasoning_content` replay, `audio`, ...): kept
    /// verbatim instead of being dropped on re-serialization.
    #[serde(default, flatten)]
    pub extra: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone)]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
    /// Any other OpenAI content part (`input_audio`, `file`, ...). Kept
    /// verbatim so new provider content types survive the proxy instead of
    /// failing deserialization or being dropped.
    Other(Value),
}

impl Serialize for ContentPart {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            ContentPart::Text { text } => json!({"type": "text", "text": text}).serialize(serializer),
            ContentPart::ImageUrl { image_url } => json!({
                "type": "image_url",
                "image_url": { "url": image_url.url }
            })
            .serialize(serializer),
            ContentPart::Other(v) => v.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ContentPart {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let v = Value::deserialize(deserializer)?;
        match v.get("type").and_then(Value::as_str) {
            // Preserve extras (`cache_control`, provider fields, ...) verbatim:
            // only the plain canonical shape becomes the typed variant.
            Some("text")
                if v.as_object()
                    .is_some_and(|o| o.keys().all(|k| k == "type" || k == "text")) =>
            {
                Ok(ContentPart::Text {
                    text: v
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                })
            }
            Some("image_url")
                if v.as_object().is_some_and(|o| {
                    o.keys().all(|k| k == "type" || k == "image_url")
                        && o.get("image_url")
                            .and_then(Value::as_object)
                            .is_some_and(|i| {
                                i.keys().all(|k| k == "url")
                            })
                }) =>
            {
                Ok(ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: v
                            .get("image_url")
                            .and_then(|i| i.get("url"))
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                    },
                })
            }
            _ => Ok(ContentPart::Other(v)),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUrl {
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: Function,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Function {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Value::is_null")]
    pub parameters: Value,
}

/// OpenAI API response (legacy typed tests only; production uses `Value`).
#[cfg(test)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

#[cfg(test)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Choice {
    pub index: usize,
    pub message: ChoiceMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

#[cfg(test)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Provider-specific reasoning / chain-of-thought text
    /// (Qwen, GLM/CloudRu, DeepSeek, etc. return it in non-streaming
    /// responses as `reasoning_content` on the assistant message).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Usage {
    #[serde(default = "default_tokens")]
    pub prompt_tokens: u32,
    #[serde(default = "default_tokens")]
    pub completion_tokens: u32,
    #[serde(default = "default_tokens")]
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
    /// Usage fields added by the gateway rather than the OpenAI spec —
    /// billing (`cost`, `cost_details`, `currency`) and provider-specific
    /// counters. Kept verbatim so proxying a response never drops the
    /// numbers the client needs to account for spend.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PromptTokensDetails {
    #[serde(default)]
    pub cached_tokens: u32,
    /// Provider-specific counters such as `cache_write_tokens`; dropping these
    /// would under-report cache usage to clients.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CompletionTokensDetails {
    #[serde(default)]
    pub reasoning_tokens: u32,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn default_tokens() -> u32 {
    0
}

/// Streaming chunk structure (legacy typed tests only; production streams `Value`).
#[cfg(test)]
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StreamChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<StreamChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[cfg(test)]
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StreamChoice {
    pub index: usize,
    pub delta: Delta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<serde_json::Value>,
}

#[cfg(test)]
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<DeltaToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(alias = "reasoning_content")]
    pub reasoning: Option<String>,
}

#[cfg(test)]
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct DeltaToolCall {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(rename = "type")]
    pub call_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<DeltaFunctionCall>,
}

#[cfg(test)]
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct DeltaFunctionCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn usage_round_trips_gateway_billing_fields() {
        let raw = json!({
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 8,
            "prompt_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 2},
            "completion_tokens_details": {"reasoning_tokens": 1, "audio_tokens": 0},
            "cost": "0.000123",
            "cost_details": {"prompt_rub": "0.000050", "total_rub": "0.000123"},
            "currency": "RUB"
        });

        let usage: Usage = serde_json::from_value(raw).unwrap();
        assert_eq!(usage.extra["cost"], json!("0.000123"));
        assert_eq!(usage.extra["currency"], json!("RUB"));
        assert_eq!(
            usage.prompt_tokens_details.as_ref().unwrap().extra["cache_write_tokens"],
            json!(2)
        );

        let out = serde_json::to_value(&usage).unwrap();
        assert_eq!(out["cost"], json!("0.000123"));
        assert_eq!(
            out["cost_details"]["total_rub"],
            json!("0.000123"),
            "billing breakdown must survive re-serialization: {out}"
        );
        assert_eq!(out["currency"], json!("RUB"));
        assert_eq!(out["prompt_tokens_details"]["cache_write_tokens"], json!(2));
        assert_eq!(out["prompt_tokens_details"]["cached_tokens"], json!(4));
    }

    #[test]
    fn openai_request_round_trips_unknown_fields() {
        let req: OpenAIRequest = serde_json::from_value(json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream_options": {"include_usage": true},
            "parallel_tool_calls": false,
            "metadata": {"session": "abc"},
            "max_completion_tokens": 500
        }))
        .unwrap();

        let out = serde_json::to_value(&req).unwrap();
        assert_eq!(out["stream_options"]["include_usage"], json!(true));
        assert_eq!(out["parallel_tool_calls"], json!(false));
        assert_eq!(out["metadata"]["session"], json!("abc"));
        assert_eq!(out["max_completion_tokens"], json!(500));
    }

    #[test]
    fn openai_request_extra_is_empty_object_when_absent() {
        let req: OpenAIRequest = serde_json::from_value(json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();

        let out = serde_json::to_value(&req).unwrap();
        assert!(!out.as_object().unwrap().contains_key("extra"));
        assert!(req.extra.is_object() && req.extra.as_object().unwrap().is_empty());
    }

    #[test]
    fn unknown_chat_message_fields_round_trip_verbatim() {
        let raw = json!({
            "model": "gpt-4",
            "messages": [{
                "role": "assistant",
                "content": "hi",
                "reasoning_content": "earlier chain of thought",
                "cache_control": {"type": "ephemeral"},
                "refusal": null,
                "audio": {"id": "audio_1"}
            }]
        });
        let req: OpenAIRequest = serde_json::from_value(raw.clone()).unwrap();
        let out = serde_json::to_value(&req).unwrap();
        assert_eq!(out["messages"][0], raw["messages"][0]);
    }

    #[test]
    fn unknown_chat_content_parts_round_trip_verbatim() {
        let raw = json!({
            "model": "gpt-4",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "listen"},
                    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
                    {"type": "file", "file": {"file_id": "file_123"}}
                ]
            }]
        });
        let req: OpenAIRequest = serde_json::from_value(raw.clone()).unwrap();
        let out = serde_json::to_value(&req).unwrap();
        assert_eq!(out["messages"][0]["content"], raw["messages"][0]["content"]);
    }

    #[test]
    fn reasoning_effort_round_trips_via_lowercase_names() {
        for name in ["none", "low", "medium", "high", "xhigh", "max", "minimal"] {
            let parsed: ReasoningEffort = serde_json::from_str(&format!("\"{name}\"")).unwrap();
            assert_eq!(parsed.variant_name(), name);
            let round = serde_json::to_value(parsed).unwrap();
            assert_eq!(round, json!(name), "name mismatch for {name}");
        }
    }
}
