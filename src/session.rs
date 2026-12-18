//! CommandCode session IDs for outbound requests.
//!
//! Starting December 23, 2026 the Provider API requires a stable
//! `CommandCode-Session-Id` on `/chat/completions`, `/responses` and
//! `/messages`. Coding agents already send accepted session headers; this
//! module extracts them from an incoming request, or derives a deterministic
//! id from the conversation's first user message when the client sends none.

use axum::http::HeaderMap;
use serde_json::Value;

use crate::models::openai::OpenAIRequest;
use crate::providers::Model;

/// Header name as CommandCode documents it.
pub const HEADER: &str = "CommandCode-Session-Id";
/// Lowercase header name for `HeaderMap::insert`.
pub const HEADER_LOWER: &str = "commandcode-session-id";

/// Accepted session headers, in CommandCode's precedence order.
const ACCEPTED: &[&str] = &[
    HEADER_LOWER,
    "x-claude-code-session-id",
    "session-id",
    "session_id",
    "x-session-affinity",
    "x-deepseek-harness-session-id",
    "agent-session-id",
    "x-session-id",
];

const MAX_LEN: usize = 256;

/// Keep only values CommandCode accepts: 1-256 printable ASCII characters,
/// not the stringified `null`/`undefined` common in broken clients.
fn valid(raw: &str) -> Option<String> {
    let value = raw.trim();
    if value.is_empty()
        || value.len() > MAX_LEN
        || value.eq_ignore_ascii_case("null")
        || value.eq_ignore_ascii_case("undefined")
        || !value.bytes().all(|b| (0x20..=0x7e).contains(&b))
    {
        return None;
    }
    Some(value.to_string())
}

/// First valid session id supplied by the client through a CommandCode
/// accepted header.
pub fn from_headers(headers: &HeaderMap) -> Option<String> {
    for name in ACCEPTED {
        let Some(raw) = headers.get(*name).and_then(|v| v.to_str().ok()) else {
            continue;
        };
        if let Some(clean) = valid(raw) {
            return Some(clean);
        }
    }
    None
}

/// Stable 128-bit FNV-1a id. Free of optional hash dependencies so the
/// no-default-features build keeps working.
fn stable_id(seed: &str) -> String {
    const OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;
    const PRIME: u128 = 0x0000000001000000000000000000013b;
    let mut hash = OFFSET;
    for byte in seed.as_bytes() {
        hash ^= u128::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }
    format!("klava-{hash:032x}")
}

/// Deterministic printable session id for a text seed.
pub fn derive_from_text(context: &str) -> String {
    stable_id(context)
}

/// Stable conversation anchor: the first user turn. Later turns and system
/// prompt changes leave it unchanged.
fn request_anchor(req: &OpenAIRequest) -> String {
    let message = req
        .messages
        .iter()
        .find(|m| m.role == "user")
        .or_else(|| req.messages.first());
    match message {
        Some(message) => match serde_json::to_value(message) {
            Ok(Value::Object(obj)) => match obj.get("content") {
                Some(content) => content.to_string(),
                None => Value::Object(obj).to_string(),
            },
            Ok(other) => other.to_string(),
            Err(_) => format!("role:{}", message.role),
        },
        None => format!("model:{}", req.model),
    }
}

/// Derive a deterministic session id for one OpenAI-shaped request.
pub fn derive_from_request(req: &OpenAIRequest) -> String {
    stable_id(&request_anchor(req))
}

/// Resolve a valid incoming session id or derive one from the request.
pub fn resolve(incoming: Option<&str>, req: &OpenAIRequest) -> String {
    incoming
        .and_then(valid)
        .unwrap_or_else(|| derive_from_request(req))
}

/// Session header to send to `entry`, if it talks to CommandCode directly or
/// through the Klava gateway (which forwards the header to CommandCode).
pub fn for_entry(entry: &Model, incoming: Option<&str>, req: &OpenAIRequest) -> Option<String> {
    (entry.is_commandcode() || entry.is_klava()).then(|| resolve(incoming, req))
}

/// Insert a session header into a `HeaderMap`.
pub fn insert_header(headers: &mut reqwest::header::HeaderMap, value: &str) {
    if let Ok(val) = reqwest::header::HeaderValue::from_str(value) {
        headers.insert(reqwest::header::HeaderName::from_static(HEADER_LOWER), val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::openai::{Message, MessageContent};
    use crate::providers::Type as ProviderType;

    fn headers(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (name, value) in pairs {
            h.insert(*name, value.parse().unwrap());
        }
        h
    }

    fn req_with(first_user: &str) -> OpenAIRequest {
        OpenAIRequest {
            model: "m".to_string(),
            messages: vec![Message {
                role: "user".to_string(),
                content: Some(MessageContent::Text(first_user.to_string())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            stream: None,
            tools: None,
            tool_choice: None,
            reasoning_effort: None,
            extra: Value::Null,
        }
    }

    #[test]
    fn accepts_commandcode_and_agent_headers_in_order() {
        let h = headers(&[
            ("x-session-id", "opencode-session"),
            ("commandcode-session-id", "explicit-session"),
        ]);
        assert_eq!(from_headers(&h).as_deref(), Some("explicit-session"));

        let h = headers(&[("x-session-id", "opencode-session")]);
        assert_eq!(from_headers(&h).as_deref(), Some("opencode-session"));

        let h = headers(&[("x-claude-code-session-id", "  claude-session  ")]);
        assert_eq!(from_headers(&h).as_deref(), Some("claude-session"));
    }

    #[test]
    fn ignores_invalid_values_and_falls_through() {
        let h = headers(&[
            ("commandcode-session-id", "null"),
            ("x-session-id", "valid"),
        ]);
        assert_eq!(from_headers(&h).as_deref(), Some("valid"));

        let long = "a".repeat(257);
        assert_eq!(valid(&long), None);
        assert_eq!(valid("undefined"), None);
        assert_eq!(valid(""), None);
        assert_eq!(valid("with space"), Some("with space".to_string()));
        assert_eq!(valid("new\nline"), None);
    }

    #[test]
    fn derived_ids_are_stable_but_conversation_specific() {
        let mut first = req_with("hello");
        first.messages.insert(
            0,
            Message {
                role: "system".to_string(),
                content: Some(MessageContent::Text("system prompt".to_string())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        );
        let mut later = first.clone();
        later.messages.push(Message {
            role: "user".to_string(),
            content: Some(MessageContent::Text("follow-up".to_string())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
        let a = derive_from_request(&first);
        let b = derive_from_request(&later);
        let c = derive_from_request(&req_with("other"));
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.starts_with("klava-"));
        assert!(a.len() <= 256);
        assert!(a.bytes().all(|b| (0x20..=0x7e).contains(&b)));
        assert_eq!(resolve(Some("null"), &first), a);
        assert_eq!(
            resolve(Some("opencode-session"), &first),
            "opencode-session"
        );
    }

    #[test]
    fn session_header_only_applies_to_commandcode_or_gateway_entries() {
        let req = req_with("hello");
        let cc = Model {
            name: "cmd".to_string(),
            provider_type: ProviderType::OpenAICompatible,
            base_url: Some("https://api.commandcode.ai/provider".to_string()),
            ..Model::default()
        };
        assert_eq!(
            for_entry(&cc, Some("agent-session"), &req).as_deref(),
            Some("agent-session")
        );
        assert!(for_entry(&cc, None, &req).is_some());

        let moat = Model {
            base_url: Some("https://api.commandcode.ai/inference/v1".to_string()),
            ..cc.clone()
        };
        assert!(for_entry(&moat, None, &req).is_some());

        let openrouter = Model {
            base_url: Some("https://openrouter.ai/api/v1".to_string()),
            ..cc
        };
        assert_eq!(for_entry(&openrouter, Some("agent-session"), &req), None);
    }
}
