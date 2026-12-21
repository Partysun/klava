//! CommandCode session IDs for outbound Provider/MOAT requests.
//!
//! Starting December 23, 2026 the Provider API requires a stable
//! `CommandCode-Session-Id` on `/chat/completions`, `/responses` and
//! `/messages`. Coding agents already send accepted session headers; this
//! module extracts them or derives a deterministic id from the conversation's
//! first user turn so every request in one conversation reuses the same prompt
//! cache.

use http::HeaderMap;
use serde_json::Value;
use sha2::{Digest, Sha256};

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
pub fn valid(raw: &str) -> Option<String> {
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

/// Whether a CommandCode endpoint requires a session id. Decision models
/// (`/systemone`), model listings, web search and video routes are exempt.
pub fn endpoint_requires_session(path: &str) -> bool {
    let path = path.split('?').next().unwrap_or(path);
    path.ends_with("/chat/completions")
        || path.ends_with("/responses")
        || path.ends_with("/messages")
}

/// Stable 128-bit FNV-1a id used by the CLI proxy. Free of optional hash
/// dependencies so the no-default-features CLI build keeps working.
pub fn fnv_id(seed: &str) -> String {
    const OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;
    const PRIME: u128 = 0x0000000001000000000000000000013b;
    let mut hash = OFFSET;
    for byte in seed.as_bytes() {
        hash ^= u128::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }
    format!("klava-{hash:032x}")
}

/// SHA-256 hex digest (used by the website proxy's session derivation).
pub fn sha256_hex(input: &str) -> String {
    let digest = Sha256::digest(input.as_bytes());
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Deterministic printable session id for a text seed (website proxy style).
pub fn for_text(context: &str) -> String {
    format!("klava-{}", sha256_hex(context))
}

/// Stable conversation anchor: the first user turn of a messages / Responses
/// body. Works for OpenAI Chat, Anthropic Messages and OpenAI Responses shapes.
pub fn anchor_from_body(body: &Value) -> Option<String> {
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        let message = messages
            .iter()
            .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
            .or_else(|| messages.first())?;
        return Some(message.get("content").unwrap_or(message).to_string());
    }
    let input = body.get("input")?;
    if let Some(text) = input.as_str() {
        return Some(text.to_string());
    }
    let items = input.as_array()?;
    let item = items
        .iter()
        .find(|i| i.get("role").and_then(Value::as_str) == Some("user"))
        .or_else(|| items.first())?;
    Some(item.get("content").unwrap_or(item).to_string())
}

/// Website-gateway behaviour: a valid client session header wins; otherwise
/// derive a deterministic per-user, per-conversation id.
pub fn for_request(headers: &HeaderMap, user_id: &str, body: Option<&Value>) -> String {
    if let Some(value) = from_headers(headers) {
        return value;
    }
    let anchor = body
        .and_then(anchor_from_body)
        .unwrap_or_else(|| "empty".to_string());
    for_text(&format!("{user_id}\n{anchor}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn headers(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (name, value) in pairs {
            h.insert(*name, value.parse().unwrap());
        }
        h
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
        let mut h = HeaderMap::new();
        h.insert("x-session-id", long.parse().unwrap());
        assert_eq!(from_headers(&h), None);

        assert_eq!(valid("undefined"), None);
        assert_eq!(valid(""), None);
        assert_eq!(valid("with space"), Some("with space".to_string()));
        assert_eq!(valid("new\nline"), None);
    }

    #[test]
    fn only_chat_responses_and_messages_require_a_session() {
        assert!(endpoint_requires_session("/chat/completions"));
        assert!(endpoint_requires_session("/responses?stream=true&foo=1"));
        assert!(endpoint_requires_session("/v1/messages"));
        assert!(!endpoint_requires_session("/systemone"));
        assert!(!endpoint_requires_session("/models"));
        assert!(!endpoint_requires_session("/v1/web-search"));
    }

    #[test]
    fn anchor_survives_later_turns_and_ignores_system_prompt() {
        let first = json!({
            "messages": [
                {"role": "system", "content": "old system prompt"},
                {"role": "user", "content": "hello"}
            ]
        });
        let later = json!({
            "messages": [
                {"role": "system", "content": "new system prompt"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "next question"}
            ]
        });
        let other = json!({
            "messages": [{"role": "user", "content": "another conversation"}]
        });
        assert_eq!(anchor_from_body(&first), anchor_from_body(&later));
        assert_ne!(anchor_from_body(&first), anchor_from_body(&other));

        let anthropic = json!({
            "system": "be brief",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
        });
        assert!(anchor_from_body(&anthropic).unwrap().contains("hello"));
        assert_eq!(
            anchor_from_body(&json!({"input": "hello"})).as_deref(),
            Some("hello")
        );
        let responses = json!({
            "input": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
        });
        assert!(anchor_from_body(&responses).unwrap().contains("hello"));
    }

    #[test]
    fn website_request_ids_are_stable_and_user_scoped() {
        let body = json!({"messages": [{"role": "user", "content": "hello"}]});
        let h = HeaderMap::new();
        let a = for_request(&h, "u1", Some(&body));
        let b = for_request(&h, "u1", Some(&body));
        let c = for_request(&h, "u2", Some(&body));
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.starts_with("klava-"));

        let h = headers(&[("x-session-id", "explicit")]);
        assert_eq!(for_request(&h, "u1", Some(&body)), "explicit");
    }

    #[test]
    fn fnv_and_sha_ids_are_deterministic() {
        assert_eq!(fnv_id("seed"), fnv_id("seed"));
        assert_ne!(fnv_id("seed"), fnv_id("other"));
        assert!(fnv_id("seed").starts_with("klava-"));
        assert_eq!(sha256_hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert!(for_text("seed").starts_with("klava-"));
    }
}
