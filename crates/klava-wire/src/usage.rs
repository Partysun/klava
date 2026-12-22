//! Shared usage wire contract: one canonical token/usage view for every
//! upstream schema (Chat, Anthropic Messages, OpenAI Responses, Decisions).

use serde_json::Value;

/// Token buckets, clamped so cache counters never exceed the prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Tokens {
    pub prompt: i64,
    pub completion: i64,
    pub cache_read: i64,
    pub cache_write: i64,
}

impl Tokens {
    pub fn reported(prompt: i64, completion: i64, cache_read: i64, cache_write: i64) -> Self {
        let prompt = prompt.max(0);
        let completion = completion.max(0);
        let cache_read = cache_read.clamp(0, prompt);
        let cache_write = cache_write.clamp(0, prompt - cache_read);
        Self {
            prompt,
            completion,
            cache_read,
            cache_write,
        }
    }

    pub fn uncached_prompt(&self) -> i64 {
        (self.prompt - self.cache_read - self.cache_write).max(0)
    }

    pub fn total(&self) -> i64 {
        self.prompt + self.completion
    }
}

/// Canonical usage extracted from any supported upstream usage object.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Usage {
    pub tokens: Tokens,
    pub reasoning_tokens: i64,
    pub web_search_requests: i64,
    pub upstream_cost_usd: Option<f64>,
}

/// Parse an upstream USD amount rendered as number or string; ignore
/// non-positive/malformed values.
pub fn parse_usd(v: &Value) -> Option<f64> {
    let value = match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.parse::<f64>().ok(),
        _ => None,
    }?;
    (value.is_finite() && value > 0.0).then_some(value)
}

/// Parse one `usage` object, handling OpenAI/OpenRouter subset-style cache
/// details, Anthropic additive top-level cache counters, Responses details and
/// Decisions `input_tokens`/`output_tokens` shapes.
pub fn parse_usage_object(u: &Value) -> Option<Usage> {
    if !u.is_object() {
        return None;
    }
    let base_prompt = u
        .get("prompt_tokens")
        .or_else(|| u.get("input_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    let completion = u
        .get("completion_tokens")
        .or_else(|| u.get("output_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    let details = u
        .get("prompt_tokens_details")
        .or_else(|| u.get("input_tokens_details"));
    let detail = |key: &str| {
        details
            .and_then(|d| d.get(key))
            .and_then(Value::as_i64)
            .unwrap_or(0)
            .max(0)
    };

    let anthropic_cache_read = u.get("cache_read_input_tokens").and_then(Value::as_i64);
    let anthropic_cache_write = u
        .get("cache_creation_input_tokens")
        .and_then(Value::as_i64)
        .or_else(|| {
            u.get("cache_creation")
                .and_then(|c| c.as_object())
                .map(|o| {
                    o.values()
                        .filter_map(Value::as_i64)
                        .filter(|v| *v > 0)
                        .sum::<i64>()
                })
        });
    let (prompt, cache_read, cache_write) =
        if anthropic_cache_read.is_some() || anthropic_cache_write.is_some() {
            let cr = anthropic_cache_read.unwrap_or(0).max(0);
            let cw = anthropic_cache_write.unwrap_or(0).max(0);
            (base_prompt.saturating_add(cr).saturating_add(cw), cr, cw)
        } else {
            (
                base_prompt,
                detail("cached_tokens"),
                detail("cache_write_tokens"),
            )
        };

    let reasoning_tokens = u
        .get("completion_tokens_details")
        .or_else(|| u.get("output_tokens_details"))
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    let web_search_requests = u
        .get("server_tool_use")
        .and_then(|d| d.get("web_search_requests"))
        .or_else(|| u.get("web_search_requests"))
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    let upstream_cost_usd = u.get("cost").and_then(parse_usd);
    Some(Usage {
        tokens: Tokens::reported(prompt, completion, cache_read, cache_write),
        reasoning_tokens,
        web_search_requests,
        upstream_cost_usd,
    })
}

/// Parse the `usage` member of a full response/body object.
pub fn parse_body(body: &Value) -> Option<Usage> {
    let usage = body.get("usage")?;
    if usage.is_null() {
        return None;
    }
    parse_usage_object(usage)
}

/// Merge usage across cumulative SSE frames (max of each bucket, latest
/// upstream cost wins when present).
pub fn merge(acc: &mut Option<Usage>, new: Usage) {
    match acc {
        None => *acc = Some(new),
        Some(old) => {
            old.tokens = Tokens::reported(
                old.tokens.prompt.max(new.tokens.prompt),
                old.tokens.completion.max(new.tokens.completion),
                old.tokens.cache_read.max(new.tokens.cache_read),
                old.tokens.cache_write.max(new.tokens.cache_write),
            );
            old.reasoning_tokens = old.reasoning_tokens.max(new.reasoning_tokens);
            old.web_search_requests = old.web_search_requests.max(new.web_search_requests);
            old.upstream_cost_usd = new.upstream_cost_usd.or(old.upstream_cost_usd);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_chat_and_cache_details() {
        let v = json!({"usage": {
            "prompt_tokens": 1000, "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 800, "cache_write_tokens": 100},
            "completion_tokens_details": {"reasoning_tokens": 30},
            "server_tool_use": {"web_search_requests": 2},
            "cost": "0.0123"
        }});
        let u = parse_body(&v).unwrap();
        assert_eq!(u.tokens, Tokens::reported(1000, 50, 800, 100));
        assert_eq!(u.tokens.uncached_prompt(), 100);
        assert_eq!(u.reasoning_tokens, 30);
        assert_eq!(u.web_search_requests, 2);
        assert_eq!(u.upstream_cost_usd, Some(0.0123));
    }

    #[test]
    fn parses_anthropic_additive_cache_and_responses_details() {
        let anthropic = json!({"usage": {
            "input_tokens": 100, "output_tokens": 50,
            "cache_read_input_tokens": 800, "cache_creation_input_tokens": 100,
            "server_tool_use": {"web_search_requests": 2}
        }});
        let u = parse_body(&anthropic).unwrap();
        assert_eq!(u.tokens, Tokens::reported(1000, 50, 800, 100));
        assert_eq!(u.tokens.uncached_prompt(), 100);
        assert_eq!(u.web_search_requests, 2);

        let responses = json!({"usage": {
            "input_tokens": 500, "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 300, "cache_write_tokens": 50}
        }});
        let u = parse_body(&responses).unwrap();
        assert_eq!(u.tokens, Tokens::reported(500, 20, 300, 50));
    }

    #[test]
    fn merges_cumulative_frames_and_clamps_cache() {
        let mut acc = None;
        merge(&mut acc, parse_usage_object(&json!({"input_tokens":100,"cache_read_input_tokens":80,"cache_creation_input_tokens":20,"output_tokens":1})).unwrap());
        merge(
            &mut acc,
            parse_usage_object(&json!({"output_tokens":50})).unwrap(),
        );
        let u = acc.unwrap();
        assert_eq!(u.tokens, Tokens::reported(200, 50, 80, 20));

        let clamped = parse_usage_object(&json!({"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":10,"cache_write_tokens":10}})).unwrap();
        assert_eq!(clamped.tokens.cache_read, 10);
        assert_eq!(clamped.tokens.cache_write, 0);
    }
}
