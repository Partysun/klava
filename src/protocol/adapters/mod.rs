//! Lossless `Value`-based schema adapters for Messages/Responses.
//!
//! Request normalization rejects unknown top-level fields explicitly
//! (`400 unsupported_feature`) instead of silently dropping them; native
//! protocol forwarding bypasses these adapters and preserves the raw envelope.

use serde_json::{Map, Value, json};

use crate::error::{Error, Result};

fn object<'a>(v: &'a Value, what: &str) -> Result<&'a Map<String, Value>> {
    v.as_object()
        .ok_or_else(|| Error::Transform(format!("{what} must be a JSON object")))
}

fn required_str<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<&'a str> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Transform(format!("missing or invalid field `{key}`")))
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::Transform(format!("unsupported_feature: {}", message.into()))
}

fn check_top_level_fields(obj: &Map<String, Value>, allowed: &[&str]) -> Result<()> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(unsupported(format!(
                "field `{key}` cannot be translated to Chat Completions; \
                 use a model entry with the matching native protocol or remove the field"
            )));
        }
    }
    Ok(())
}

fn tool_choice_messages(choice: &Value) -> Option<Value> {
    match choice.get("type").and_then(Value::as_str) {
        Some("auto") => Some(json!("auto")),
        Some("any") => Some(json!("required")),
        Some("none") => Some(json!("none")),
        Some("tool") => choice
            .get("name")
            .and_then(Value::as_str)
            .map(|name| json!({ "type": "function", "function": { "name": name } })),
        _ => None,
    }
}

fn tool_choice_responses(choice: &Value) -> Option<Value> {
    match choice {
        Value::String(_) => Some(choice.clone()),
        Value::Object(obj) => {
            if let Some(name) = obj.get("name").and_then(Value::as_str) {
                Some(json!({ "type": "function", "function": { "name": name } }))
            } else if obj.contains_key("function") {
                Some(choice.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

#[derive(Clone)]
enum Part {
    Text(String),
    Raw(Value),
}

impl Part {
    fn into_value(self) -> Value {
        match self {
            Part::Text(text) => json!({ "type": "text", "text": text }),
            Part::Raw(v) => v,
        }
    }
}

fn finalize_content(parts: Vec<Part>) -> Option<Value> {
    if parts.is_empty() {
        return None;
    }
    if parts.len() == 1
        && let Part::Text(text) = &parts[0]
    {
        return Some(Value::String(text.clone()));
    }
    Some(Value::Array(parts.into_iter().map(Part::into_value).collect()))
}

fn message_text(role: &str, content: Option<Value>) -> Value {
    let mut m = Map::new();
    m.insert("role".into(), json!(role));
    if let Some(content) = content {
        m.insert("content".into(), content);
    }
    Value::Object(m)
}

fn map_finish_reason_to_stop_reason(reason: &str) -> &'static str {
    match reason {
        "tool_calls" => "tool_use",
        "stop" => "end_turn",
        "length" => "max_tokens",
        "content_filter" => "refusal",
        _ => "end_turn",
    }
}

fn token_field(v: Option<&Value>) -> u64 {
    v.and_then(Value::as_u64).unwrap_or(0)
}

fn copy_detail_extras(
    out: &mut Map<String, Value>,
    details: &Map<String, Value>,
    known: &[&str],
) {
    for (key, value) in details {
        if !known.contains(&key.as_str()) {
            out.insert(key.clone(), value.clone());
        }
    }
}

mod chat;
mod messages;
mod responses;

pub(super) use chat::render_chat_value;
pub(super) use messages::{messages_to_chat, render_messages_value};
pub(super) use responses::{responses_to_chat, render_responses_value};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::openai;
    use crate::protocol::NormalizeOptions;
    use crate::anthropic::transform::anthropic_to_openai_with_options;
    use crate::models::anthropic as anthropic_models;
    use crate::models::responses as responses_models;
    use crate::responses::responses_to_openai;

    fn compare_messages(input: Value, cache_control: bool) {
        let old_req: anthropic_models::AnthropicRequest =
            serde_json::from_value(input.clone()).unwrap();
        let old = anthropic_to_openai_with_options(old_req, None, None, cache_control).unwrap();
        let new = messages_to_chat(
            &input,
            &NormalizeOptions {
                cache_control,
            },
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(old).unwrap(),
            serde_json::to_value(new).unwrap()
        );
    }

    fn compare_responses(input: Value) {
        let old_req: responses_models::ResponsesRequest =
            serde_json::from_value(input.clone()).unwrap();
        let old = responses_to_openai(old_req).unwrap();
        let new = responses_to_chat(&input).unwrap();
        assert_eq!(
            serde_json::to_value(old).unwrap(),
            serde_json::to_value(new).unwrap()
        );
    }

    #[test]
    fn messages_conversion_matches_typed_reference() {
        compare_messages(
            json!({
                "model": "m",
                "max_tokens": 100,
                "system": [
                    {"type": "text", "text": "be terse", "cache_control": {"type": "ephemeral"}}
                ],
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [
                        {"type": "text", "text": "calling"},
                        {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"cmd": "ls"}}
                    ]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "out", "is_error": true},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                        {"type": "document", "title": "notes", "context": "ctx", "source": {"type": "text", "data": "hello"}}
                    ]}
                ],
                "top_k": 40,
                "stop_sequences": ["x"],
                "stream": true,
                "tools": [
                    {"name": "bash", "description": "run", "input_schema": {"type": "object"}},
                    {"type": "web_search_20250305", "name": "web_search"}
                ],
                "tool_choice": {"type": "tool", "name": "bash", "disable_parallel_tool_use": true},
                "metadata": {"user_id": "u1"},
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "service_tier": "flex"
            }),
            true,
        );
        compare_messages(json!({"model": "m", "max_tokens": 10, "messages": []}), false);
    }

    #[test]
    fn messages_unknown_field_and_server_tool_fail_explicitly() {
        let err = messages_to_chat(
            &json!({"model":"m","max_tokens":1,"messages":[],"future_knob":true}),
            &NormalizeOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unsupported_feature") && err.contains("future_knob"), "{err}");

        let err = messages_to_chat(
            &json!({"model":"m","max_tokens":1,"messages":[],"tools":[{"type":"computer_20241022","name":"computer"}]}),
            &NormalizeOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unsupported_feature") && err.contains("computer_20241022"), "{err}");
    }

    #[test]
    fn responses_conversion_matches_typed_reference() {
        compare_responses(json!({
            "model": "gpt-4",
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
                ]},
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque", "summary": []},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "I will run both."}]},
                {"type": "function_call", "id": "fc_1", "call_id": "call_one", "name": "bash", "arguments": "{\"command\":\"echo one\"}"},
                {"type": "function_call", "id": "fc_2", "call_id": "call_two", "name": "bash", "arguments": "{\"command\":\"echo two\"}"},
                {"type": "function_call_output", "call_id": "call_one", "output": "one"},
                {"type": "function_call_output", "call_id": "call_two", "output": [{"type": "input_text", "text": "two"}]},
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "harness note"}]}
            ],
            "instructions": "Be nice",
            "max_output_tokens": 256,
            "temperature": 0.3,
            "top_p": 0.9,
            "reasoning": {"effort": "high"},
            "stream": false,
            "tools": [{
                "type": "function", "name": "get_weather", "description": "Gets weather",
                "parameters": {"type": "object", "properties": {}}
            }],
            "tool_choice": {"type": "function", "name": "get_weather"},
            "parallel_tool_calls": false,
            "text": {"format": {"type": "json_schema", "name": "answer", "schema": {"type": "object"}, "strict": true}},
            "metadata": {"session": "abc"},
            "user": "u-1",
            "service_tier": "flexible",
            "store": true,
            "max_tool_calls": 3,
            "prompt_cache_key": "cache-1",
            "safety_identifier": "safe-1"
        }));
        compare_responses(json!({"model": "gpt-4", "input": "hi"}));
    }

    #[test]
    fn responses_stateful_and_unknown_fields_fail_explicitly() {
        for (field, value) in [
            ("background", json!(true)),
            ("conversation", json!("conv_1")),
            ("previous_response_id", json!("resp_prev")),
        ] {
            let mut input = json!({"model": "gpt-4", "input": "hi"});
            input[field] = value;
            let err = responses_to_chat(&input).unwrap_err().to_string();
            assert!(err.contains("unsupported_feature"), "{field}: {err}");
        }
        let err = responses_to_chat(&json!({
            "model": "gpt-4", "input": "hi", "future_knob": true
        }))
        .unwrap_err()
        .to_string();
        assert!(err.contains("unsupported_feature") && err.contains("future_knob"), "{err}");
    }

    fn legacy_anthropic_response(response: &Value) -> Value {
        let typed: openai::OpenAIResponse = serde_json::from_value(response.clone()).unwrap();
        serde_json::to_value(crate::anthropic::transform::openai_to_anthropic(typed).unwrap())
            .unwrap()
    }

    fn legacy_responses_response(response: &Value, request: Option<&Value>) -> Value {
        let typed: openai::OpenAIResponse = serde_json::from_value(response.clone()).unwrap();
        let req: Option<crate::models::responses::ResponsesRequest> = request
            .map(|value| serde_json::from_value(value.clone()).unwrap());
        serde_json::to_value(crate::responses::openai_to_responses(typed, req.as_ref()).unwrap())
            .unwrap()
    }

    fn normalize_responses_volatile(mut value: Value) -> Value {
        value["created_at"] = json!(0);
        value["completed_at"] = json!(0);
        if let Some(output) = value["output"].as_array_mut() {
            for item in output {
                if item.get("type").and_then(Value::as_str) == Some("reasoning") {
                    item["id"] = json!("rs_test");
                } else if item.get("type").and_then(Value::as_str) == Some("message") {
                    item["id"] = json!("msg_test");
                }
            }
        }
        value
    }

    fn parity_response_fixture() -> Value {
        json!({
            "id": "chatcmpl-abc123",
            "object": "chat.completion",
            "created": 42,
            "model": "zai-org/GLM-4.7",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "The answer",
                    "reasoning_content": "Let me think...",
                    "tool_calls": [{
                        "id": "chatcmpl-tool-b8ce01f013736044",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 40},
                "completion_tokens_details": {"reasoning_tokens": 5},
                "cost": "0.001",
                "future_counter": 3
            }
        })
    }

    #[test]
    fn messages_response_renderer_matches_typed_reference() {
        let response = parity_response_fixture();
        let old = legacy_anthropic_response(&response);
        let new = render_messages_value(&response).unwrap();
        assert_eq!(old, new);
        assert_eq!(new["id"], "msg_abc123");
        assert_eq!(new["content"][0]["type"], "thinking");
        assert_eq!(new["content"][1]["type"], "text");
        assert_eq!(new["content"][2]["type"], "tool_use");
        assert_eq!(new["content"][2]["id"], "toolu_b8ce01f013736044");
        assert_eq!(new["stop_reason"], "tool_use");
        assert_eq!(new["usage"]["cost"], "0.001");
        assert_eq!(new["usage"]["future_counter"], 3);

        let refusal = json!({
            "id": "chatcmpl-ref",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": null},
                "finish_reason": "content_filter"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1}
        });
        assert_eq!(
            legacy_anthropic_response(&refusal),
            render_messages_value(&refusal).unwrap()
        );
        let rendered = render_messages_value(&refusal).unwrap();
        assert_eq!(rendered["stop_reason"], "refusal");
        assert_eq!(rendered["stop_details"]["type"], "refusal");
    }

    fn parity_responses_request() -> Value {
        json!({
            "model": "gpt-4",
            "input": "Hi",
            "instructions": "Be nice",
            "max_output_tokens": 256,
            "temperature": 0.3,
            "top_p": 0.9,
            "truncation": "auto",
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Gets weather",
                "strict": false,
                "parameters": {"type": "object", "properties": {}}
            }],
            "tool_choice": {"type": "function", "name": "get_weather"},
            "parallel_tool_calls": false,
            "store": true,
            "metadata": {"session": "abc"},
            "previous_response_id": "resp_prev",
            "service_tier": "flexible"
        })
    }

    #[test]
    fn responses_response_renderer_matches_typed_reference() {
        let mut response = parity_response_fixture();
        response["id"] = json!("resp_orig");
        let request = parity_responses_request();
        let old = normalize_responses_volatile(legacy_responses_response(
            &response,
            Some(&request),
        ));
        let new = normalize_responses_volatile(
            render_responses_value(&response, Some(&request)).unwrap(),
        );
        assert_eq!(old, new);
        assert_eq!(new["id"], "resp_orig");
        assert_eq!(new["output"][0]["type"], "reasoning");
        assert_eq!(new["output"][1]["type"], "message");
        assert_eq!(new["output"][2]["type"], "function_call");
        assert_eq!(new["output"][2]["call_id"], "call_b8ce01f013736044");

        // Request-less conversion still carries the defaults.
        let old_defaults =
            normalize_responses_volatile(legacy_responses_response(&response, None));
        let new_defaults =
            normalize_responses_volatile(render_responses_value(&response, None).unwrap());
        assert_eq!(old_defaults, new_defaults);
    }

    #[test]
    fn value_response_renderers_preserve_unknown_usage_and_echo_fields() {
        let mut response = parity_response_fixture();
        response["usage"]["prompt_tokens_details"]["future_input_detail"] = json!(5);
        response["usage"]["completion_tokens_details"]["future_output_detail"] = json!(6);
        let messages = render_messages_value(&response).unwrap();
        assert_eq!(
            messages["usage"]["input_tokens_details"]["future_input_detail"],
            json!(5)
        );
        assert_eq!(
            messages["usage"]["output_tokens_details"]["future_output_detail"],
            json!(6)
        );

        let response_value = render_responses_value(&response, None).unwrap();
        assert_eq!(
            response_value["usage"]["input_tokens_details"]["future_input_detail"],
            json!(5)
        );
        assert_eq!(
            response_value["usage"]["output_tokens_details"]["future_output_detail"],
            json!(6)
        );

        let request = json!({
            "model": "gpt-4",
            "input": "hi",
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "parameters": {"type": "object"},
                "future_tool_field": true
            }],
            "future_echo": "kept"
        });
        let rendered = render_responses_value(&response, Some(&request)).unwrap();
        assert_eq!(rendered["tools"][0]["future_tool_field"], json!(true));
    }
}
