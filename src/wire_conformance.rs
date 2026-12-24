//! Shared conformance fixtures run against the CLI host.
//!
//! The same fixture JSON strings are run by the website proxy in
//! `klava-website/proxy/src/proxy/conformance.rs`.

use axum::http::HeaderMap;
use bytes::Bytes;
use futures::stream::{self, StreamExt};
use serde_json::Value;

use crate::models::openai::{OpenAIRequest, Usage};
use crate::providers::{JigorBackend, Model, Type as ProviderType, UpstreamProtocol};
use klava_wire::fixtures::{
    PROTOCOL_FIXTURES, SESSION_FIXTURES, SSE_FIXTURES, TRANSLATION_FIXTURES, USAGE_FIXTURES,
};
use klava_wire::providers::{ProviderKind, provider_kind};

fn json(raw: &str) -> Value {
    serde_json::from_str(raw).expect("fixture JSON")
}

fn headers(pairs: &Value) -> HeaderMap {
    let mut out = HeaderMap::new();
    for pair in pairs.as_array().unwrap() {
        out.insert(
            axum::http::header::HeaderName::from_bytes(pair[0].as_str().unwrap().as_bytes())
                .unwrap(),
            pair[1].as_str().unwrap().parse().unwrap(),
        );
    }
    out
}

#[test]
fn cli_protocol_surfaces_match_shared_fixtures() {
    let fixtures = json(PROTOCOL_FIXTURES);
    for case in fixtures["endpoints"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let surface = case["surface"].as_str().unwrap();
        let method = case["method"].as_str().unwrap();
        let path = case["path"].as_str().unwrap();
        let _ = method;

        // The CLI exposes client-facing chat/messages/responses handlers; the
        // shared surface vocabulary must map them to the same native protocol.
        let expected_protocol = match surface {
            "chat_completions" => Some(UpstreamProtocol::Chat),
            "messages" => Some(UpstreamProtocol::Messages),
            "responses" => Some(UpstreamProtocol::Responses),
            _ => None,
        };
        assert_eq!(
            UpstreamProtocol::parse(surface),
            expected_protocol,
            "{name}: protocol parse"
        );
        if let Some(protocol) = expected_protocol {
            let expected_name = match surface {
                "chat_completions" => "chat",
                other => other,
            };
            assert_eq!(protocol.as_str(), expected_name, "{name}: protocol name");
        }
        // Session requirement is shared even though only the gateway mounts
        // all upstream surfaces.
        let expected_session = matches!(surface, "chat_completions" | "messages" | "responses");
        assert_eq!(
            crate::session::endpoint_requires_session(path),
            expected_session,
            "{name}: session endpoint"
        );
    }
}

#[test]
fn cli_provider_contract_matches_shared_fixtures() {
    let fixtures = json(PROTOCOL_FIXTURES);
    for case in fixtures["providers"].as_array().unwrap() {
        let raw = case["provider"].as_str().unwrap();
        let canonical = case["canonical"].as_str().unwrap();
        let kind = ProviderKind::parse(raw).unwrap_or_else(|| panic!("provider {raw}"));
        assert_eq!(kind.as_str(), canonical, "{raw}");
        assert_eq!(provider_kind(raw), kind, "{raw}");
        if let Some(expected) = case["jigor_backend"].as_str() {
            let backend = JigorBackend::parse(raw).unwrap_or_else(|| panic!("jigor {raw}"));
            assert_eq!(backend.as_str(), expected, "{raw}: jigor backend");
        }
    }

    // Host-side provider detection and session requirement agree with the
    // shared contract.
    let cc = Model {
        name: "claude".into(),
        provider_type: ProviderType::OpenAICompatible,
        base_url: Some("https://api.commandcode.ai/provider".into()),
        model: Some("claude-sonnet".into()),
        ..Model::default()
    };
    assert!(cc.is_commandcode());
    assert!(provider_kind("commandcode").requires_session_header());
    assert_eq!(cc.upstream_protocol(), UpstreamProtocol::Messages);
    assert_eq!(
        crate::session::for_entry_body(&cc, Some("explicit"), &Value::Null).as_deref(),
        Some("explicit")
    );

    let or = Model {
        name: "m".into(),
        provider_type: ProviderType::OpenAICompatible,
        base_url: Some("https://openrouter.ai/api".into()),
        api_key: Some("k".into()),
        ..Model::default()
    };
    assert!(or.is_openrouter());
    assert_eq!(or.upstream_protocol(), UpstreamProtocol::Chat);
    assert_eq!(
        crate::session::for_entry_body(&or, Some("explicit"), &Value::Null),
        None
    );
}

#[test]
fn cli_usage_models_preserve_shared_fixture_counters() {
    let fixtures = json(USAGE_FIXTURES);
    for case in fixtures["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        if case["null"].as_bool() == Some(true) {
            // CLI's typed Usage is only constructed for OpenAI Chat usage; a
            // null usage object still parses to defaults when present in a body.
            continue;
        }
        if case["openai_typed"].as_bool() != Some(true) {
            continue;
        }
        let usage_value = &case["body"]["usage"];
        let typed: Usage = serde_json::from_value(usage_value.clone())
            .unwrap_or_else(|e| panic!("{name}: deserialize CLI Usage: {e}"));
        assert_eq!(
            typed.prompt_tokens as i64,
            case["prompt"].as_i64().unwrap(),
            "{name}"
        );
        assert_eq!(
            typed.completion_tokens as i64,
            case["completion"].as_i64().unwrap(),
            "{name}"
        );
        let expected_cached = case["cache_read"].as_i64().unwrap() as u32;
        let got_cached = typed
            .prompt_tokens_details
            .as_ref()
            .map(|d| d.cached_tokens)
            .unwrap_or(0);
        assert_eq!(got_cached, expected_cached, "{name}: cached");
        let expected_write = case["cache_write"].as_i64().unwrap() as u32;
        let got_write = typed
            .prompt_tokens_details
            .as_ref()
            .and_then(|d| d.extra.get("cache_write_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        assert_eq!(got_write, expected_write, "{name}: cache write");
        let got_reasoning = typed
            .completion_tokens_details
            .as_ref()
            .map(|d| d.reasoning_tokens)
            .unwrap_or(0);
        assert_eq!(
            got_reasoning as i64,
            case["reasoning"].as_i64().unwrap(),
            "{name}"
        );
        if let Some(cost) = case["upstream_cost_usd"].as_str() {
            assert_eq!(
                typed.extra.get("cost").and_then(Value::as_str),
                Some(cost),
                "{name}: extra cost preserved"
            );
        }
    }
}

#[tokio::test]
async fn cli_raw_sse_passthrough_matches_shared_fixtures() {
    let fixtures = json(SSE_FIXTURES);
    for case in fixtures["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let stream_text = case["stream"].as_str().unwrap();
        let marker = case["split_inside"].as_str().unwrap();
        let split =
            stream_text.find(marker).unwrap() + case["split_offset"].as_u64().unwrap() as usize;
        let bytes = stream_text.as_bytes();
        let chunks: Vec<Result<Bytes, crate::error::Error>> = vec![
            Ok(Bytes::copy_from_slice(&bytes[..split])),
            Ok(Bytes::copy_from_slice(&bytes[split..])),
        ];
        let upstream = stream::iter(chunks);
        let converted = crate::protocol::raw_chat_stream(upstream);
        futures::pin_mut!(converted);
        let mut out = Vec::new();
        while let Some(next) = converted.next().await {
            out.extend_from_slice(&next.expect("stream item"));
        }
        let text = String::from_utf8(out).expect("UTF-8 output");
        for needle in case["expect_contains"].as_array().unwrap() {
            let needle = needle.as_str().unwrap();
            assert!(
                text.contains(needle),
                "{name}: missing {needle:?} in {text}"
            );
        }
        for needle in case["expect_not_contains"].as_array().unwrap() {
            let needle = needle.as_str().unwrap();
            assert!(
                !text.contains(needle),
                "{name}: leaked {needle:?} in {text}"
            );
        }
        // Usage survives the CLI passthrough and still deserializes to the
        // typed host model with the fixture's counters.
        let mut found = None;
        for line in text.lines() {
            let Some(payload) = line.strip_prefix("data:") else {
                continue;
            };
            let payload = payload.trim();
            if payload.is_empty() || payload == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(payload) else {
                continue;
            };
            if v.get("usage").is_some_and(|u| !u.is_null()) {
                found = Some(v["usage"].clone());
            }
        }
        let usage_json = found.unwrap_or_else(|| panic!("{name}: no usage frame in output"));
        let typed: Usage = serde_json::from_value(usage_json).unwrap();
        let expected = &case["usage"];
        assert_eq!(
            typed.prompt_tokens as i64,
            expected["prompt"].as_i64().unwrap(),
            "{name}"
        );
        assert_eq!(
            typed.completion_tokens as i64,
            expected["completion"].as_i64().unwrap(),
            "{name}"
        );
    }
}

#[test]
fn cli_session_resolution_matches_shared_fixtures() {
    let fixtures = json(SESSION_FIXTURES);
    for case in fixtures["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let h = headers(&case["headers"]);
        let body = &case["body"];
        let req: OpenAIRequest = serde_json::from_value(body.clone()).expect("request body");
        let incoming = crate::session::from_headers(&h);
        match case["explicit"].as_str() {
            Some(explicit) => {
                assert_eq!(incoming.as_deref(), Some(explicit), "{name}");
                assert_eq!(
                    crate::session::resolve(incoming.as_deref(), &req),
                    explicit,
                    "{name}"
                );
            }
            None => {
                assert_eq!(incoming, None, "{name}");
                let later: OpenAIRequest =
                    serde_json::from_value(case["later_body"].clone()).expect("later body");
                let other: OpenAIRequest =
                    serde_json::from_value(case["other_body"].clone()).expect("other body");
                let a = crate::session::resolve(None, &req);
                let b = crate::session::resolve(None, &req);
                let later_id = crate::session::resolve(None, &later);
                let other_id = crate::session::resolve(None, &other);
                assert_eq!(a, b, "{name}: deterministic");
                assert_eq!(a, later_id, "{name}: anchor stable across turns");
                assert_ne!(a, other_id, "{name}: conversation scoped");
                assert!(a.starts_with("klava-") && a.len() <= 256, "{name}");
            }
        }
        // `for_entry_body` uses the same shared anchor and host determinism.
        let cc = Model {
            name: "m".into(),
            provider_type: ProviderType::OpenAICompatible,
            base_url: Some("https://api.commandcode.ai/provider".into()),
            ..Model::default()
        };
        let body_session = crate::session::for_entry_body(&cc, incoming.as_deref(), body)
            .unwrap_or_else(|| panic!("{name}: commandcode session"));
        if let Some(explicit) = case["explicit"].as_str() {
            assert_eq!(body_session, explicit, "{name}: entry body explicit");
        } else {
            assert!(body_session.starts_with("klava-"), "{name}: entry derived");
            let later_entry =
                crate::session::for_entry_body(&cc, None, &case["later_body"]).unwrap();
            assert_eq!(body_session, later_entry, "{name}: entry anchor stable");
            let other_entry =
                crate::session::for_entry_body(&cc, None, &case["other_body"]).unwrap();
            assert_ne!(
                body_session, other_entry,
                "{name}: entry conversation scoped"
            );
        }
    }
}

fn assert_json_subset(expected: &Value, actual: &Value, context: &str) {
    match expected {
        Value::Object(expected_obj) => {
            let actual_obj = actual
                .as_object()
                .unwrap_or_else(|| panic!("{context}: expected object, got {actual}"));
            for (key, expected_value) in expected_obj {
                let actual_value = actual_obj
                    .get(key)
                    .unwrap_or_else(|| panic!("{context}: missing key {key} in {actual}"));
                assert_json_subset(expected_value, actual_value, &format!("{context}.{key}"));
            }
        }
        Value::Array(expected_items) => {
            let actual_items = actual
                .as_array()
                .unwrap_or_else(|| panic!("{context}: expected array, got {actual}"));
            assert_eq!(
                actual_items.len(),
                expected_items.len(),
                "{context}: array length in {actual}"
            );
            for (index, (expected_item, actual_item)) in
                expected_items.iter().zip(actual_items).enumerate()
            {
                assert_json_subset(
                    expected_item,
                    actual_item,
                    &format!("{context}[{index}]"),
                );
            }
        }
        _ => assert_eq!(expected, actual, "{context}"),
    }
}

fn fixture_path<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    let mut current = value;
    for part in path.split('.') {
        current = if let Ok(index) = part.parse::<usize>() {
            current.get(index)?
        } else {
            current.get(part)?
        };
    }
    Some(current)
}

#[test]
fn cli_translation_request_fixtures_match() {
    let fixtures = json(TRANSLATION_FIXTURES);
    for case in fixtures["request_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let api = crate::protocol::ClientApi::from_surface(case["api"].as_str().unwrap())
            .unwrap_or_else(|| panic!("{name}: unknown api"));
        let options = crate::protocol::NormalizeOptions {
            cache_control: case["cache_control"].as_bool().unwrap_or(false),
        };
        let out = crate::protocol::normalize_request(api, &case["request"], &options)
            .unwrap_or_else(|e| panic!("{name}: normalize failed: {e}"));
        let actual = serde_json::to_value(out).unwrap();
        assert_json_subset(&case["expect_request"], &actual, name);
    }
}

#[test]
fn cli_translation_response_fixtures_match() {
    let fixtures = json(TRANSLATION_FIXTURES);
    for case in fixtures["response_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let api = crate::protocol::ClientApi::from_surface(case["api"].as_str().unwrap())
            .unwrap_or_else(|| panic!("{name}: unknown api"));
        let request = (!case["request"].is_null()).then_some(&case["request"]);
        let rendered = crate::protocol::render_response_value(
            api,
            &case["chat_response"],
            request,
        )
        .unwrap_or_else(|e| panic!("{name}: render failed: {e}"));
        for check in case["checks"].as_array().unwrap() {
            let path = check["path"].as_str().unwrap();
            let expected = &check["equals"];
            let actual = fixture_path(&rendered, path);
            assert_eq!(actual, Some(expected), "{name}: path {path} in {rendered}");
        }
    }
}

#[tokio::test]
async fn cli_translation_stream_fixtures_match() {
    let fixtures = json(TRANSLATION_FIXTURES);
    for case in fixtures["stream_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let api = crate::protocol::ClientApi::from_surface(case["api"].as_str().unwrap())
            .unwrap_or_else(|| panic!("{name}: unknown api"));
        let stream_text = case["stream"].as_str().unwrap();
        let chunk_size = case["chunk_size"].as_u64().unwrap_or(16) as usize;
        let chunks: Vec<Result<Bytes, crate::error::Error>> = stream_text
            .as_bytes()
            .chunks(chunk_size.max(1))
            .map(|chunk| Ok(Bytes::copy_from_slice(chunk)))
            .collect();
        let converted = crate::protocol::convert_chat_stream(
            api,
            crate::protocol::StreamContext {
                model: "fixture-model".to_string(),
            },
            stream::iter(chunks),
        );
        futures::pin_mut!(converted);
        let mut text = String::new();
        while let Some(item) = converted.next().await {
            let bytes = item.unwrap_or_else(|e| panic!("{name}: stream error: {e}"));
            text.push_str(&String::from_utf8_lossy(&bytes));
        }
        for needle in case["expect_contains"].as_array().unwrap() {
            let needle = needle.as_str().unwrap();
            assert!(text.contains(needle), "{name}: missing {needle:?} in {text}");
        }
        for needle in case["expect_not_contains"].as_array().unwrap() {
            let needle = needle.as_str().unwrap();
            assert!(
                !text.contains(needle),
                "{name}: leaked {needle:?} in {text}"
            );
        }
    }
}
