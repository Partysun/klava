//! Yandex Search API v2 client.
//!
//! The REST endpoint returns the XML search response base64-encoded in
//! `rawData`; [`crate::search::xml`] parses it.

use crate::config::YandexSearchConfig;
use crate::search::settings::SearchSettings;
use crate::search::{Document, filter_documents};
use base64::Engine as _;
use serde_json::{Value, json};

/// Run one Yandex web search.
pub async fn search(
    client: &reqwest::Client,
    cfg: &YandexSearchConfig,
    query: &str,
    settings: &SearchSettings,
) -> Result<Vec<Document>, String> {
    let body = build_body(query, cfg, settings);
    let url = format!("{}/v2/web/search", cfg.url);
    let resp = client
        .post(&url)
        .timeout(std::time::Duration::from_secs(30))
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Api-Key {}", cfg.api_key),
        )
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("transport: {e}"))?;

    let status = resp.status();
    let bytes = resp.bytes().await.map_err(|e| format!("read: {e}"))?;
    if !status.is_success() {
        let excerpt = String::from_utf8_lossy(&bytes);
        let excerpt = redact_secrets(&excerpt, &cfg.api_key);
        return Err(format!(
            "http {status}: {}",
            excerpt.chars().take(512).collect::<String>()
        ));
    }

    let envelope: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("envelope json: {e}"))?;
    let raw = envelope
        .get("rawData")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing rawData".to_string())?;
    let xml = base64::engine::general_purpose::STANDARD
        .decode(raw)
        .map_err(|e| format!("rawData base64: {e}"))?;

    let documents = crate::search::xml::parse(&xml)?;
    Ok(filter_documents(
        documents,
        &settings.include_domains,
        &settings.exclude_domains,
    ))
}

/// Build the `/v2/web/search` request body.
pub fn build_body(query: &str, cfg: &YandexSearchConfig, settings: &SearchSettings) -> Value {
    let mut body = json!({
        "folderId": cfg.folder_id,
        "query": {
            "queryText": truncate_query(query),
            "searchType": cfg.search_type,
            "familyMode": "FAMILY_MODE_MODERATE",
            "fixTypoMode": "FIX_TYPO_MODE_ON",
        },
        "groupSpec": {
            "groupsOnPage": settings.max_results,
            "docsInGroup": 1,
        },
        "maxPassages": settings.context.max_passages(),
        "responseFormat": "FORMAT_XML",
        "l10n": cfg.l10n,
    });

    if !settings.include_domains.is_empty() {
        // Yandex accepts at most 5 sites per request.
        let sites: Vec<&str> = settings
            .include_domains
            .iter()
            .take(5)
            .map(String::as_str)
            .collect();
        body["site"] = json!({ "site": sites });
    }

    body
}

/// Remove the configured API key and short prefixes from an error message.
fn redact_secrets(text: &str, key: &str) -> String {
    if key.is_empty() {
        return text.to_string();
    }
    let mut out = text.to_string();
    let prefixes: Vec<&str> = [key.len(), 8.min(key.len()), 4.min(key.len())]
        .into_iter()
        .filter(|n| *n >= 4)
        .map(|n| &key[..n])
        .collect();
    for prefix in prefixes {
        out = out.replace(prefix, "[redacted]");
    }
    out
}

/// `queryText` is capped at 400 characters; cut on a word boundary when
/// possible and never split a UTF-8 code point.
pub fn truncate_query(query: &str) -> String {
    const MAX: usize = 400;
    if query.chars().count() <= MAX {
        return query.to_string();
    }
    let truncated: String = query.chars().take(MAX).collect();
    match truncated.rfind(char::is_whitespace) {
        Some(idx) if idx > MAX / 2 => truncated[..idx].to_string(),
        _ => truncated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> YandexSearchConfig {
        YandexSearchConfig {
            api_key: "secret-key".into(),
            folder_id: "folder".into(),
            url: "https://searchapi.api.cloud.yandex.net".into(),
            search_type: "SEARCH_TYPE_RU".into(),
            l10n: "LOCALIZATION_RU".into(),
        }
    }

    #[test]
    fn body_carries_folder_and_search_type() {
        let settings = SearchSettings {
            max_results: 7,
            ..SearchSettings::default()
        };
        let body = build_body("rust release", &cfg(), &settings);
        assert_eq!(body["folderId"], json!("folder"));
        assert_eq!(body["query"]["queryText"], json!("rust release"));
        assert_eq!(body["query"]["searchType"], json!("SEARCH_TYPE_RU"));
        assert_eq!(body["groupSpec"]["groupsOnPage"], json!(7));
        assert_eq!(body["responseFormat"], json!("FORMAT_XML"));
    }

    #[test]
    fn body_limits_sites_to_five() {
        let settings = SearchSettings {
            include_domains: (0..7).map(|i| format!("d{i}.example")).collect(),
            ..SearchSettings::default()
        };
        let body = build_body("q", &cfg(), &settings);
        assert_eq!(body["site"]["site"].as_array().unwrap().len(), 5);
    }

    #[test]
    fn query_truncates_on_a_word_boundary() {
        let query = "word ".repeat(200);
        let out = truncate_query(&query);
        assert!(out.chars().count() <= 400);
        assert!(!out.ends_with(' '));
    }

    #[test]
    fn redacts_key_prefixes_from_errors() {
        let out = redact_secrets("bad key secret-key and secret", "secret-key");
        assert!(!out.contains("secret-key"));
        assert!(out.contains("[redacted]"));
    }
}
