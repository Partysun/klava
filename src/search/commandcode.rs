//! CommandCode's first-party web search (Exa-backed).
//!
//! The route is callable with the same API key as CommandCode chat:
//!
//! ```text
//! POST https://api.commandcode.ai/v1/web-search
//! {"query": "...", "numResults": 1..10,
//!  "allowedDomains": ["..."], "blockedDomains": ["..."]}
//! ```
//!
//! It returns ranked `{title, url, snippet}` results. A transient `502` from
//! the route is retried a couple of times before the search is reported as
//! failed.

use crate::search::settings::SearchSettings;
use crate::search::{Document, filter_documents};
use serde_json::{Value, json};

const ATTEMPTS: usize = 3;

/// Run one CommandCode web search.
pub async fn search(
    client: &reqwest::Client,
    url: &str,
    key: &str,
    query: &str,
    settings: &SearchSettings,
) -> Result<Vec<Document>, String> {
    if key.trim().is_empty() {
        return Err("CommandCode web-search key is not configured".to_string());
    }
    for attempt in 0..ATTEMPTS {
        match search_once(client, url, key, query, settings).await {
            Ok(documents) => return Ok(documents),
            Err(e) if attempt + 1 < ATTEMPTS && retryable(&e) => {
                tracing::warn!(
                    "web search: CommandCode transient failure ({e}); retry {}/{ATTEMPTS}",
                    attempt + 1
                );
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            }
            Err(e) => return Err(e),
        }
    }
    Err("CommandCode web search failed".to_string())
}

fn retryable(error: &str) -> bool {
    error.starts_with("http 429") || error.starts_with("http 5")
}

async fn search_once(
    client: &reqwest::Client,
    url: &str,
    key: &str,
    query: &str,
    settings: &SearchSettings,
) -> Result<Vec<Document>, String> {
    let mut body = json!({
        "query": query,
        "numResults": settings.max_results.clamp(1, 10),
    });
    if !settings.include_domains.is_empty() {
        body["allowedDomains"] = json!(settings.include_domains);
    } else if !settings.exclude_domains.is_empty() {
        // The route rejects both filters in one request; local filtering below
        // still applies the excluded domains.
        body["blockedDomains"] = json!(settings.exclude_domains);
    }

    let resp = client
        .post(url)
        .timeout(std::time::Duration::from_secs(30))
        .header(reqwest::header::AUTHORIZATION, format!("Bearer {key}"))
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("transport: {e}"))?;

    let status = resp.status();
    let bytes = resp.bytes().await.map_err(|e| format!("read: {e}"))?;
    if !status.is_success() {
        let excerpt = String::from_utf8_lossy(&bytes);
        return Err(format!(
            "http {status}: {}",
            excerpt.chars().take(512).collect::<String>()
        ));
    }

    let value: Value = serde_json::from_slice(&bytes).map_err(|e| format!("json: {e}"))?;
    Ok(filter_documents(
        parse_results(&value),
        &settings.include_domains,
        &settings.exclude_domains,
    ))
}

/// Convert the route's `{results: [{title, url, snippet}]}` answer into
/// documents, skipping entries without a URL.
fn parse_results(value: &Value) -> Vec<Document> {
    let Some(results) = value.get("results").and_then(Value::as_array) else {
        return Vec::new();
    };
    results
        .iter()
        .filter_map(|result| {
            let url = result.get("url").and_then(Value::as_str)?;
            let title = result
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or(url)
                .to_string();
            let snippet = result
                .get("snippet")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            Some(Document {
                url: url.to_string(),
                title,
                snippet,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_results_and_skips_url_less_entries() {
        let value = json!({
            "query": "q",
            "results": [
                {"title": "A", "url": "https://a.example/x", "snippet": "alpha"},
                {"title": "no url", "snippet": "ignored"},
                {"url": "https://b.example"},
            ]
        });
        let docs = parse_results(&value);
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].title, "A");
        assert_eq!(docs[0].domain(), "a.example");
        assert_eq!(docs[0].snippet, "alpha");
        assert_eq!(docs[1].title, "https://b.example");
        assert_eq!(docs[1].snippet, "");
    }

    #[test]
    fn empty_payloads_are_empty() {
        assert!(parse_results(&json!({})).is_empty());
        assert!(parse_results(&json!({"results": "nope"})).is_empty());
    }

    #[test]
    fn retries_only_transient_http_failures() {
        assert!(retryable("http 500 Internal Server Error: x"));
        assert!(retryable("http 502 Bad Gateway: temporarily unavailable"));
        assert!(retryable("http 429 Too Many Requests"));
        assert!(!retryable("http 400 Bad Request"));
        assert!(!retryable("transport: connection refused"));
    }
}
