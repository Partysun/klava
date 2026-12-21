//! CommandCode's first-party web search (Exa-backed).
//!
//! `POST https://api.commandcode.ai/v1/web-search`
//! `{query, numResults, allowedDomains?, blockedDomains?}`
//!
//! Returns ranked `{title, url, snippet}` results. Transient 429/5xx answers
//! are retried a couple of times without hiding a real outage.

use serde_json::{Value, json};

/// One ranked search result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchHit {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

const ATTEMPTS: usize = 3;

/// Build the `/v1/web-search` request body. `num_results` is clamped to the
/// route's 1..10 limit; include/exclude filters are mutually exclusive on the
/// wire, so exclude-only filters are sent as `blockedDomains` and the caller
/// still applies local filtering.
pub fn request_body(
    query: &str,
    num_results: usize,
    include_domains: &[String],
    exclude_domains: &[String],
) -> Value {
    let mut body = json!({
        "query": query,
        "numResults": num_results.clamp(1, 10),
    });
    if !include_domains.is_empty() {
        body["allowedDomains"] = json!(include_domains);
    } else if !exclude_domains.is_empty() {
        body["blockedDomains"] = json!(exclude_domains);
    }
    body
}

/// Whether a failed attempt is worth repeating once.
pub fn retryable(error: &str) -> bool {
    error.starts_with("http 429") || error.starts_with("http 5")
}

/// Convert the route's `{results: [{title, url, snippet}]}` answer into hits,
/// skipping entries without a URL.
pub fn parse_results(value: &Value) -> Vec<SearchHit> {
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
            Some(SearchHit {
                title,
                url: url.to_string(),
                snippet,
            })
        })
        .collect()
}

/// Run one CommandCode web search. Returns an unfiltered hit list; callers
/// apply their own domain filtering so existing search pipelines stay intact.
pub async fn search(
    client: &reqwest::Client,
    url: &str,
    key: &str,
    query: &str,
    num_results: usize,
    include_domains: &[String],
    exclude_domains: &[String],
) -> Result<Vec<SearchHit>, String> {
    if key.trim().is_empty() {
        return Err("CommandCode web-search key is not configured".to_string());
    }
    for attempt in 0..ATTEMPTS {
        match search_once(
            client,
            url,
            key,
            query,
            num_results,
            include_domains,
            exclude_domains,
        )
        .await
        {
            Ok(hits) => return Ok(hits),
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

async fn search_once(
    client: &reqwest::Client,
    url: &str,
    key: &str,
    query: &str,
    num_results: usize,
    include_domains: &[String],
    exclude_domains: &[String],
) -> Result<Vec<SearchHit>, String> {
    let body = request_body(query, num_results, include_domains, exclude_domains);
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
    Ok(parse_results(&value))
}

/// Extract the fetched content from CommandCode's `/v1/web-fetch` answer.
/// Supports the known wrapper keys and falls back to the raw text/JSON.
pub fn parse_fetch_response(bytes: &[u8]) -> String {
    fn pick(value: &Value) -> Option<String> {
        match value {
            Value::String(s) => Some(s.clone()),
            Value::Object(map) => {
                for key in ["content", "markdown", "text", "html", "result"] {
                    if let Some(s) = map.get(key).and_then(Value::as_str) {
                        return Some(s.to_string());
                    }
                }
                if let Some(data) = map.get("data") {
                    if let Some(found) = pick(data) {
                        return Some(found);
                    }
                }
                None
            }
            _ => None,
        }
    }
    match serde_json::from_slice::<Value>(bytes) {
        Ok(value) => pick(&value).unwrap_or_else(|| value.to_string()),
        Err(_) => String::from_utf8_lossy(bytes).trim().to_string(),
    }
}

/// Fetch one URL through CommandCode's `/v1/web-fetch` route.
pub async fn fetch(
    client: &reqwest::Client,
    url_endpoint: &str,
    key: &str,
    url: &str,
    format: Option<&str>,
) -> Result<String, String> {
    let url = url.trim();
    if url.is_empty() {
        return Err("web_fetch url is required".to_string());
    }
    if key.trim().is_empty() {
        return Err("CommandCode web-fetch key is not configured".to_string());
    }
    let mut body = json!({ "url": url });
    if let Some(format) = format.filter(|f| !f.trim().is_empty()) {
        body["format"] = json!(format.trim());
    }
    for attempt in 0..ATTEMPTS {
        let resp = client
            .post(url_endpoint)
            .timeout(std::time::Duration::from_secs(30))
            .header(reqwest::header::AUTHORIZATION, format!("Bearer {key}"))
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("transport: {e}"));
        let result = match resp {
            Ok(resp) => {
                let status = resp.status();
                match resp.bytes().await {
                    Ok(bytes) if status.is_success() => Ok(parse_fetch_response(&bytes)),
                    Ok(bytes) => Err(format!(
                        "http {status}: {}",
                        String::from_utf8_lossy(&bytes)
                            .chars()
                            .take(512)
                            .collect::<String>()
                    )),
                    Err(e) => Err(format!("read: {e}")),
                }
            }
            Err(e) => Err(e),
        };
        match result {
            Ok(content) => return Ok(content),
            Err(e) if attempt + 1 < ATTEMPTS && retryable(&e) => {
                tracing::warn!(
                    "web fetch: CommandCode transient failure ({e}); retry {}/{ATTEMPTS}",
                    attempt + 1
                );
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            }
            Err(e) => return Err(e),
        }
    }
    Err("CommandCode web fetch failed".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fetch_content_shapes() {
        assert_eq!(
            parse_fetch_response(br#"{"content":"hello"}"#),
            "hello"
        );
        assert_eq!(
            parse_fetch_response(br##"{"data":{"markdown":"# Title"}}"##),
            "# Title"
        );
        assert_eq!(parse_fetch_response(b"plain body"), "plain body");
        assert!(parse_fetch_response(br#"{"other":1}"#).contains("other"));
    }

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
        assert_eq!(docs[0].url, "https://a.example/x");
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
    fn request_body_clamps_and_builds_domain_filters() {
        let include = vec!["a.example".to_string()];
        let exclude = vec!["b.example".to_string()];
        let body = request_body("q", 99, &include, &exclude);
        assert_eq!(body["numResults"], 10);
        assert_eq!(body["allowedDomains"], json!(["a.example"]));
        assert!(body.get("blockedDomains").is_none());

        let body = request_body("q", 0, &[], &exclude);
        assert_eq!(body["numResults"], 1);
        assert_eq!(body["blockedDomains"], json!(["b.example"]));
        assert!(body.get("allowedDomains").is_none());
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
