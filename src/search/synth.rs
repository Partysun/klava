//! Synthesis for direct search backends: turn retrieved snippets into a
//! grounded answer with the selected model.
//!
//! The search document list is numbered and the model is asked to cite the
//! numbers it uses. The returned [`SearchOutcome`] keeps the cited documents as
//! sources. If the synthesis call fails, a deterministic list of titles, URLs
//! and snippets is returned instead, so the agent still sees the results.

use crate::config::Config;
use crate::models::openai;
use crate::search::Document;
use crate::search::settings::SearchSettings;
use crate::search::wire::{SearchOutcome, Source};
use reqwest::Client;
use serde_json::json;

/// Synthesize an answer from `documents` with `entry`.
pub async fn synthesize(
    client: &Client,
    config: &Config,
    entry: &crate::providers::Model,
    query: &str,
    settings: &SearchSettings,
    documents: &[Document],
    session_id: Option<&str>,
) -> SearchOutcome {
    if documents.is_empty() {
        return SearchOutcome {
            content: "No results found.".to_string(),
            sources: Vec::new(),
        };
    }

    let content = synthesize_text(
        client, config, entry, query, settings, documents, session_id,
    )
    .await
    .unwrap_or_else(|| fallback_answer(query, documents));
    let sources = select_sources(&content, documents);
    SearchOutcome { content, sources }
}

/// Run the synthesis completion. `None` means the caller should use the
/// deterministic fallback.
async fn synthesize_text(
    client: &Client,
    config: &Config,
    entry: &crate::providers::Model,
    query: &str,
    settings: &SearchSettings,
    documents: &[Document],
    session_id: Option<&str>,
) -> Option<String> {
    let body = build_body(entry, query, settings, documents);
    let response = crate::proxy::send_openai_request_with_session_via(
        client,
        config,
        &body,
        Some(entry),
        session_id,
    )
    .await
    .map_err(|e| {
        tracing::warn!("web search: synthesis request failed: {e}");
    })
    .ok()?;

    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        tracing::warn!(
            "web search: synthesis returned {status}: {}",
            text.chars().take(300).collect::<String>()
        );
        return None;
    }

    let value: serde_json::Value = response.json().await.ok()?;
    let content = value
        .get("choices")
        .and_then(serde_json::Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(serde_json::Value::as_str)?
        .trim()
        .to_string();
    (!content.is_empty()).then_some(content)
}

fn build_body(
    entry: &crate::providers::Model,
    query: &str,
    settings: &SearchSettings,
    documents: &[Document],
) -> openai::OpenAIRequest {
    let mut source_text = String::new();
    for (i, doc) in documents.iter().enumerate() {
        let title = if doc.title.trim().is_empty() {
            &doc.url
        } else {
            &doc.title
        };
        let entry_text = format!(
            "[{}] {}\nURL: {}\n{}\n\n",
            i + 1,
            title,
            doc.url,
            doc.snippet
        );
        if source_text.len() + entry_text.len() > settings.context.source_budget() {
            break;
        }
        source_text.push_str(&entry_text);
    }

    let mut instructions = String::from(
        "Answer the user's query using only the numbered web search results below. \
         Be concise and factual. Cite the results you use as [n], referring to their numbers. \
         If the results do not contain the answer, say so plainly instead of guessing. \
         Do not invent URLs or facts that are not in the results.",
    );
    if let Some(prompt) = &settings.search_prompt
        && !prompt.is_empty()
    {
        instructions.push(' ');
        instructions.push_str(prompt);
    }

    openai::OpenAIRequest {
        model: entry.upstream_model(),
        messages: vec![
            openai::Message {
                role: "system".to_string(),
                content: Some(openai::MessageContent::Text(instructions)),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                extra: Default::default(),
            },
            openai::Message {
                role: "user".to_string(),
                content: Some(openai::MessageContent::Text(format!(
                    "Query: {query}\n\nSearch results:\n{source_text}"
                ))),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                extra: Default::default(),
            },
        ],
        max_tokens: None,
        temperature: None,
        top_p: None,
        stop: None,
        stream: Some(false),
        tools: None,
        tool_choice: None,
        reasoning_effort: None,
        extra: json!({}),
    }
}

/// Keep documents the answer references as `[n]`; otherwise keep all of them.
fn select_sources(content: &str, documents: &[Document]) -> Vec<Source> {
    let referenced: Vec<usize> = (1..=documents.len())
        .filter(|n| content.contains(&format!("[{n}]")))
        .collect();
    let selected: Vec<&Document> = if referenced.is_empty() {
        documents.iter().collect()
    } else {
        referenced
            .into_iter()
            .filter_map(|n| documents.get(n - 1))
            .collect()
    };
    selected
        .into_iter()
        .map(|doc| Source {
            url: doc.url.clone(),
            title: (!doc.title.trim().is_empty()).then(|| doc.title.clone()),
        })
        .collect()
}

/// Deterministic answer used when synthesis is unavailable.
fn fallback_answer(query: &str, documents: &[Document]) -> String {
    let mut out = format!("Search results for: {query}\n\n");
    for (i, doc) in documents.iter().enumerate() {
        let title = if doc.title.trim().is_empty() {
            &doc.url
        } else {
            &doc.title
        };
        out.push_str(&format!("[{}] {}\n{}\n", i + 1, title, doc.url));
        if !doc.snippet.trim().is_empty() {
            out.push_str(doc.snippet.trim());
            out.push('\n');
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::settings::ContextSize;

    fn settings() -> SearchSettings {
        SearchSettings {
            context: ContextSize::Medium,
            ..SearchSettings::default()
        }
    }

    fn doc(url: &str, title: &str, snippet: &str) -> Document {
        Document {
            url: url.into(),
            title: title.into(),
            snippet: snippet.into(),
        }
    }

    #[test]
    fn body_numbers_sources_and_includes_prompt() {
        let entry = crate::providers::Model {
            name: "m".into(),
            model: Some("upstream/m".into()),
            ..Default::default()
        };
        let settings = SearchSettings {
            search_prompt: Some("prefer official sources".into()),
            ..settings()
        };
        let docs = vec![
            doc("https://a.example", "A", "alpha"),
            doc("https://b.example", "B", "beta"),
        ];
        let body = build_body(&entry, "latest rust", &settings, &docs);
        assert_eq!(body.model, "upstream/m");
        let system = match body.messages[0].content.as_ref().unwrap() {
            openai::MessageContent::Text(text) => text,
            _ => panic!("expected text"),
        };
        assert!(system.contains("prefer official sources"));
        let user = match body.messages[1].content.as_ref().unwrap() {
            openai::MessageContent::Text(text) => text,
            _ => panic!("expected text"),
        };
        assert!(user.contains("[1] A"));
        assert!(user.contains("URL: https://b.example"));
    }

    #[test]
    fn sources_follow_citation_markers() {
        let docs = vec![
            doc("https://a.example", "A", "alpha"),
            doc("https://b.example", "B", "beta"),
        ];
        assert_eq!(select_sources("answer [2]", &docs).len(), 1);
        assert_eq!(
            select_sources("answer [2]", &docs)[0].url,
            "https://b.example"
        );
        assert_eq!(select_sources("no markers", &docs).len(), 2);
        assert_eq!(select_sources("nope [9]", &docs).len(), 2);
    }

    #[test]
    fn fallback_lists_results() {
        let docs = vec![doc("https://a.example", "A", "alpha")];
        let text = fallback_answer("latest rust", &docs);
        assert!(text.contains("latest rust"));
        assert!(text.contains("[1] A"));
        assert!(text.contains("alpha"));
    }
}
