//! CommandCode's first-party web search (Exa-backed).
//!
//! The route is callable with the same API key as CommandCode chat and is
//! implemented in the shared `klava-wire` crate; this wrapper maps its hits to
//! the CLI's Document shape and applies the local domain filter.

use crate::search::settings::SearchSettings;
use crate::search::{Document, filter_documents};
use klava_wire::search::commandcode::{SearchHit, search as wire_search};

/// Run one CommandCode web search.
pub async fn search(
    client: &reqwest::Client,
    url: &str,
    key: &str,
    query: &str,
    settings: &SearchSettings,
) -> Result<Vec<Document>, String> {
    let hits = wire_search(
        client,
        url,
        key,
        query,
        settings.max_results as usize,
        &settings.include_domains,
        &settings.exclude_domains,
    )
    .await?;
    Ok(filter_documents(
        to_documents(hits),
        &settings.include_domains,
        &settings.exclude_domains,
    ))
}

fn to_documents(hits: Vec<SearchHit>) -> Vec<Document> {
    hits.into_iter()
        .map(
            |SearchHit {
                 title,
                 url,
                 snippet,
             }| Document {
                title,
                url,
                snippet,
            },
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use klava_wire::search::commandcode::parse_results;
    use serde_json::json;

    #[test]
    fn maps_shared_hits_to_documents_and_applies_local_filters() {
        let value = json!({
            "query": "q",
            "results": [
                {"title": "A", "url": "https://a.example/x", "snippet": "alpha"},
                {"title": "no url", "snippet": "ignored"},
                {"url": "https://b.example"},
            ]
        });
        let docs = to_documents(parse_results(&value));
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].title, "A");
        assert_eq!(docs[0].domain(), "a.example");
        assert_eq!(docs[0].snippet, "alpha");
        assert_eq!(docs[1].title, "https://b.example");
        assert_eq!(docs[1].snippet, "");

        let filtered = filter_documents(docs, &["a.example".to_string()], &[]);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].title, "A");
    }
}
