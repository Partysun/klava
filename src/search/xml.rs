//! Parser for the Yandex XML search response.
//!
//! The payload is the `yandexsearch` format: `response > results > grouping >
//! group > doc`, with `<error>` elements for logical failures. Titles and
//! passages contain `<hlword>` children; their text is concatenated so the
//! highlight markup does not leak into snippets.

use crate::search::Document;
use quick_xml::Reader;
use quick_xml::events::Event;

/// Element names whose full text content (including nested markup) matters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    Title,
    Url,
    Passage,
    Extended,
    Error,
}

impl Field {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "title" => Field::Title,
            "url" => Field::Url,
            "passage" => Field::Passage,
            "extended-text" => Field::Extended,
            "error" => Field::Error,
            _ => return None,
        })
    }
}

/// Parse a decoded Yandex XML response into documents. Returns a diagnostic
/// error for malformed XML and for the `<error>` element Yandex emits on
/// logical failures.
pub fn parse(xml: &[u8]) -> Result<Vec<Document>, String> {
    let mut reader = Reader::from_reader(xml);
    reader.config_mut().trim_text(false);
    reader.config_mut().check_end_names = true;

    let mut documents = Vec::new();
    let mut current: Option<Document> = None;

    struct Open {
        field: Option<Field>,
        text: String,
    }
    let mut stack: Vec<Open> = Vec::new();

    loop {
        match reader.read_event() {
            Ok(Event::Start(start)) => {
                let name = local_name(start.name().as_ref());
                let field = Field::parse(&name);
                if field == Some(Field::Error) {
                    let code = attr(&start, "code").unwrap_or_default();
                    stack.push(Open {
                        field: Some(Field::Error),
                        text: format!(" {code}"),
                    });
                    continue;
                }
                if name == "doc" {
                    current = Some(Document::default());
                }
                stack.push(Open {
                    field,
                    text: String::new(),
                });
            }
            Ok(Event::Empty(_)) => {}
            Ok(Event::Text(text)) => {
                let text = decode_text(&text);
                for open in stack.iter_mut().filter(|o| o.field.is_some()) {
                    open.text.push_str(&text);
                }
            }
            Ok(Event::CData(text)) => {
                let text = text.decode().map(|c| c.into_owned()).unwrap_or_default();
                for open in stack.iter_mut().filter(|o| o.field.is_some()) {
                    open.text.push_str(&text);
                }
            }
            Ok(Event::GeneralRef(reference)) => {
                let name = reference
                    .decode()
                    .map(|c| c.into_owned())
                    .unwrap_or_default();
                let resolved = resolve_reference(&name);
                for open in stack.iter_mut().filter(|o| o.field.is_some()) {
                    open.text.push_str(&resolved);
                }
            }
            Ok(Event::End(end)) => {
                let name = local_name(end.name().as_ref());
                let Some(open) = stack.pop() else { continue };

                if let Some(field) = open.field {
                    let value = open.text.trim().to_string();
                    match field {
                        Field::Title => {
                            if let Some(doc) = current.as_mut()
                                && doc.title.is_empty()
                            {
                                doc.title = collapse_ws(&value);
                            }
                        }
                        Field::Url => {
                            if let Some(doc) = current.as_mut() {
                                doc.url = value;
                            }
                        }
                        Field::Passage => {
                            if !value.is_empty()
                                && let Some(doc) = current.as_mut()
                                && doc.snippet.is_empty()
                            {
                                doc.snippet = collapse_ws(&value);
                            }
                        }
                        Field::Extended => {
                            if let Some(doc) = current.as_mut()
                                && doc.snippet.is_empty()
                            {
                                doc.snippet = collapse_ws(&value);
                            }
                        }
                        Field::Error => {
                            let text = value.trim_start();
                            let text = text.strip_prefix(' ').unwrap_or(text);
                            return Err(if text.is_empty() {
                                "xml error".to_string()
                            } else {
                                format!("xml error: {text}")
                            });
                        }
                    }
                }

                if name == "doc"
                    && let Some(doc) = current.take()
                    && !doc.url.is_empty()
                {
                    documents.push(doc);
                }
            }
            Ok(Event::Eof) => {
                if !stack.is_empty() {
                    return Err("xml parse: unexpected end of document".to_string());
                }
                break;
            }
            Err(e) => return Err(format!("xml parse: {e}")),
            _ => {}
        }
    }

    Ok(documents)
}

fn resolve_reference(name: &str) -> String {
    if let Some(entity) = quick_xml::escape::resolve_predefined_entity(name) {
        return entity.to_string();
    }
    let code = if let Some(hex) = name.strip_prefix("#x").or_else(|| name.strip_prefix("#X")) {
        u32::from_str_radix(hex, 16).ok()
    } else if let Some(dec) = name.strip_prefix('#') {
        dec.parse::<u32>().ok()
    } else {
        None
    };
    match code.and_then(char::from_u32) {
        Some(ch) => ch.to_string(),
        None => format!("&{name};"),
    }
}

fn attr(start: &quick_xml::events::BytesStart<'_>, name: &str) -> Option<String> {
    start
        .try_get_attribute(name)
        .ok()
        .flatten()
        .and_then(|a| a.unescape_value().ok())
        .map(|v| v.into_owned())
        .filter(|v| !v.is_empty())
}

fn decode_text(text: &quick_xml::events::BytesText<'_>) -> String {
    let decoded = text.decode().map(|c| c.into_owned()).unwrap_or_default();
    quick_xml::escape::unescape(&decoded)
        .map(|c| c.into_owned())
        .unwrap_or(decoded)
}

fn local_name(raw: &[u8]) -> String {
    let name = std::str::from_utf8(raw).unwrap_or("");
    match name.rsplit_once(':') {
        Some((_, local)) => local.to_string(),
        None => name.to_string(),
    }
}

fn collapse_ws(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOC: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<yandexsearch version="1.0">
  <response>
    <reqid>REQ-1</reqid>
    <results>
      <grouping>
        <group>
          <doc>
            <url>https://github.com/rust-lang/rust/releases</url>
            <domain>github.com</domain>
            <title><hlword>Releases</hlword> · <hlword>rust</hlword>-lang/rust</title>
            <passages><passage>Rust <hlword>releases</hlword> &amp; notes.</passage></passages>
          </doc>
        </group>
      </grouping>
    </results>
  </response>
</yandexsearch>"#;

    #[test]
    fn parses_documents_and_highlight_text() {
        let docs = parse(DOC.as_bytes()).unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].url, "https://github.com/rust-lang/rust/releases");
        assert_eq!(docs[0].title, "Releases · rust-lang/rust");
        assert_eq!(docs[0].snippet, "Rust releases & notes.");
    }

    #[test]
    fn parses_error_element() {
        let xml = br#"<yandexsearch><response><error code="15">bad query</error></response></yandexsearch>"#;
        assert_eq!(parse(xml), Err("xml error: 15bad query".to_string()));
    }

    #[test]
    fn skips_documents_without_url() {
        let xml = br#"<yandexsearch><response><results><grouping><group>
          <doc><title>No URL</title></doc>
        </group></grouping></results></response></yandexsearch>"#;
        assert!(parse(xml).unwrap().is_empty());
    }

    #[test]
    fn malformed_xml_is_an_error() {
        assert!(parse(b"<yandexsearch><response>").is_err());
    }

    #[test]
    fn resolves_numeric_references() {
        let xml = br#"<yandexsearch><response><results><grouping><group><doc>
          <url>https://a.example</url><title>A &#38; B &#x2F; C</title>
        </doc></group></grouping></results></response></yandexsearch>"#;
        let docs = parse(xml).unwrap();
        assert_eq!(docs[0].title, "A & B / C");
    }
}
