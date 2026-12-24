//! Shared byte-safe SSE framing primitives.
//!
//! Both hosts ingest upstream Server-Sent Events as raw byte chunks. Keeping
//! the boundary scanners here ensures the CLI protocol adapters and the website
//! billing tee agree on line/event splitting, CRLF handling and blank-line
//! delimiters.

/// Find the exclusive end of the next complete SSE event at or after `from`.
/// Supports both `\n\n` (LF) and `\r\n\r\n` (CRLF) blank-line separators.
pub fn find_event_end(buffer: &[u8], from: usize) -> Option<usize> {
    let bytes = &buffer[from..];
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                return Some(from + i + 2);
            }
            if i + 2 < bytes.len() && bytes[i + 1] == b'\r' && bytes[i + 2] == b'\n' {
                return Some(from + i + 3);
            }
        }
        i += 1;
    }
    None
}

/// Trim ASCII whitespace from both ends of a byte slice.
pub fn trim_ascii(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .map(|i| i + 1)
        .unwrap_or(start);
    &bytes[start..end]
}

/// Extract the joined `data:` payload of one SSE event (multiple `data:` lines
/// are joined with `\n`, matching the SSE spec). Returns `None` when the event
/// carries no non-empty data line.
pub fn extract_data_payload(event: &[u8]) -> Option<Vec<u8>> {
    let mut single: Option<Vec<u8>> = None;
    let mut multiple: Option<Vec<Vec<u8>>> = None;
    for line in event.split(|&b| b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if let Some(payload) = line.strip_prefix(b"data:") {
            let trimmed = trim_ascii(payload);
            if trimmed.is_empty() {
                continue;
            }
            if let Some(parts) = multiple.as_mut() {
                parts.push(trimmed.to_vec());
            } else if let Some(first) = single.take() {
                multiple = Some(vec![first, trimmed.to_vec()]);
            } else {
                single = Some(trimmed.to_vec());
            }
        }
    }
    match multiple {
        Some(parts) => Some(parts.join(&b'\n')),
        None => single,
    }
}

/// Call `on_line` for every complete newline-terminated line in `buffer`
/// (including its line ending), then drain those complete bytes. A trailing
/// incomplete line stays in `buffer` as raw bytes until the next chunk.
pub fn drain_complete_lines(buffer: &mut Vec<u8>, mut on_line: impl FnMut(&[u8])) {
    let mut start = 0usize;
    loop {
        let rel = buffer[start..].iter().position(|&b| b == b'\n');
        let Some(rel) = rel else { break };
        let end = start + rel + 1;
        on_line(&buffer[start..end]);
        start = end;
    }
    if start > 0 {
        buffer.drain(..start);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_lf_and_crlf_event_boundaries() {
        assert_eq!(find_event_end(b"data: a\n\n", 0), Some(9));
        assert_eq!(find_event_end(b"data: a\r\n\r\n", 0), Some(11));
        assert_eq!(find_event_end(b"data: partial\n", 0), None);
        assert_eq!(find_event_end(b"data: a\n\nnext", 9), None);
    }

    #[test]
    fn extracts_trimmed_and_multiline_data() {
        assert_eq!(
            extract_data_payload(b"data:  {\"a\":1}  \n\n"),
            Some(b"{\"a\":1}".to_vec())
        );
        assert_eq!(
            extract_data_payload(b"data: {\"a\":\r\ndata: 1}\r\n\r\n"),
            Some(b"{\"a\":\n1}".to_vec())
        );
        assert_eq!(extract_data_payload(b"event: ping\n\n"), None);
        assert_eq!(extract_data_payload(b"data:   \n\n"), None);
        assert_eq!(trim_ascii(b" \r\n hi \t"), b"hi");
    }

    #[test]
    fn drains_complete_lines_and_keeps_partial_tail() {
        let mut buffer = b"data: one\npart".to_vec();
        let mut lines = Vec::new();
        drain_complete_lines(&mut buffer, |line| lines.push(line.to_vec()));
        assert_eq!(lines, vec![b"data: one\n".to_vec()]);
        assert_eq!(buffer, b"part");
        buffer.extend_from_slice(b" two\n");
        let mut lines = Vec::new();
        drain_complete_lines(&mut buffer, |line| lines.push(line.to_vec()));
        assert_eq!(lines, vec![b"part two\n".to_vec()]);
        assert!(buffer.is_empty());
    }
}
