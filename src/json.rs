//! Minimal flat JSON parser and string encoder shared across cache, worker, and report modules.

use std::collections::BTreeMap;
use std::fmt::Write as _;

pub(crate) struct FlatJsonParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> FlatJsonParser<'a> {
    pub(crate) fn new(src: &'a str) -> Self {
        let src = src.strip_prefix('\u{feff}').unwrap_or(src);
        Self { src, pos: 0 }
    }

    pub(crate) fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    pub(crate) fn skip_ws(&mut self) {
        let trimmed = self.rest().trim_start_matches([' ', '\t', '\r', '\n']);
        self.pos = self.src.len() - trimmed.len();
    }

    pub(crate) fn peek(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    pub(crate) fn bump_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    pub(crate) fn parse_string(&mut self) -> Option<String> {
        if self.bump_byte()? != b'"' {
            return None;
        }
        let mut out = String::new();
        let mut chars = self.rest().char_indices();
        while let Some((idx, ch)) = chars.next() {
            match ch {
                '"' => {
                    self.pos += idx + 1;
                    return Some(out);
                }
                '\\' => {
                    let (_, esc) = chars.next()?;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{0008}'),
                        'f' => out.push('\u{000C}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let code = parse_hex_u16(&mut chars)?;
                            let decoded = if (0xD800..=0xDBFF).contains(&code) {
                                // High surrogate must be followed immediately by a low surrogate.
                                let (_, backslash) = chars.next()?;
                                let (_, u_char) = chars.next()?;
                                if backslash != '\\' || u_char != 'u' {
                                    return None;
                                }
                                let low = parse_hex_u16(&mut chars)?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return None;
                                }
                                let combined = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                char::from_u32(combined)?
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return None;
                            } else {
                                char::from_u32(u32::from(code))?
                            };
                            out.push(decoded);
                        }
                        _ => return None,
                    }
                }
                c if (c as u32) < 0x20 => return None,
                c => out.push(c),
            }
        }
        None
    }

    pub(crate) fn parse_number_token(&mut self) -> &'a str {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n') {
                break;
            }
            self.pos += 1;
        }
        &self.src[start..self.pos]
    }

    pub(crate) fn parse_string_array(&mut self) -> Option<Vec<String>> {
        let mut items = Vec::new();
        self.skip_ws();
        if self.bump_byte() != Some(b'[') {
            return None;
        }
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.bump_byte();
            return Some(items);
        }
        loop {
            self.skip_ws();
            items.push(self.parse_string()?);
            self.skip_ws();
            match self.bump_byte() {
                Some(b',') => continue,
                Some(b']') => return Some(items),
                _ => return None,
            }
        }
    }

    pub(crate) fn parse_f64_map(&mut self) -> Option<BTreeMap<String, f64>> {
        self.parse_f64_map_impl(true)
    }

    /// Parse a flat `{ "key": number, ... }` object.
    ///
    /// In strict mode any malformed input returns `None`; in lenient mode parsing
    /// stops at the first error and returns the entries collected so far.
    fn parse_f64_map_impl(&mut self, strict: bool) -> Option<BTreeMap<String, f64>> {
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.bump_byte() != Some(b'{') {
            return if strict { None } else { Some(map) };
        }
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b'}') => {
                    self.bump_byte();
                    return Some(map);
                }
                Some(b'"') => {}
                _ => return if strict { None } else { Some(map) },
            }
            let Some(key) = self.parse_string() else {
                return if strict { None } else { Some(map) };
            };
            self.skip_ws();
            if self.bump_byte() != Some(b':') {
                return if strict { None } else { Some(map) };
            }
            self.skip_ws();
            let val_str = self.parse_number_token();
            if let Ok(secs) = val_str.parse::<f64>() {
                if secs.is_finite() && secs >= 0.0 {
                    map.insert(key, secs);
                }
            }
            self.skip_ws();
            match self.bump_byte() {
                Some(b',') => continue,
                Some(b'}') => return Some(map),
                _ => return if strict { None } else { Some(map) },
            }
        }
    }
}

fn parse_hex_u16(chars: &mut std::str::CharIndices<'_>) -> Option<u16> {
    let mut code: u16 = 0;
    for _ in 0..4 {
        let (_, h) = chars.next()?;
        let digit = h.to_digit(16)? as u16;
        code = (code << 4) | digit;
    }
    Some(code)
}

pub(crate) fn parse_flat_json_map(content: &str) -> BTreeMap<String, f64> {
    FlatJsonParser::new(content)
        .parse_f64_map_impl(false)
        .unwrap_or_default()
}

pub(crate) fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str(r#"\""#),
            '\\' => out.push_str(r"\\"),
            '\n' => out.push_str(r"\n"),
            '\r' => out.push_str(r"\r"),
            '\t' => out.push_str(r"\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_flat_json_map_should_roundtrip_entries() {
        let json = "{\n  \"tests/test_a.py\": 1.2500,\n  \"tests/test_b.py\": 0.4000\n}\n";
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 2);
        assert!((parsed["tests/test_a.py"] - 1.25).abs() < 1e-6);
        assert!((parsed["tests/test_b.py"] - 0.40).abs() < 1e-6);
    }

    #[test]
    fn parse_flat_json_map_should_parse_single_line_json() {
        let json = r#"{"tests/test_a.py": 0.1, "tests/test_b.py":2.5,"tests/test_c.py": 0}"#;
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 3);
        assert!((parsed["tests/test_a.py"] - 0.1).abs() < 1e-6);
        assert!((parsed["tests/test_b.py"] - 2.5).abs() < 1e-6);
        assert!((parsed["tests/test_c.py"] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn parse_flat_json_map_should_handle_whitespace_around_colon() {
        let json = "  { \n \"tests/test_a.py\" \t : \n 1.5 , \"tests/test_b.py\"  :  0.25 } ";
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 2);
        assert!((parsed["tests/test_a.py"] - 1.5).abs() < 1e-6);
        assert!((parsed["tests/test_b.py"] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn parse_flat_json_map_should_handle_escaped_quotes_and_backslashes_in_keys() {
        let json = r#"{"a\":b": 1.25, "dir\\path\\": 3.5, "tests/test_caf\u00e9.py": 0.75}"#;
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 3);
        assert!((parsed[r#"a":b"#] - 1.25).abs() < 1e-6);
        assert!((parsed[r"dir\path\"] - 3.5).abs() < 1e-6);
        assert!((parsed["tests/test_café.py"] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn parse_flat_json_map_should_decode_utf16_surrogate_pairs_and_literal_unicode() {
        let json = r#"{"tests/test_\uD83D\uDE00.py": 1.25, "tests/test_🚀.py": 0.5, "tests/test_\uD800\uDC00_\uDBFF\uDFFF.py": 2.0}"#;
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 3);
        assert!((parsed["tests/test_😀.py"] - 1.25).abs() < 1e-6);
        assert!((parsed["tests/test_🚀.py"] - 0.5).abs() < 1e-6);
        assert!((parsed["tests/test_\u{10000}_\u{10FFFF}.py"] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn parse_flat_json_map_should_reject_lone_surrogates() {
        let lone_high = r#"{"bad_\uD83D.py": 1.0, "after.py": 2.0}"#;
        assert!(parse_flat_json_map(lone_high).is_empty());

        let high_then_non_low = r#"{"bad_\uD83D\u0041.py": 1.0}"#;
        assert!(parse_flat_json_map(high_then_non_low).is_empty());

        let lone_low = r#"{"bad_\uDE00.py": 1.0}"#;
        assert!(parse_flat_json_map(lone_low).is_empty());
    }

    #[test]
    fn parse_flat_json_map_should_skip_negative_and_non_numeric_values() {
        let json = r#"{"good.py": 1.0, "neg.py": -2.0, "bad.py": null, "also_good.py": 0.5}"#;
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 2);
        assert!((parsed["good.py"] - 1.0).abs() < 1e-6);
        assert!((parsed["also_good.py"] - 0.5).abs() < 1e-6);
    }
}
