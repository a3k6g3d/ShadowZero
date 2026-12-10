//! Constrained decoding: `logit_bias`, llama.cpp-compatible GBNF grammars (`grammar`), and ordered
//! `response_format` (`json_object` / `json_schema`). Zero external crates beyond `serde_json`.

use serde_json::Value;
use shadowzero_model::tokenizer::Tokenizer;
use std::sync::Arc;

/// A `logit_bias` entry: a token id, or text whose encoded tokens receive the bias.
#[derive(Clone, Debug, PartialEq)]
pub enum BiasKey {
    Id(u32),
    Text(String),
}

/// Parses `logit_bias` as OpenAI (`{"<id>": bias}`) or llama.cpp (`[[id_or_text, bias_or_false], ...]`).
/// Biases lie in `[-100, 100]`; `<= -100` and `false` ban the token (`NEG_INFINITY`).
pub fn parse_bias(v: &Value) -> Result<Vec<(BiasKey, f32)>, String> {
    let key = |k: &Value| -> Result<BiasKey, String> {
        match k {
            Value::String(s) => Ok(s.parse::<u32>().map_or_else(|_| BiasKey::Text(s.clone()), BiasKey::Id)),
            x => x
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .map(BiasKey::Id)
                .ok_or_else(|| "logit_bias: a key must be a token id or text".to_string()),
        }
    };
    let bias = |b: &Value| -> Result<f32, String> {
        match b {
            Value::Bool(false) => Ok(f32::NEG_INFINITY),
            x => x
                .as_f64()
                .filter(|f| f.is_finite() && (-100.0..=100.0).contains(f))
                .map(|f| if f <= -100.0 { f32::NEG_INFINITY } else { f as f32 })
                .ok_or_else(|| "logit_bias: bias must be a finite number in [-100, 100] or false".to_string()),
        }
    };
    match v {
        Value::Null => Ok(Vec::new()),
        Value::Object(o) => o.iter().map(|(k, b)| Ok((key(&Value::String(k.clone()))?, bias(b)?))).collect(),
        Value::Array(a) => a
            .iter()
            .map(|e| match e.as_array().map(Vec::as_slice) {
                Some([k, b]) => Ok((key(k)?, bias(b)?)),
                _ => Err("logit_bias: an entry must be [token, bias]".to_string()),
            })
            .collect(),
        _ => Err("logit_bias must be an object or array".to_string()),
    }
}

/// Grammar for any JSON object (`response_format` `{"type": "json_object"}`).
pub const JSON_GBNF: &str = r#"
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws

object ::=
  "{" ws (
            string ":" ws value
    ("," ws string ":" ws value)*
  )? "}" ws

array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? "]" ws

string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4})
  )* "\"" ws

number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws

ws ::= | " " | "\n" [ \t]{0,20}
"#;

const JSON_RULES: &str = r#"
value   ::= object | array | string | number | ("true" | "false" | "null") ws
object  ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
array   ::= "[" ws ( value ("," ws value)* )? "]" ws
string  ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}) )* "\"" ws
number  ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws
integer ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ws
boolean ::= ("true" | "false") ws
null    ::= "null" ws
ws      ::= | " " | "\n" [ \t]{0,20}
"#;

/// Order-preserving JSON AST so `json_schema` `properties` keep their declared order instead of
/// `serde_json::Value`'s sorted `BTreeMap`.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Map(Vec<(String, Json)>),
    List(Vec<Json>),
    Leaf(Value),
}

static NULL_JSON: Json = Json::Leaf(Value::Null);

impl Json {
    /// Parses JSON from source text while preserving object key declaration order.
    pub fn parse_ordered(src: &str) -> Result<Json, String> {
        let mut p = JsonReader { s: src.as_bytes(), i: 0 };
        p.ws();
        let v = p.value(0)?;
        p.ws();
        if p.i != p.s.len() {
            return Err(format!("trailing bytes in JSON at byte {}", p.i));
        }
        Ok(v)
    }

    pub fn get(&self, k: &str) -> &Json {
        match self {
            Json::Map(m) => m.iter().rev().find(|(n, _)| n == k).map_or(&NULL_JSON, |(_, v)| v),
            _ => &NULL_JSON,
        }
    }

    fn str(&self) -> Option<&str> {
        if let Json::Leaf(Value::String(s)) = self { Some(s) } else { None }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Leaf(Value::Null))
    }

    fn opt(&self) -> Option<&Json> {
        (!self.is_null()).then_some(self)
    }

    fn text(&self) -> String {
        match self {
            Json::Leaf(v) => v.to_string(),
            Json::List(l) => format!("[{}]", l.iter().map(Json::text).collect::<Vec<_>>().join(",")),
            Json::Map(m) => format!(
                "{{{}}}",
                m.iter()
                    .map(|(k, v)| format!("{}:{}", Value::from(k.as_str()), v.text()))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        }
    }

    fn pointer(&self, p: &str) -> Option<&Json> {
        if p.is_empty() {
            return Some(self);
        }
        p.strip_prefix('/')?.split('/').try_fold(self, |j, t| {
            let t = t.replace("~1", "/").replace("~0", "~");
            match j {
                Json::Map(_) => j.opt().map(|j| j.get(&t)).and_then(Json::opt),
                Json::List(l) => t.parse::<usize>().ok().and_then(|i| l.get(i)),
                Json::Leaf(_) => None,
            }
        })
    }
}

struct JsonReader<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> JsonReader<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > 128 {
            return Err("JSON nesting exceeds 128 levels".into());
        }
        self.ws();
        let b = self.peek().ok_or_else(|| "unexpected end of JSON".to_string())?;
        match b {
            b'{' => {
                self.i += 1;
                self.ws();
                let mut pairs = Vec::new();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(Json::Map(pairs));
                }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.ws();
                    if self.peek() != Some(b':') {
                        return Err(format!("expected ':' at byte {}", self.i));
                    }
                    self.i += 1;
                    let v = self.value(depth + 1)?;
                    pairs.push((k, v));
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Map(pairs));
                        }
                        _ => return Err(format!("expected ',' or '}}' at byte {}", self.i)),
                    }
                }
            }
            b'[' => {
                self.i += 1;
                self.ws();
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(Json::List(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::List(items));
                        }
                        _ => return Err(format!("expected ',' or ']' at byte {}", self.i)),
                    }
                }
            }
            b'"' => Ok(Json::Leaf(Value::String(self.string()?))),
            _ => {
                let start = self.i;
                while self.i < self.s.len() {
                    let c = self.s[self.i];
                    if c.is_ascii_whitespace() || matches!(c, b',' | b'}' | b']') {
                        break;
                    }
                    self.i += 1;
                }
                let raw = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| "invalid UTF-8".to_string())?;
                let v: Value = serde_json::from_str(raw).map_err(|e| format!("invalid JSON literal {raw:?}: {e}"))?;
                Ok(Json::Leaf(v))
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at byte {}", self.i));
        }
        let start = self.i;
        self.i += 1;
        while self.i < self.s.len() {
            match self.s[self.i] {
                b'\\' => self.i += 2,
                b'"' => {
                    self.i += 1;
                    let raw = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| "invalid UTF-8 string".to_string())?;
                    return serde_json::from_str(raw).map_err(|e| format!("bad JSON string: {e}"));
                }
                _ => self.i += 1,
            }
        }
        Err("unterminated JSON string".into())
    }
}

/// Parses `response_format` (Chat Completions) or `text.format` (Responses) into an optional `Grammar`.
pub fn response_format(v: &Json) -> Result<Option<Grammar>, String> {
    let schema = match v.get("type").str() {
        _ if v.is_null() => return Ok(None),
        Some("text") => return Ok(None),
        Some("json_object") if v.get("schema").is_null() => return Grammar::parse(JSON_GBNF).map(Some),
        Some("json_object") => v.get("schema"),
        Some("json_schema") => v.get("json_schema").get("schema").opt().unwrap_or(v.get("schema")),
        _ => return Err("response_format.type must be text, json_object or json_schema".into()),
    };
    if !matches!(schema, Json::Map(_) | Json::Leaf(Value::Bool(_))) {
        return Err("response_format: the schema must be an object".into());
    }
    let mut g = Schema { root: schema, rules: Vec::new(), refs: Vec::new(), size: 0, depth: 0 };
    let root = g.rule(schema)?;
    let mut src = format!("root ::= {root}\n");
    for (i, r) in g.rules.iter().enumerate() {
        src.push_str(&format!("s{i} ::= {r}\n"));
    }
    Grammar::parse(&(src + JSON_RULES)).map(Some)
}

struct Schema<'a> {
    root: &'a Json,
    rules: Vec<String>,
    refs: Vec<(*const Json, usize)>,
    size: usize,
    depth: usize,
}

impl<'a> Schema<'a> {
    fn add(&mut self, body: String) -> Result<String, String> {
        self.grow(body.len())?;
        self.rules.push(body);
        Ok(format!("s{}", self.rules.len() - 1))
    }

    fn grow(&mut self, n: usize) -> Result<(), String> {
        self.size += n;
        if self.size > MAX_CHARS {
            return Err(format!("response_format: the schema's grammar is longer than {MAX_CHARS} characters"));
        }
        Ok(())
    }

    fn lit(v: &Json) -> String {
        let mut o = String::from("\"");
        for c in v.text().chars() {
            match c {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                c => o.push(c),
            }
        }
        o + "\" ws"
    }

    fn rule(&mut self, s: &'a Json) -> Result<String, String> {
        if self.depth >= 32 {
            return Err("response_format: the schema nests deeper than 32".into());
        }
        self.depth += 1;
        let r = self.rule_in(s);
        self.depth -= 1;
        let r = r?;
        self.grow(r.len())?;
        Ok(r)
    }

    fn rule_in(&mut self, s: &'a Json) -> Result<String, String> {
        if !matches!(s, Json::Map(_)) {
            if matches!(s, Json::Leaf(Value::Bool(false))) {
                return Err("response_format: a false schema takes no value".into());
            }
            return Ok("value".into());
        }
        if let Some(r) = s.get("$ref").str() {
            let path = r
                .strip_prefix('#')
                .ok_or_else(|| format!("response_format: only local $refs work, not {r}"))?;
            let target = self
                .root
                .pointer(path)
                .ok_or_else(|| format!("response_format: $ref {r} is not in the schema"))?;
            if let Some(&(_, i)) = self.refs.iter().find(|(n, _)| std::ptr::eq(*n, target)) {
                return Ok(format!("s{i}"));
            }
            let i = self.rules.len();
            self.rules.push(String::new());
            self.refs.push((target, i));
            self.rules[i] = self.rule(target)?;
            return Ok(format!("s{i}"));
        }
        if let Some(c) = s.get("const").opt() {
            return Ok(Self::lit(c));
        }
        if let Some(e) = s.get("enum").opt() {
            let Json::List(e) = e else {
                return Err("response_format: enum must be a non-empty array".into());
            };
            if e.is_empty() {
                return Err("response_format: enum must be a non-empty array".into());
            }
            return Ok(format!("({})", e.iter().map(Self::lit).collect::<Vec<_>>().join(" | ")));
        }
        for k in ["anyOf", "oneOf"] {
            if let Some(a) = s.get(k).opt() {
                let Json::List(a) = a else {
                    return Err(format!("response_format: {k} must be a non-empty array"));
                };
                if a.is_empty() {
                    return Err(format!("response_format: {k} must be a non-empty array"));
                }
                let alts = a.iter().map(|x| self.rule(x)).collect::<Result<Vec<_>, _>>()?;
                return Ok(format!("({})", alts.join(" | ")));
            }
        }
        if let Json::List(a) = s.get("allOf") {
            if a.len() != 1 {
                return Err("response_format: allOf works only with one schema".into());
            }
            return self.rule(&a[0]);
        }
        let types: Vec<&str> = match s.get("type") {
            Json::Leaf(Value::Null) => {
                return Ok(if !s.get("properties").is_null() {
                    self.object(s)?
                } else if !s.get("items").is_null() || !s.get("prefixItems").is_null() {
                    self.array(s)?
                } else {
                    "value".into()
                });
            }
            Json::Leaf(Value::String(t)) => vec![t],
            Json::List(a) => a
                .iter()
                .map(|t| t.str().ok_or_else(|| "response_format: type must be a string".to_string()))
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err("response_format: type must be a string or an array".into()),
        };
        let alts = types
            .iter()
            .map(|&t| {
                Ok(match t {
                    "object" => self.object(s)?,
                    "array" => self.array(s)?,
                    "string" | "number" | "integer" | "boolean" | "null" => t.into(),
                    other => return Err(format!("response_format: unknown type {other}")),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(if alts.len() == 1 {
            alts.into_iter().next().unwrap()
        } else {
            format!("({})", alts.join(" | "))
        })
    }

    fn object(&mut self, s: &'a Json) -> Result<String, String> {
        let Json::Map(props) = s.get("properties") else {
            return Ok("object".into());
        };
        if props.is_empty() {
            return Ok("object".into());
        }
        let req: Vec<&str> = match s.get("required") {
            Json::List(r) => r.iter().filter_map(Json::str).collect(),
            _ => Vec::new(),
        };
        let mut kv = Vec::with_capacity(props.len());
        for (k, v) in props {
            let val = self.rule(v)?;
            kv.push((req.contains(&k.as_str()), format!("{} \":\" ws {val}", Self::lit(&Json::Leaf(k.as_str().into())))));
        }
        let mut rests = vec![String::new(); kv.len() + 1];
        for i in (0..kv.len()).rev() {
            let (r, x) = &kv[i];
            let tail = if rests[i + 1].is_empty() {
                String::new()
            } else {
                format!(" {}", rests[i + 1])
            };
            rests[i] = self.add(if *r {
                format!("\",\" ws {x}{tail}")
            } else {
                format!("(\",\" ws {x})?{tail}")
            })?;
        }
        let mut first = Vec::new();
        for (i, (r, x)) in kv.iter().enumerate() {
            first.push(format!("{x} {}", rests[i + 1]));
            if *r {
                break;
            }
        }
        let empty = if kv.iter().any(|(r, _)| *r) { "" } else { " | " };
        self.add(format!("\"{{\" ws ({}{empty}) \"}}\" ws", first.join(" | ")))
    }

    fn array(&mut self, s: &'a Json) -> Result<String, String> {
        if let Json::List(prefix) = s.get("prefixItems") {
            if !prefix.is_empty() {
                let mut parts = Vec::with_capacity(prefix.len());
                for item in prefix {
                    parts.push(self.rule(item)?);
                }
                let joined = parts.join(" \",\" ws ");
                return self.add(format!("\"[\" ws {joined} \"]\" ws"));
            }
        }
        let item = match s.get("items").opt() {
            Some(i) => self.rule(i)?,
            None => "value".into(),
        };
        self.add(format!("\"[\" ws ({item} (\",\" ws {item})*)? \"]\" ws"))
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Elem {
    Chars(bool, Vec<(u32, u32)>),
    Rule(usize),
}

type Frame = (usize, usize, usize);
type Stack = Vec<Frame>;
type FeedOut = (Vec<Stack>, Vec<u8>);

/// Compiled llama.cpp GBNF grammar.
#[derive(Debug, Clone)]
pub struct Grammar {
    rules: Vec<Vec<Vec<Elem>>>,
    root: usize,
}

const MAX_CHARS: usize = 64 << 10;
const MAX_NEST: usize = 64;
const MAX_ELEMS: usize = 64 << 10;
const STEPS: usize = 200_000;
const MASK_STEPS: usize = 20_000_000;
const CHECK_STEPS: usize = 200_000;
const MAX_STACKS: usize = 1024;

struct Parser {
    c: Vec<char>,
    i: usize,
    names: Vec<String>,
    rules: Vec<Option<Vec<Vec<Elem>>>>,
    nest: usize,
    elems: usize,
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.c.get(self.i).copied()
    }

    fn at(&self, s: &str) -> bool {
        s.chars().enumerate().all(|(k, ch)| self.c.get(self.i + k) == Some(&ch))
    }

    fn ws(&mut self, lines: bool) {
        while let Some(ch) = self.peek() {
            match ch {
                ' ' | '\t' => self.i += 1,
                '\r' | '\n' if lines => self.i += 1,
                '#' => {
                    while self.peek().is_some_and(|c| c != '\n') {
                        self.i += 1;
                    }
                }
                _ => break,
            }
        }
    }

    fn name(&mut self) -> Result<String, String> {
        let s = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
            self.i += 1;
        }
        if self.i == s {
            return Err(format!("grammar: a rule name was expected at character {s}"));
        }
        Ok(self.c[s..self.i].iter().collect())
    }

    fn id(&mut self, name: &str) -> usize {
        self.names.iter().position(|n| n == name).unwrap_or_else(|| {
            self.names.push(name.into());
            self.rules.push(None);
            self.names.len() - 1
        })
    }

    fn grow(&mut self, n: usize) -> Result<(), String> {
        self.elems = self.elems.saturating_add(n);
        if self.elems > MAX_ELEMS {
            return Err(format!("grammar: more than {MAX_ELEMS} elements once repetitions are written out"));
        }
        Ok(())
    }

    fn new_rule(&mut self, alts: Vec<Vec<Elem>>) -> usize {
        self.names.push(String::new());
        self.rules.push(Some(alts));
        self.rules.len() - 1
    }

    fn hex(&mut self, n: usize) -> Result<u32, String> {
        let end = self.i.saturating_add(n);
        let slice = self.c.get(self.i..end).ok_or_else(|| "grammar: a short escape".to_string())?;
        let s: String = slice.iter().collect();
        self.i = end;
        u32::from_str_radix(&s, 16).map_err(|_| "grammar: a bad hex escape".to_string())
    }

    fn chr(&mut self) -> Result<u32, String> {
        let ch = self.peek().ok_or_else(|| "grammar: unexpected end".to_string())?;
        self.i += 1;
        if ch != '\\' {
            return Ok(ch as u32);
        }
        let e = self.peek().ok_or_else(|| "grammar: unexpected end".to_string())?;
        self.i += 1;
        Ok(match e {
            'x' => self.hex(2)?,
            'u' => self.hex(4)?,
            'U' => self.hex(8)?,
            'n' => 10,
            'r' => 13,
            't' => 9,
            c => c as u32,
        })
    }

    fn alts(&mut self, nested: bool) -> Result<Vec<Vec<Elem>>, String> {
        let mut out = vec![self.seq(nested)?];
        while self.peek() == Some('|') {
            self.i += 1;
            self.ws(true);
            out.push(self.seq(nested)?);
        }
        Ok(out)
    }

    fn seq(&mut self, nested: bool) -> Result<Vec<Elem>, String> {
        let (mut out, mut last) = (Vec::new(), 0);
        while let Some(ch) = self.peek() {
            let start = out.len();
            match ch {
                '"' => {
                    self.i += 1;
                    while let Some(p) = self.peek() {
                        if p == '"' {
                            break;
                        }
                        let c = self.chr()?;
                        out.push(Elem::Chars(false, vec![(c, c)]));
                    }
                    if self.peek() != Some('"') {
                        return Err("grammar: unterminated string literal".into());
                    }
                    self.i += 1;
                }
                '[' => {
                    self.i += 1;
                    let neg = self.peek() == Some('^');
                    if neg {
                        self.i += 1;
                    }
                    let mut r = Vec::new();
                    while let Some(p) = self.peek() {
                        if p == ']' {
                            break;
                        }
                        let lo = self.chr()?;
                        let hi = if self.peek() == Some('-') && self.c.get(self.i + 1) != Some(&']') {
                            self.i += 1;
                            self.chr()?
                        } else {
                            lo
                        };
                        r.push((lo, hi));
                    }
                    if self.peek() != Some(']') {
                        return Err("grammar: unterminated character class".into());
                    }
                    self.i += 1;
                    out.push(Elem::Chars(neg, r));
                }
                '.' => {
                    self.i += 1;
                    out.push(Elem::Chars(true, Vec::new()));
                }
                '(' => {
                    self.i += 1;
                    self.ws(true);
                    self.nest += 1;
                    if self.nest > MAX_NEST {
                        return Err(format!("grammar: groups nested more than {MAX_NEST} deep"));
                    }
                    let alts = self.alts(true)?;
                    self.nest -= 1;
                    if self.peek() != Some(')') {
                        return Err(format!("grammar: ')' expected at character {}", self.i));
                    }
                    self.i += 1;
                    out.push(Elem::Rule(self.new_rule(alts)));
                }
                '*' | '+' | '?' | '{' => {
                    if last >= out.len() {
                        return Err(format!("grammar: '{ch}' with nothing before it at character {}", self.i));
                    }
                    self.i += 1;
                    let (min, max) = match ch {
                        '*' => (0, None),
                        '+' => (1, None),
                        '?' => (0, Some(1)),
                        _ => {
                            let num = |p: &mut Parser| {
                                p.ws(false);
                                let s = p.i;
                                while p.peek().is_some_and(|c| c.is_ascii_digit()) {
                                    p.i += 1;
                                }
                                p.c[s..p.i].iter().collect::<String>().parse::<usize>().ok()
                            };
                            let min = num(self).ok_or_else(|| "grammar: a number expected after '{'".to_string())?;
                            self.ws(false);
                            let max = if self.peek() == Some(',') {
                                self.i += 1;
                                num(self)
                            } else {
                                Some(min)
                            };
                            self.ws(false);
                            if self.peek() != Some('}') || max.is_some_and(|m| m < min) {
                                return Err(format!("grammar: a bad {{m,n}} at character {}", self.i));
                            }
                            self.i += 1;
                            (min, max)
                        }
                    };
                    let body = out.split_off(last);
                    self.repeat(&mut out, body, min, max)?;
                    self.ws(nested);
                    continue;
                }
                c if c.is_ascii_alphanumeric() || c == '-' || c == '_' => {
                    let save = self.i;
                    let n = self.name()?;
                    self.ws(false);
                    if self.at("::=") {
                        self.i = save;
                        break;
                    }
                    let id = self.id(&n);
                    out.push(Elem::Rule(id));
                }
                _ => break,
            }
            last = start;
            self.ws(nested);
        }
        Ok(out)
    }

    fn repeat(&mut self, out: &mut Vec<Elem>, body: Vec<Elem>, min: usize, max: Option<usize>) -> Result<(), String> {
        self.grow((body.len() + 1).saturating_mul(max.unwrap_or(min).max(1)))?;
        for _ in 0..min {
            out.extend(body.iter().cloned());
        }
        match max {
            None => {
                let r = self.new_rule(Vec::new());
                let mut a = body;
                a.push(Elem::Rule(r));
                self.rules[r] = Some(vec![a, Vec::new()]);
                out.push(Elem::Rule(r));
            }
            Some(max) => {
                let mut inner: Option<usize> = None;
                for _ in min..max {
                    let mut a = body.clone();
                    a.extend(inner.map(Elem::Rule));
                    inner = Some(self.new_rule(vec![a, Vec::new()]));
                }
                out.extend(inner.map(Elem::Rule));
            }
        }
        Ok(())
    }
}

impl Grammar {
    pub fn parse(src: &str) -> Result<Grammar, String> {
        if src.chars().count() > MAX_CHARS {
            return Err(format!("grammar: longer than {MAX_CHARS} characters"));
        }
        let mut p = Parser { c: src.chars().collect(), i: 0, names: Vec::new(), rules: Vec::new(), nest: 0, elems: 0 };
        p.ws(true);
        while p.i < p.c.len() {
            let name = p.name()?;
            p.ws(false);
            if !p.at("::=") {
                return Err(format!("grammar: '::=' expected after {name}"));
            }
            p.i += 3;
            p.ws(true);
            let id = p.id(&name);
            let alts = p.alts(false)?;
            if p.rules[id].is_some() {
                return Err(format!("grammar: rule {name} is defined twice"));
            }
            p.rules[id] = Some(alts);
            p.ws(true);
            if !(p.i == p.c.len() || p.peek().is_some_and(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')) {
                return Err(format!("grammar: unexpected {:?} at character {}", p.peek().unwrap_or(' '), p.i));
            }
        }
        let root = p
            .names
            .iter()
            .position(|n| n == "root")
            .ok_or_else(|| "grammar: no root rule".to_string())?;
        let rules = p
            .rules
            .into_iter()
            .zip(&p.names)
            .map(|(r, n)| r.ok_or_else(|| format!("grammar: rule {n} is used but not defined")))
            .collect::<Result<Vec<_>, _>>()?;
        if rules.iter().flatten().map(Vec::len).sum::<usize>() > MAX_ELEMS {
            return Err(format!("grammar: more than {MAX_ELEMS} elements"));
        }
        let g = Grammar { rules, root };
        let mut steps = CHECK_STEPS;
        for (r, alts) in g.rules.iter().enumerate() {
            for a in 0..alts.len() {
                g.expand(vec![(r, a, 0)], 0, &mut steps, &mut Vec::new());
            }
        }
        if steps == 0 {
            return Err("grammar: expansion exceeds step limit (left recursion or combinatorial blowup)".into());
        }
        Ok(g)
    }

    fn start(&self) -> Vec<Vec<(usize, usize, usize)>> {
        let (mut out, mut steps) = (Vec::new(), CHECK_STEPS);
        for alt in 0..self.rules[self.root].len() {
            self.expand(vec![(self.root, alt, 0)], 0, &mut steps, &mut out);
        }
        out
    }

    fn expand(&self, mut st: Vec<(usize, usize, usize)>, depth: usize, steps: &mut usize, out: &mut Vec<Vec<(usize, usize, usize)>>) {
        if depth > 200 || *steps <= st.len() {
            *steps = 0;
            return;
        }
        if out.len() >= MAX_STACKS {
            return;
        }
        *steps -= 1 + st.len();
        loop {
            let Some(&(r, a, e)) = st.last() else {
                out.push(st);
                return;
            };
            match self.rules[r][a].get(e) {
                None => {
                    st.pop();
                }
                Some(Elem::Chars(..)) => {
                    out.push(st);
                    return;
                }
                Some(&Elem::Rule(k)) => {
                    st.last_mut().unwrap().2 += 1;
                    while let Some(&(r, a, e)) = st.last() {
                        if e == self.rules[r][a].len() {
                            st.pop();
                        } else {
                            break;
                        }
                    }
                    for alt in 0..self.rules[k].len() {
                        let mut s = st.clone();
                        s.push((k, alt, 0));
                        self.expand(s, depth + 1, steps, out);
                    }
                    return;
                }
            }
        }
    }

    fn advance(&self, stacks: &[Vec<(usize, usize, usize)>], c: u32, steps: &mut usize) -> Vec<Vec<(usize, usize, usize)>> {
        let mut out = Vec::new();
        for st in stacks {
            let Some(&(r, a, e)) = st.last() else { continue };
            if let Elem::Chars(neg, rs) = &self.rules[r][a][e] {
                if *neg != rs.iter().any(|&(lo, hi)| (lo..=hi).contains(&c)) {
                    let mut s = st.clone();
                    s.last_mut().unwrap().2 += 1;
                    self.expand(s, 0, steps, &mut out);
                }
            }
        }
        if out.len() > 1 {
            out.sort_unstable();
            out.dedup();
        }
        out.truncate(MAX_STACKS);
        out
    }

    fn may(&self, stacks: &[Vec<(usize, usize, usize)>], lo: u32, hi: u32) -> bool {
        stacks.iter().any(|st| {
            st.last().is_some_and(|&(r, a, e)| match &self.rules[r][a][e] {
                Elem::Chars(false, rs) => rs.iter().any(|&(l, h)| l <= hi && h >= lo),
                Elem::Chars(true, rs) => !rs.iter().any(|&(l, h)| l <= lo && h >= hi),
                Elem::Rule(_) => false,
            })
        })
    }

    fn feed(&self, stacks: &[Stack], part: &[u8], bytes: &[u8], steps: &mut usize) -> Option<FeedOut> {
        let buf: std::borrow::Cow<[u8]> = if part.is_empty() {
            bytes.into()
        } else {
            [part, bytes].concat().into()
        };
        let mut cur = std::borrow::Cow::Borrowed(stacks);
        let mut i = 0;
        while i < buf.len() {
            let b = buf[i];
            let n = match b {
                0..0x80 => 1,
                0xc2..0xe0 => 2,
                0xe0..0xf0 => 3,
                0xf0..0xf5 => 4,
                _ => return None,
            };
            let have = (buf.len() - i).min(n);
            let mut c = if n == 1 { b as u32 } else { (b & (0x7f >> n)) as u32 };
            for &x in &buf[i + 1..i + have] {
                if x & 0xc0 != 0x80 {
                    return None;
                }
                c = (c << 6) | (x & 0x3f) as u32;
            }
            let least = [0, 0, 0x80, 0x800, 0x10000][n];
            if have < n {
                let k = 6 * (n - have) as u32;
                let (lo, hi) = ((c << k).max(least), ((c << k) | ((1 << k) - 1)).min(0x10ffff));
                return (lo <= hi && self.may(&cur, lo, hi)).then(|| (cur.into_owned(), buf[i..].to_vec()));
            }
            if c < least || c > 0x10ffff || (0xd800..0xe000).contains(&c) {
                return None;
            }
            cur = self.advance(&cur, c, steps).into();
            if cur.is_empty() {
                return None;
            }
            i += n;
        }
        Some((cur.into_owned(), Vec::new()))
    }
}

/// Precomputed per-token decoded bytes and EOG token ids, cached once per loaded model.
#[derive(Clone, Debug)]
pub struct TokenBytes {
    pub bytes: Vec<Vec<u8>>,
    pub eog: Vec<u32>,
}

impl TokenBytes {
    pub fn from_tokenizer(tok: &Tokenizer) -> Self {
        let mut bytes = Vec::with_capacity(tok.tokens.len());
        for (id, _) in tok.tokens.iter().enumerate() {
            // Control/special tokens (token_type 3/4) cannot emit raw text under a grammar.
            if matches!(tok.token_type.get(id), Some(3) | Some(4)) {
                bytes.push(Vec::new());
            } else {
                bytes.push(tok.decode_bytes(&[id as u32]));
            }
        }
        Self { bytes, eog: tok.eog.clone() }
    }
}

#[derive(Clone)]
struct Matcher {
    g: Arc<Grammar>,
    stacks: Vec<Vec<(usize, usize, usize)>>,
    part: Vec<u8>,
    tok_bytes: Arc<TokenBytes>,
    /// 256-bit allowed next-byte mask (`allowed_first[b >> 6] >> (b & 63) & 1`) for O(1) vocab rejection.
    allowed_first: [u64; 4],
}

impl Matcher {
    fn recompute_first_mask(&mut self) {
        let mut mask = [0u64; 4];
        let mut steps = STEPS;
        for b in 0..=255u8 {
            if self.g.feed(&self.stacks, &self.part, &[b], &mut steps).is_some() {
                mask[(b >> 6) as usize] |= 1u64 << (b & 63);
            }
        }
        self.allowed_first = mask;
    }
}

/// Active per-request `logit_bias` and/or GBNF `Grammar` state.
#[derive(Clone)]
pub struct Constraint {
    bias: Vec<(u32, f32)>,
    gram: Option<Matcher>,
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Constraint({} biases, grammar: {})", self.bias.len(), self.gram.is_some())
    }
}

impl Constraint {
    pub fn new(
        bias: &[(BiasKey, f32)],
        grammar: Option<Arc<Grammar>>,
        tok: &Tokenizer,
        tok_bytes: Arc<TokenBytes>,
    ) -> Result<Option<Constraint>, String> {
        if bias.is_empty() && grammar.is_none() {
            return Ok(None);
        }
        let mut resolved = Vec::new();
        for (k, v) in bias {
            match k {
                BiasKey::Id(id) => {
                    if (*id as usize) >= tok.tokens.len() {
                        return Err(format!("logit_bias: {id} is not a token id"));
                    }
                    resolved.push((*id, *v));
                }
                BiasKey::Text(s) => {
                    for id in tok.encode(s, false) {
                        resolved.push((id, *v));
                    }
                }
            }
        }
        let gram = grammar.map(|g| {
            let stacks = g.start();
            let mut m = Matcher { g, stacks, part: Vec::new(), tok_bytes, allowed_first: [0; 4] };
            m.recompute_first_mask();
            m
        });
        Ok(Some(Constraint { bias: resolved, gram }))
    }

    pub fn has_grammar(&self) -> bool {
        self.gram.is_some()
    }

    pub fn allows(&self, t: u32) -> bool {
        self.allows_in(t, &mut STEPS.clone())
    }

    fn allows_in(&self, t: u32, steps: &mut usize) -> bool {
        let Some(m) = &self.gram else {
            return true;
        };
        if m.tok_bytes.eog.contains(&t) {
            return m.part.is_empty() && m.stacks.iter().any(Vec::is_empty);
        }
        let b = m.tok_bytes.bytes.get(t as usize).map_or(&[][..], Vec::as_slice);
        let Some(&b0) = b.first() else {
            return false;
        };
        if (m.allowed_first[(b0 >> 6) as usize] >> (b0 & 63)) & 1 == 0 {
            return false;
        }
        if b.len() == 1 && b0 < 0x80 && m.part.is_empty() {
            return true;
        }
        m.g.feed(&m.stacks, &m.part, b, steps).is_some()
    }

    /// Applies `logit_bias` and grammar masking into `logits`. If grammar would mask out every token
    /// (budget exhaustion / invalid state), restores bias-only logits rather than emitting all `-inf`.
    pub fn mask(&self, logits: &mut [f32]) {
        for &(t, b) in &self.bias {
            if let Some(x) = logits.get_mut(t as usize) {
                *x = if b == f32::NEG_INFINITY { f32::NEG_INFINITY } else { *x + b };
            }
        }
        let Some(m) = &self.gram else {
            return;
        };
        let mut any_kept = false;
        let eog_ok = m.part.is_empty() && m.stacks.iter().any(Vec::is_empty);
        let mut steps = MASK_STEPS;
        let first = m.allowed_first;
        // Fast check without modifying original until confirmed at least one token survives.
        let mut keep_flags = vec![false; logits.len()];
        for (t, (x, keep)) in logits.iter().zip(keep_flags.iter_mut()).enumerate() {
            if *x == f32::NEG_INFINITY {
                continue;
            }
            let tid = t as u32;
            if m.tok_bytes.eog.contains(&tid) {
                if eog_ok {
                    *keep = true;
                    any_kept = true;
                }
                continue;
            }
            let b = m.tok_bytes.bytes.get(t).map_or(&[][..], Vec::as_slice);
            let Some(&b0) = b.first() else { continue };
            if (first[(b0 >> 6) as usize] >> (b0 & 63)) & 1 == 0 {
                continue;
            }
            if b.len() == 1 && b0 < 0x80 && m.part.is_empty() {
                *keep = true;
                any_kept = true;
                continue;
            }
            let mut mine = steps.min(STEPS);
            let left = steps - mine;
            let ok = m.g.feed(&m.stacks, &m.part, b, &mut mine).is_some();
            steps = left + mine;
            if ok {
                *keep = true;
                any_kept = true;
            }
        }
        if any_kept {
            for (x, &keep) in logits.iter_mut().zip(&keep_flags) {
                if !keep {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
    }

    pub fn accept(&mut self, t: u32) {
        let Some(m) = &mut self.gram else {
            return;
        };
        if m.tok_bytes.eog.contains(&t) {
            return;
        }
        let b = m.tok_bytes.bytes.get(t as usize).map_or(&[][..], Vec::as_slice);
        (m.stacks, m.part) = m.g.feed(&m.stacks, &m.part, b, &mut STEPS.clone()).unwrap_or_default();
        m.recompute_first_mask();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accepts_full(g: &Grammar, s: &str) -> bool {
        let st = g.start();
        match g.feed(&st, &[], s.as_bytes(), &mut STEPS.clone()) {
            Some((st, part)) => part.is_empty() && st.iter().any(Vec::is_empty),
            None => false,
        }
    }

    #[test]
    fn json_gbnf_accepts_valid_and_rejects_malformed() {
        let g = Grammar::parse(JSON_GBNF).unwrap();
        assert!(accepts_full(&g, r#"{"a": 1, "b": [true, null, "ok"]}"#));
        assert!(!accepts_full(&g, r#"{"a": 1,}"#));
        assert!(!accepts_full(&g, r#"[1, 2, 3]"#));
        assert!(!accepts_full(&g, "not json"));
    }

    #[test]
    fn response_format_schema_orders_keys_and_handles_refs() {
        let raw = r##"{
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "$defs": { "tag": { "enum": ["a", "b"] } },
                    "type": "object",
                    "required": ["zeta", "alpha"],
                    "properties": {
                        "zeta": { "type": "integer" },
                        "opt": { "type": "boolean" },
                        "alpha": { "type": "array", "items": { "$ref": "#/$defs/tag" } }
                    }
                }
            }
        }"##;
        let j = Json::parse_ordered(raw).unwrap();
        let g = response_format(&j).unwrap().unwrap();
        assert!(accepts_full(&g, r#"{"zeta": 42, "opt": true, "alpha": ["a", "b"]}"#));
        assert!(accepts_full(&g, r#"{"zeta": 7, "alpha": []}"#));
        // Property declaration order must be preserved (zeta before alpha)
        assert!(!accepts_full(&g, r#"{"alpha": [], "zeta": 7}"#));
        assert!(!accepts_full(&g, r#"{"zeta": 7, "alpha": ["c"]}"#));
    }

    #[test]
    fn parse_bias_handles_openai_and_array_forms() {
        let v: Value = serde_json::from_str(r#"{"10": 2.5, "foo": -100}"#).unwrap();
        let b = parse_bias(&v).unwrap();
        assert!(b.contains(&(BiasKey::Id(10), 2.5)));
        assert!(b.contains(&(BiasKey::Text("foo".into()), f32::NEG_INFINITY)));

        let arr: Value = serde_json::from_str(r#"[[5, false], ["bar", 1.0]]"#).unwrap();
        let b2 = parse_bias(&arr).unwrap();
        assert_eq!(b2, vec![(BiasKey::Id(5), f32::NEG_INFINITY), (BiasKey::Text("bar".into()), 1.0)]);

        let bad: Value = serde_json::from_str(r#"{"1": 200}"#).unwrap();
        assert!(parse_bias(&bad).is_err());
    }

    #[test]
    fn first_byte_mask_matches_bruteforce_and_handles_utf8_split() {
        let g = Arc::new(Grammar::parse(r#"root ::= "y" "e" "s" | "café" | "no""#).unwrap());
        let tb = Arc::new(TokenBytes {
            bytes: vec![
                vec![],                // 0: eog
                b"y".to_vec(),         // 1
                b"es".to_vec(),        // 2
                b"n".to_vec(),         // 3
                b"x".to_vec(),         // 4
                b"caf".to_vec(),       // 5
                vec![0xc3],            // 6: first byte of UTF-8 'é' (U+00E9 = C3 A9)
                vec![0xa9],            // 7: second byte of 'é'
                b"o".to_vec(),         // 8
            ],
            eog: vec![0],
        });
        let dummy_tok = Tokenizer::new(vec!["".into(); 9], vec![1; 9], &[], None, Some(0));
        let mut c = Constraint::new(&[(BiasKey::Id(3), -2.0)], Some(g), &dummy_tok, tb).unwrap().unwrap();
        let mut l = vec![1.0f32; 9];
        c.mask(&mut l);
        assert_eq!(l[0], f32::NEG_INFINITY, "eog disallowed before completion");
        assert_eq!(l[1], 1.0, "'y' allowed");
        assert_eq!(l[2], f32::NEG_INFINITY, "'es' invalid at start");
        assert_eq!(l[3], -1.0, "'n' allowed with -2 bias");
        assert_eq!(l[4], f32::NEG_INFINITY, "'x' invalid");
        assert_eq!(l[5], 1.0, "'caf' allowed");

        c.accept(5); // "caf"
        let mut l2 = vec![1.0f32; 9];
        c.mask(&mut l2);
        assert_eq!(l2[6], 1.0, "leading byte 0xc3 allowed");
        assert_eq!(l2[7], f32::NEG_INFINITY, "continuation byte 0xa9 invalid yet");

        c.accept(6); // 0xc3
        let mut l3 = vec![1.0f32; 9];
        c.mask(&mut l3);
        assert_eq!(l3[7], 1.0, "continuation byte 0xa9 completes café");
        assert_eq!(l3[0], f32::NEG_INFINITY, "eog disallowed mid UTF-8 char");

        c.accept(7); // 0xa9 -> complete
        let mut l4 = vec![1.0f32; 9];
        c.mask(&mut l4);
        assert_eq!(l4[0], 1.0, "eog allowed once grammar completes");
        assert_eq!(l4[1], f32::NEG_INFINITY);
    }
}
