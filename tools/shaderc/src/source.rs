use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub line: usize,
    pub column: usize,
    pub message: String,
}

impl Diagnostic {
    pub fn new(line: usize, column: usize, message: impl Into<String>) -> Self {
        Self { line, column, message: message.into() }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.line, self.column, self.message)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderKind {
    Post,
    Spatial,
    Material,
    MaterialLayer,
    MaterialLayerBlend,
}

impl ShaderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Post => "post",
            Self::Spatial => "spatial",
            Self::Material => "material",
            Self::MaterialLayer => "material_layer",
            Self::MaterialLayerBlend => "material_layer_blend",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniformType {
    Float,
    Int,
    Uint,
    Bool,
    Vec2,
    Vec3,
    Vec4,
    Mat3,
    Mat4,
    Sampler2D,
    SamplerCube,
}

impl UniformType {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "float" | "float1" => Some(Self::Float),
            "int" => Some(Self::Int),
            "uint" => Some(Self::Uint),
            "bool" => Some(Self::Bool),
            "vec2" | "float2" => Some(Self::Vec2),
            "vec3" | "float3" => Some(Self::Vec3),
            "vec4" | "float4" => Some(Self::Vec4),
            "mat3" | "float3x3" => Some(Self::Mat3),
            "mat4" | "float4x4" => Some(Self::Mat4),
            "sampler2D" | "Texture2D" => Some(Self::Sampler2D),
            "samplerCube" => Some(Self::SamplerCube),
            _ => None,
        }
    }

    pub fn slang_name(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Int => "int",
            Self::Uint => "uint",
            Self::Bool => "bool",
            Self::Vec2 => "float2",
            Self::Vec3 => "float3",
            Self::Vec4 => "float4",
            Self::Mat3 => "float3x3",
            Self::Mat4 => "float4x4",
            Self::Sampler2D => "sampler2D",
            Self::SamplerCube => "samplerCube",
        }
    }

    pub fn is_sampler(self) -> bool {
        matches!(self, Self::Sampler2D | Self::SamplerCube)
    }

    pub fn components(self) -> u32 {
        match self {
            Self::Float | Self::Int | Self::Uint | Self::Bool => 1,
            Self::Vec2 => 2,
            Self::Vec3 => 3,
            Self::Vec4 => 4,
            Self::Mat3 => 9,
            Self::Mat4 => 16,
            Self::Sampler2D | Self::SamplerCube => 0,
        }
    }

    pub fn byte_size(self) -> u32 {
        match self {
            Self::Mat3 => 48,
            Self::Mat4 => 64,
            other => other.components() * 4,
        }
    }

    pub fn json_name(self) -> &'static str {
        self.slang_name()
    }
}

#[derive(Clone, Debug)]
pub struct UniformDecl {
    pub name: String,
    pub ty: UniformType,
    pub hint: Option<String>,
    pub default_expr: Option<String>,
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Debug)]
pub struct FeatureDecl {
    pub name: String,
    pub default: bool,
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Debug)]
pub struct HookDecl {
    pub name: String,
    pub params: Vec<String>,
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Debug)]
pub struct LayerRef {
    pub name: String,
    pub layer: String,
    pub blend: Option<String>,
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Debug)]
pub struct BaseRef {
    pub path: String,
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Debug)]
pub struct FeatureOverride {
    pub name: String,
    pub value: bool,
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Debug)]
pub struct ParsedShader {
    pub name: String,
    pub kind: Option<ShaderKind>,
    pub render_modes: Vec<String>,
    pub uniforms: Vec<UniformDecl>,
    pub features: Vec<FeatureDecl>,
    pub layers: Vec<LayerRef>,
    pub base: Option<BaseRef>,
    pub feature_overrides: Vec<FeatureOverride>,
    pub hooks: Vec<HookDecl>,
    pub body: String,
}

#[derive(Clone, Debug)]
struct Tok {
    text: String,
    line: usize,
    column: usize,
    start: usize,
    end: usize,
}

fn is_ident(text: &str) -> bool {
    let mut chars = text.chars();
    match chars.next() {
        Some(c) if c == '_' || c.is_ascii_alphabetic() => {}
        _ => return false,
    }
    chars.all(|c| c == '_' || c.is_ascii_alphanumeric())
}

fn lex(src: &str) -> Result<Vec<Tok>, Diagnostic> {
    let bytes = src.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            col += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
                col += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start_line = line;
            let start_col = col;
            i += 2;
            col += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    col += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 1;
                }
                i += 1;
            }
            if !closed {
                return Err(Diagnostic::new(start_line, start_col, "unterminated block comment"));
            }
            continue;
        }
        if b == b'"' || b == b'\'' {
            let quote = b;
            let start = i;
            let start_line = line;
            let start_col = col;
            i += 1;
            col += 1;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    col += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    col += 1;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 1;
                }
                i += 1;
            }
            if !closed {
                return Err(Diagnostic::new(start_line, start_col, "unterminated string literal"));
            }
            let text = src[start..i].to_string();
            toks.push(Tok { text, line: start_line, column: start_col, start, end: i });
            continue;
        }
        if b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
                col += 1;
            }
            continue;
        }
        let start = i;
        let start_col = col;
        let start_line = line;
        if b.is_ascii_alphanumeric() || b == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
                col += 1;
            }
        } else {
            i += 1;
            col += 1;
        }
        let text = src[start..i].to_string();
        toks.push(Tok { text, line: start_line, column: start_col, start, end: i });
    }
    Ok(toks)
}

fn skip_balanced(toks: &[Tok], open: usize, open_text: &str, close_text: &str, line: usize, col: usize)
    -> Result<(usize, usize), Diagnostic> {
    let mut depth = 0usize;
    for (idx, tok) in toks.iter().enumerate().skip(open) {
        if tok.text == open_text {
            depth += 1;
        } else if tok.text == close_text {
            depth -= 1;
            if depth == 0 {
                return Ok((idx, idx + 1));
            }
        }
    }
    Err(Diagnostic::new(line, col, format!("unclosed '{open_text}'")))
}

fn find_statement_end(toks: &[Tok], start: usize) -> Result<usize, Diagnostic> {
    let mut paren = 0i32;
    let mut bracket = 0i32;
    for (idx, tok) in toks.iter().enumerate().skip(start) {
        match tok.text.as_str() {
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            ";" if paren == 0 && bracket == 0 => return Ok(idx),
            "{" if paren == 0 && bracket == 0 => {
                return Err(Diagnostic::new(tok.line, tok.column, "expected ';' before '{'"));
            }
            _ => {}
        }
    }
    let tok = toks.get(start).ok_or_else(|| Diagnostic::new(1, 1, "unexpected end of file"))?;
    Err(Diagnostic::new(tok.line, tok.column, "missing ';'"))
}

fn join_tokens(toks: &[Tok], src: &str, from: usize, to: usize) -> String {
    if from >= to || from >= toks.len() {
        return String::new();
    }
    let end = to.min(toks.len());
    let a = toks.get(from).map(|t| t.start).unwrap_or(0);
    let b = toks.get(end - 1).map(|t| t.end).unwrap_or(a);
    src[a..b].trim().to_string()
}

fn split_params(toks: &[Tok], src: &str) -> Vec<String> {
    if toks.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut begin = 0usize;
    for (idx, tok) in toks.iter().enumerate() {
        match tok.text.as_str() {
            "(" | "[" | "<" => depth += 1,
            ")" | "]" | ">" => depth -= 1,
            "," if depth == 0 => {
                out.push(join_tokens(toks, src, begin, idx));
                begin = idx + 1;
            }
            _ => {}
        }
    }
    out.push(join_tokens(toks, src, begin, toks.len()));
    out
}

fn parse_bool_expr(toks: &[Tok], src: &str) -> Option<bool> {
    let text = join_tokens(toks, src, 0, toks.len());
    match text.as_str() {
        "true" | "1" => Some(true),
        "false" | "0" => Some(false),
        _ => None,
    }
}

fn is_string_tok(text: &str) -> bool {
    text.len() >= 2 && (text.starts_with('"') || text.starts_with('\'')) && text.ends_with(text.chars().next().unwrap())
}

fn unquote_string(text: &str) -> Result<String, Diagnostic> {
    if text.len() < 2 {
        return Err(Diagnostic::new(1, 1, "invalid string literal"));
    }
    let quote = text.chars().next().unwrap();
    if quote != '"' && quote != '\'' {
        return Err(Diagnostic::new(1, 1, "invalid string literal"));
    }
    let inner = &text[1..text.len() - 1];
    let mut out = String::new();
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(next) = chars.next() {
                out.push(match next {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    '\\' => '\\',
                    '"' => '"',
                    '\'' => '\'',
                    other => other,
                });
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

fn parse_path_decl(decl: &[Tok], src: &str, start: usize) -> Result<Option<(String, usize)>, Diagnostic> {
    let Some(tok) = decl.get(start) else { return Ok(None); };
    if is_string_tok(&tok.text) {
        return Ok(Some((unquote_string(&tok.text)?, start + 1)));
    }
    let mut end = start;
    while end < decl.len() && decl[end].text != "blend" {
        end += 1;
    }
    if end == start {
        return Ok(None);
    }
    let text = join_tokens(decl, src, start, end);
    if text.is_empty() || text.contains(char::is_whitespace) {
        return Err(Diagnostic::new(tok.line, tok.column, "expected a shader path"));
    }
    Ok(Some((text, end)))
}

fn validate_hooks(shader: &ParsedShader) -> Result<(), Diagnostic> {
    let kind = shader.kind.ok_or_else(|| Diagnostic::new(1, 1, "missing 'shader_type' declaration"))?;
    for hook in &shader.hooks {
        let (expected_params, expected_types): (usize, &[&str]) = match hook.name.as_str() {
            "post_process" => (2, &["vec4", "Screen"]),
            "vertex" => (1, &["Vertex"]),
            "surface" => (2, &["Surface", "Fragment"]),
            "alpha" => (2, &["Alpha", "Fragment"]),
            "layer" => (2, &["Layer", "Fragment"]),
            "blend" => (3, &["Surface", "Surface", "Fragment"]),
            _ => continue,
        };
        let allowed = match kind {
            ShaderKind::Post => hook.name == "post_process",
            ShaderKind::Spatial => matches!(hook.name.as_str(), "vertex" | "surface" | "alpha"),
            ShaderKind::Material => matches!(hook.name.as_str(), "vertex" | "surface" | "alpha"),
            ShaderKind::MaterialLayer => hook.name == "layer",
            ShaderKind::MaterialLayerBlend => hook.name == "blend",
        };
        if !allowed {
            return Err(Diagnostic::new(hook.line, hook.column,
                format!("'{}' is not valid in a '{}' shader", hook.name, kind.as_str())));
        }
        if hook.params.len() != expected_params {
            return Err(Diagnostic::new(hook.line, hook.column,
                format!("{}() expects {} parameter(s), found {}", hook.name, expected_params, hook.params.len())));
        }
        for (idx, (param, expected)) in hook.params.iter().zip(expected_types).enumerate() {
            let has_type = param.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|w| w == *expected);
            if !has_type {
                return Err(Diagnostic::new(hook.line, hook.column,
                    format!("{}() expects parameter {} to be '{}' (got '{}')", hook.name, idx + 1, expected, param)));
            }
            if idx == 0 {
                if !param.split_whitespace().any(|w| w == "inout") {
                    return Err(Diagnostic::new(hook.line, hook.column,
                        format!("{}() parameter {} must be 'inout'", hook.name, idx + 1)));
                }
            }
        }
    }
    match kind {
        ShaderKind::Post => {
            if !shader.hooks.iter().any(|h| h.name == "post_process") {
                return Err(Diagnostic::new(1, 1, "post shader must define post_process(inout vec4 color, in Screen s)"));
            }
        }
        ShaderKind::Spatial => {
            if shader.hooks.is_empty() {
                return Err(Diagnostic::new(1, 1,
                    "spatial shader must define vertex(...), surface(...) and/or alpha(...)"));
            }
        }
        ShaderKind::Material => {
            if shader.layers.is_empty() && shader.base.is_none() {
                return Err(Diagnostic::new(1, 1,
                    "material shader must declare at least one layer or base"));
            }
        }
        ShaderKind::MaterialLayer => {
            if !shader.hooks.iter().any(|h| h.name == "layer") {
                return Err(Diagnostic::new(1, 1,
                    "material layer shader must define layer(inout Layer l, in Fragment f)"));
            }
        }
        ShaderKind::MaterialLayerBlend => {
            if !shader.hooks.iter().any(|h| h.name == "blend") {
                return Err(Diagnostic::new(1, 1,
                    "material layer blend shader must define blend(inout Surface s, in Surface layer, in Fragment f)"));
            }
        }
    }
    Ok(())
}

fn blank_ranges(src: &str, ranges: &[(usize, usize)]) -> String {
    let mut bytes = src.as_bytes().to_vec();
    let len = bytes.len();
    for &(start, end) in ranges {
        let from = start.min(len);
        let to = end.min(len);
        for b in bytes.iter_mut().take(to).skip(from) {
            if *b != b'\n' && *b != b'\r' {
                *b = b' ';
            }
        }
    }
    String::from_utf8(bytes).unwrap_or_default()
}

pub fn parse(name: &str, source: &str) -> Result<ParsedShader, Diagnostic> {
    let toks = lex(source)?;
    let mut shader = ParsedShader {
        name: name.to_string(),
        kind: None,
        render_modes: Vec::new(),
        uniforms: Vec::new(),
        features: Vec::new(),
        layers: Vec::new(),
        base: None,
        feature_overrides: Vec::new(),
        hooks: Vec::new(),
        body: String::new(),
    };
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < toks.len() {
        let tok = &toks[i];
        if tok.text == "shader_type" {
            let semi = find_statement_end(&toks, i + 1)?;
            let body = &toks[i + 1..semi];
            if body.len() != 1 || !is_ident(&body[0].text) {
                return Err(Diagnostic::new(tok.line, tok.column,
                    "expected 'shader_type post;', 'shader_type spatial;' or 'shader_type material;'"));
            }
            if shader.kind.is_some() {
                return Err(Diagnostic::new(tok.line, tok.column, "duplicate shader_type declaration"));
            }
            shader.kind = match body[0].text.as_str() {
                "post" => Some(ShaderKind::Post),
                "spatial" => Some(ShaderKind::Spatial),
                "material" => Some(ShaderKind::Material),
                "material_layer" => Some(ShaderKind::MaterialLayer),
                "material_layer_blend" => Some(ShaderKind::MaterialLayerBlend),
                other => return Err(Diagnostic::new(body[0].line, body[0].column,
                    format!("unsupported shader_type '{}' (expected post, spatial, material, material_layer or material_layer_blend)", other))),
            };
            ranges.push((tok.start, toks[semi].end));
            i = semi + 1;
            continue;
        }
        if tok.text == "render_mode" {
            let semi = find_statement_end(&toks, i + 1)?;
            for t in &toks[i + 1..semi] {
                if is_ident(&t.text) {
                    shader.render_modes.push(t.text.clone());
                }
            }
            ranges.push((tok.start, toks[semi].end));
            i = semi + 1;
            continue;
        }
        if tok.text == "base" && (i == 0 || !is_ident(&toks[i - 1].text)) {
            let semi = find_statement_end(&toks, i + 1)?;
            let decl = &toks[i + 1..semi];
            let Some((path, next)) = parse_path_decl(decl, source, 0)? else {
                return Err(Diagnostic::new(tok.line, tok.column, "expected 'base \"<file>\";'"));
            };
            if next != decl.len() {
                return Err(Diagnostic::new(decl[next].line, decl[next].column,
                    "expected 'base \"<file>\";'"));
            }
            if shader.base.is_some() {
                return Err(Diagnostic::new(tok.line, tok.column, "duplicate base declaration"));
            }
            shader.base = Some(BaseRef { path, line: tok.line, column: tok.column });
            ranges.push((tok.start, toks[semi].end));
            i = semi + 1;
            continue;
        }
        if tok.text == "layer" && (i == 0 || !is_ident(&toks[i - 1].text)) {
            let semi = find_statement_end(&toks, i + 1)?;
            let decl = &toks[i + 1..semi];
            if decl.is_empty() || !is_ident(&decl[0].text) {
                return Err(Diagnostic::new(tok.line, tok.column,
                    "expected 'layer <name> \"<file>\" [blend \"<file>\"];'"));
            }
            let Some((layer, next)) = parse_path_decl(decl, source, 1)? else {
                return Err(Diagnostic::new(tok.line, tok.column, "expected a layer shader path"));
            };
            let mut idx = next;
            let mut blend = None;
            if idx < decl.len() && decl[idx].text == "blend" {
                let Some((path, after)) = parse_path_decl(decl, source, idx + 1)? else {
                    return Err(Diagnostic::new(decl[idx].line, decl[idx].column, "expected a blend shader path"));
                };
                blend = Some(path);
                idx = after;
            }
            if idx != decl.len() {
                return Err(Diagnostic::new(decl[idx].line, decl[idx].column,
                    "expected 'layer <name> \"<file>\" [blend \"<file>\"];'"));
            }
            let layer_ref = LayerRef {
                name: decl[0].text.clone(),
                layer,
                blend,
                line: decl[0].line,
                column: decl[0].column,
            };
            if shader.layers.iter().any(|l| l.name == layer_ref.name) {
                return Err(Diagnostic::new(layer_ref.line, layer_ref.column,
                    format!("duplicate layer '{}'", layer_ref.name)));
            }
            shader.layers.push(layer_ref);
            ranges.push((tok.start, toks[semi].end));
            i = semi + 1;
            continue;
        }
        if tok.text == "uniform" {
            let semi = find_statement_end(&toks, i + 1)?;
            let decl = &toks[i + 1..semi];
            if decl.len() < 2 || !is_ident(&decl[0].text) || !is_ident(&decl[1].text) {
                return Err(Diagnostic::new(tok.line, tok.column,
                    "expected 'uniform <type> <name> [: hint] [= default];'"));
            }
            let ty = UniformType::parse(&decl[0].text).ok_or_else(|| {
                Diagnostic::new(decl[0].line, decl[0].column,
                    format!("unsupported uniform type '{}'", decl[0].text))
            })?;
            let eq = decl.iter().position(|t| t.text == "=");
            let colon = decl.iter().position(|t| t.text == ":");
            let head_end = colon.or(eq).unwrap_or(decl.len());
            if head_end != 2 {
                return Err(Diagnostic::new(decl[0].line, decl[0].column,
                    "uniform declaration must be 'uniform <type> <name>;'"));
            }
            let hint = colon.and_then(|c| {
                if c + 1 >= eq.unwrap_or(decl.len()) {
                    None
                } else {
                    Some(join_tokens(decl, source, c + 1, eq.unwrap_or(decl.len())))
                }
            });
            let default_expr = eq.map(|e| join_tokens(decl, source, e + 1, decl.len()));
            let uniform = UniformDecl {
                name: decl[1].text.clone(),
                ty,
                hint,
                default_expr,
                line: decl[1].line,
                column: decl[1].column,
            };
            if shader.uniforms.iter().any(|u| u.name == uniform.name) {
                return Err(Diagnostic::new(uniform.line, uniform.column,
                    format!("duplicate uniform '{}'", uniform.name)));
            }
            shader.uniforms.push(uniform);
            ranges.push((tok.start, toks[semi].end));
            i = semi + 1;
            continue;
        }
        if tok.text == "feature_override" {
            let semi = find_statement_end(&toks, i + 1)?;
            let decl = &toks[i + 1..semi];
            if decl.is_empty() {
                return Err(Diagnostic::new(tok.line, tok.column,
                    "expected 'feature_override <name> = true|false;'"));
            }
            let eq = decl.iter().position(|t| t.text == "=");
            let name_end = eq.unwrap_or(decl.len());
            let name = join_tokens(decl, source, 0, name_end);
            let valid_name = !name.is_empty()
                && name.split('.').all(|part| is_ident(part));
            if !valid_name {
                return Err(Diagnostic::new(tok.line, tok.column,
                    "expected 'feature_override <name> = true|false;'"));
            }
            let value = if let Some(e) = eq {
                parse_bool_expr(&decl[e + 1..], source).ok_or_else(|| {
                    Diagnostic::new(tok.line, tok.column,
                        "feature_override value must be true or false")
                })?
            } else {
                true
            };
            let override_decl = FeatureOverride {
                name,
                value,
                line: tok.line,
                column: tok.column,
            };
            if shader.feature_overrides.iter().any(|o| o.name == override_decl.name) {
                return Err(Diagnostic::new(tok.line, tok.column,
                    format!("duplicate feature_override '{}'", override_decl.name)));
            }
            shader.feature_overrides.push(override_decl);
            ranges.push((tok.start, toks[semi].end));
            i = semi + 1;
            continue;
        }
        if tok.text == "feature" {
            let semi = find_statement_end(&toks, i + 1)?;
            let decl = &toks[i + 1..semi];
            if decl.is_empty() || !is_ident(&decl[0].text) {
                return Err(Diagnostic::new(tok.line, tok.column, "expected 'feature <name>;'"));
            }
            let eq = decl.iter().position(|t| t.text == "=");
            let default = if let Some(e) = eq {
                parse_bool_expr(&decl[e + 1..], source).ok_or_else(|| {
                    Diagnostic::new(decl[0].line, decl[0].column, "feature default must be true or false")
                })?
            } else {
                false
            };
            let feature = FeatureDecl {
                name: decl[0].text.clone(),
                default,
                line: decl[0].line,
                column: decl[0].column,
            };
            if shader.features.iter().any(|f| f.name == feature.name) {
                return Err(Diagnostic::new(feature.line, feature.column,
                    format!("duplicate feature '{}'", feature.name)));
            }
            if shader.uniforms.iter().any(|u| u.name == feature.name) {
                return Err(Diagnostic::new(feature.line, feature.column,
                    format!("feature '{}' conflicts with a uniform of the same name", feature.name)));
            }
            shader.features.push(feature);
            ranges.push((tok.start, toks[semi].end));
            i = semi + 1;
            continue;
        }
        if tok.text == "{" {
            let (_, next) = skip_balanced(&toks, i, "{", "}", tok.line, tok.column)?;
            i = next;
            continue;
        }
        if is_ident(&tok.text) && i + 1 < toks.len() && toks[i + 1].text == "(" {
            let close = {
                let mut depth = 0i32;
                let mut found = None;
                for (idx, t) in toks.iter().enumerate().skip(i + 1) {
                    if t.text == "(" {
                        depth += 1;
                    } else if t.text == ")" {
                        depth -= 1;
                        if depth == 0 {
                            found = Some(idx);
                            break;
                        }
                    }
                }
                found.ok_or_else(|| Diagnostic::new(tok.line, tok.column, "unclosed '('"))?
            };
            if close + 1 < toks.len() && toks[close + 1].text == "{" {
                if matches!(tok.text.as_str(), "post_process" | "vertex" | "surface" | "alpha" | "layer" | "blend") {
                    shader.hooks.push(HookDecl {
                        name: tok.text.clone(),
                        params: split_params(&toks[i + 2..close], source),
                        line: tok.line,
                        column: tok.column,
                    });
                }
                let (_, next) = skip_balanced(&toks, close + 1, "{", "}", tok.line, tok.column)?;
                i = next;
            } else {
                i = close + 1;
            }
            continue;
        }
        i += 1;
    }
    shader.body = blank_ranges(source, &ranges);
    validate_hooks(&shader)?;
    for hook in &shader.hooks {
        if !matches!(hook.name.as_str(), "post_process" | "vertex" | "surface" | "alpha" | "layer" | "blend") {
            return Err(Diagnostic::new(hook.line, hook.column, format!("unknown hook '{}'", hook.name)));
        }
    }
    if !shader.layers.is_empty() && shader.kind != Some(ShaderKind::Material) {
        let layer = &shader.layers[0];
        return Err(Diagnostic::new(layer.line, layer.column,
            "'layer' is only valid in a 'material' shader"));
    }
    if let Some(base) = &shader.base {
        if shader.kind != Some(ShaderKind::Material) {
            return Err(Diagnostic::new(base.line, base.column,
                "'base' is only valid in a 'material' shader"));
        }
    }
    Ok(shader)
}

pub fn parse_number_list(expr: &str) -> Vec<f32> {
    let bytes = expr.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            continue;
        }
        let start = i;
        if bytes[i] == b'-' || bytes[i] == b'+' {
            i += 1;
        }
        if i >= bytes.len() || (!bytes[i].is_ascii_digit() && bytes[i] != b'.') {
            i = start + 1;
            continue;
        }
        let digits_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let mut has_digits = i > digits_start;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
                has_digits = true;
            }
        }
        if has_digits && i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            let save = i;
            i += 1;
            if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
                i += 1;
            }
            let exp_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == exp_start {
                i = save;
            }
        }
        if has_digits {
            if let Ok(v) = expr[start..i].parse::<f32>() {
                out.push(v);
                continue;
            }
        }
        i = start + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_post_metadata_and_hook() {
        let src = r#"
// leading comment
shader_type post;
uniform float strength = 0.5; // live param
feature rainbow = true;
void post_process(inout vec4 color, in Screen s) {
    color.rgb = mix(color.rgb, color.rgb * 2.0, strength);
}
"#;
        let shader = parse("test.slang", src).unwrap();
        assert_eq!(shader.kind, Some(ShaderKind::Post));
        assert_eq!(shader.uniforms.len(), 1);
        assert_eq!(shader.uniforms[0].name, "strength");
        assert_eq!(shader.features[0].default, true);
        assert_eq!(shader.hooks.len(), 1);
        assert!(shader.body.contains("post_process"));
        assert!(!shader.body.contains("shader_type"));
        assert_eq!(parse_number_list("0.5"), vec![0.5]);
    }

    #[test]
    fn parses_vector_defaults() {
        assert_eq!(parse_number_list("vec3(1.0, -0.5, 2e-2)"), vec![1.0, -0.5, 0.02]);
        assert_eq!(parse_number_list("vec2(0.5, 0.5)"), vec![0.5, 0.5]);
    }

    #[test]
    fn rejects_wrong_hook_signature() {
        let src = "shader_type spatial;\nvoid vertex(float3 x) {}\n";
        let err = parse("bad.slang", src).unwrap_err();
        assert!(err.to_string().contains("expects"));
    }

    #[test]
    fn rejects_missing_shader_type() {
        let src = "void post_process(inout vec4 c, in Screen s) {}\n";
        let err = parse("bad.slang", src).unwrap_err();
        assert!(err.to_string().contains("missing"));
    }

    #[test]
    fn ignores_comments_and_strings_when_finding_hooks() {
        let src = r#"
shader_type post;
/* void post_process(inout vec4 c, in Screen s) {} */
uniform float strength = 1.0;
void post_process(inout vec4 color, in Screen s) { color.rgb *= strength; }
"#;
        let shader = parse("ok.slang", src).unwrap();
        assert_eq!(shader.hooks.len(), 1);
    }
}
