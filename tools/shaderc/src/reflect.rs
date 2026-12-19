use crate::source::{
    parse_number_list, Diagnostic, ParsedShader, ShaderKind, UniformDecl, UniformType,
};

pub const ARTIST_PARAM_BUDGET: u32 = 1024;

#[derive(Clone, Debug)]
pub struct ReflectedUniform {
    pub name: String,
    pub ty: UniformType,
    pub components: u32,
    pub offset: Option<u32>,
    pub bytes: u32,
    pub hint: Option<String>,
    pub default: Vec<f32>,
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Debug)]
pub struct ReflectedFeature {
    pub name: String,
    pub default: bool,
}

#[derive(Clone, Debug)]
pub struct Reflection {
    pub name: String,
    pub kind: ShaderKind,
    pub render_modes: Vec<String>,
    pub hooks: Vec<String>,
    pub features: Vec<ReflectedFeature>,
    pub uniforms: Vec<ReflectedUniform>,
    pub param_size: u32,
    pub max_param_bytes: u32,
}

impl Reflection {
    pub fn hook(&self, name: &str) -> bool {
        self.hooks.iter().any(|h| h == name)
    }

    pub fn param_budget(shader: &ParsedShader) -> Result<u32, Diagnostic> {
        let _ = shader;
        Ok(ARTIST_PARAM_BUDGET)
    }

    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push('{');
        out.push_str(&format!("\"name\":{},", json_string(&self.name)));
        out.push_str(&format!("\"shader_type\":{},", json_string(self.kind.as_str())));
        out.push_str("\"render_modes\":[");
        for (i, mode) in self.render_modes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&json_string(mode));
        }
        out.push_str("],\"hooks\":[");
        for (i, hook) in self.hooks.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&json_string(hook));
        }
        out.push_str("],\"features\":[");
        for (i, feature) in self.features.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"name\":{},\"default\":{}}}",
                json_string(&feature.name),
                feature.default
            ));
        }
        out.push_str("],\"uniforms\":[");
        for (i, u) in self.uniforms.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"name\":{},\"type\":{},\"components\":{},\"offset\":{},\"bytes\":{},\"hint\":{},\"default\":[",
                json_string(&u.name),
                json_string(u.ty.json_name()),
                u.components,
                u.offset.map(|v| v.to_string()).unwrap_or_else(|| "null".to_string()),
                u.bytes,
                u.hint.as_ref().map(|h| json_string(h)).unwrap_or_else(|| "null".to_string())
            ));
            for (j, v) in u.default.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                out.push_str(&format_json_number(*v));
            }
            out.push_str("]}");
        }
        out.push_str(&format!(
            "],\"param_size\":{},\"max_param_bytes\":{}}}",
            self.param_size, self.max_param_bytes
        ));
        out
    }
}

fn format_json_number(v: f32) -> String {
    if v.is_finite() {
        let s = format!("{v}");
        if s.contains('.') || s.contains('e') || s.contains('E') {
            s
        } else {
            format!("{s}.0")
        }
    } else {
        "null".to_string()
    }
}

fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn default_values(decl: &UniformDecl) -> Result<Vec<f32>, Diagnostic> {
    let components = decl.ty.components() as usize;
    if decl.ty.is_sampler() {
        return Ok(Vec::new());
    }
    let Some(expr) = decl.default_expr.as_deref() else {
        return Ok(vec![0.0; components]);
    };
    if decl.ty == UniformType::Bool {
        let trimmed = expr.trim();
        if trimmed == "true" || trimmed == "1" {
            return Ok(vec![1.0]);
        }
        if trimmed == "false" || trimmed == "0" {
            return Ok(vec![0.0]);
        }
        return Err(Diagnostic::new(decl.line, decl.column,
            format!("uniform '{}': bool default must be true or false", decl.name)));
    }
    let mut values = parse_number_list(expr);
    if values.is_empty() {
        return Err(Diagnostic::new(decl.line, decl.column,
            format!("uniform '{}': could not parse default '{}'", decl.name, expr)));
    }
    if values.len() > components {
        values.truncate(components);
    }
    while values.len() < components {
        values.push(0.0);
    }
    Ok(values)
}

pub fn reflect(shader: &ParsedShader) -> Result<Reflection, Diagnostic> {
    let kind = shader.kind.ok_or_else(|| Diagnostic::new(1, 1, "missing 'shader_type' declaration"))?;
    let max_param_bytes = Reflection::param_budget(shader)?;
    let mut uniforms = Vec::with_capacity(shader.uniforms.len());
    let mut offset = 0u32;
    for decl in &shader.uniforms {
        let bytes = if decl.ty.is_sampler() { 4 } else { decl.ty.byte_size() };
        offset = (offset + 3u32) & !3u32;
        if offset + bytes > max_param_bytes {
            return Err(Diagnostic::new(decl.line, decl.column,
                format!("uniform '{}' pushes shader parameters past the {} byte budget", decl.name,
                    max_param_bytes)));
        }
        let current = offset;
        offset += bytes;
        uniforms.push(ReflectedUniform {
            name: decl.name.clone(),
            ty: decl.ty,
            components: if decl.ty.is_sampler() { 1 } else { decl.ty.components() },
            offset: Some(current),
            bytes,
            hint: decl.hint.clone(),
            default: default_values(decl)?,
            line: decl.line,
            column: decl.column,
        });
    }
    let mut hooks: Vec<String> = shader.hooks.iter().map(|h| h.name.clone()).collect();
    hooks.sort();
    hooks.dedup();
    Ok(Reflection {
        name: shader.name.clone(),
        kind,
        render_modes: shader.render_modes.clone(),
        hooks,
        features: shader.features.iter()
            .map(|f| ReflectedFeature { name: f.name.clone(), default: f.default })
            .collect(),
        uniforms,
        param_size: offset,
        max_param_bytes,
    })
}
