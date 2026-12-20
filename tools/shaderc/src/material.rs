use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::reflect::{self, ReflectedFeature, Reflection};
use crate::source::{self, Diagnostic, ParsedShader, ShaderKind};

#[derive(Clone, Debug)]
pub struct MaterialBlendSpec {
    pub shader: ParsedShader,
    pub refl: Reflection,
    pub path: PathBuf,
}

#[derive(Clone, Debug)]
pub struct MaterialLayerSpec {
    pub name: String,
    pub shader: ParsedShader,
    pub refl: Reflection,
    pub blend: Option<MaterialBlendSpec>,
    pub blend_mode: Option<String>,
    pub path: PathBuf,
}

pub fn is_builtin_blend_mode(name: &str) -> bool {
    matches!(name, "replace" | "masked" | "height" | "normal")
}

#[derive(Clone, Debug)]
pub struct ResolvedMaterial {
    pub shader: ParsedShader,
    pub refl: Reflection,
    pub layers: Vec<MaterialLayerSpec>,
    pub metadata: Reflection,
    pub deps: Vec<PathBuf>,
}

fn layer_deps(layers: &[MaterialLayerSpec]) -> Vec<PathBuf> {
    let mut deps = Vec::new();
    for layer in layers {
        deps.push(layer.path.clone());
        if let Some(blend) = &layer.blend {
            deps.push(blend.path.clone());
        }
    }
    deps
}

fn read_source(path: &Path) -> Result<String, Diagnostic> {
    fs::read_to_string(path).map_err(|e| {
        Diagnostic::new(1, 1, format!("cannot read '{}': {e}", path.display()))
    })
}

fn parse_file(path: &Path, context: &str) -> Result<ParsedShader, Diagnostic> {
    let text = read_source(path)?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("shader")
        .to_string();
    source::parse(&name, &text)
        .map_err(|d| Diagnostic::new(d.line, d.column, format!("{}: {d}", path.display())))
        .map_err(|d| Diagnostic::new(1, 1, format!("{}: {}", context, d.message)))
}

fn parse_typed(path: &Path, expected: ShaderKind, context: &str) -> Result<ParsedShader, Diagnostic> {
    let shader = parse_file(path, context)?;
    if shader.kind != Some(expected) {
        return Err(Diagnostic::new(1, 1, format!(
            "{}: '{}' must declare shader_type {};",
            context,
            path.display(),
            expected.as_str()
        )));
    }
    Ok(shader)
}

fn remap_uniforms(
    refl: &mut Reflection,
    offset: &mut u32,
    prefix: &str,
    seen: &mut BTreeSet<String>,
    metadata: &mut Reflection,
    source_path: &Path,
) -> Result<(), Diagnostic> {
    for uniform in &mut refl.uniforms {
        let bytes = if uniform.ty.is_sampler() { 4 } else { uniform.ty.byte_size() };
        *offset = (*offset + 3u32) & !3u32;
        if *offset + bytes > metadata.max_param_bytes {
            return Err(Diagnostic::new(uniform.line, uniform.column, format!(
                "uniform '{}' in '{}' pushes material parameters past the {} byte budget",
                uniform.name,
                source_path.display(),
                metadata.max_param_bytes
            )));
        }
        let current = *offset;
        *offset += bytes;
        let exposed = format!("{}.{}", prefix, uniform.name);
        if !seen.insert(exposed.clone()) {
            return Err(Diagnostic::new(uniform.line, uniform.column, format!(
                "uniform '{}' in '{}' conflicts with another material parameter '{}'",
                uniform.name,
                source_path.display(),
                exposed
            )));
        }
        uniform.offset = Some(current);
        let mut meta_uniform = uniform.clone();
        meta_uniform.name = exposed;
        metadata.uniforms.push(meta_uniform);
    }
    Ok(())
}

fn load_own_layers(material_path: &Path, parsed: &ParsedShader) -> Result<Vec<MaterialLayerSpec>, Diagnostic> {
    let parent = material_path.parent().unwrap_or_else(|| Path::new("."));
    let mut layers = Vec::new();
    for layer_ref in &parsed.layers {
        let layer_path = parent.join(&layer_ref.layer);
        let layer_shader = parse_typed(&layer_path, ShaderKind::MaterialLayer, "material layer")
            .map_err(|d| Diagnostic::new(layer_ref.line, layer_ref.column, d.message))?;
        if !layer_shader.hooks.iter().any(|h| h.name == "layer") {
            return Err(Diagnostic::new(layer_ref.line, layer_ref.column, format!(
                "material layer '{}' ({}) must define layer(inout Layer l, in Fragment f)",
                layer_ref.name,
                layer_path.display()
            )));
        }
        let layer_refl = reflect::reflect(&layer_shader)
            .map_err(|d| Diagnostic::new(d.line, d.column, format!("{}: {d}", layer_path.display())))?;
        let mut blend = None;
        let mut blend_mode = None;
        if let Some(blend_rel) = &layer_ref.blend {
            if is_builtin_blend_mode(blend_rel) {
                blend_mode = Some(blend_rel.clone());
            } else {
                let blend_path = parent.join(blend_rel);
                let blend_shader = parse_typed(&blend_path, ShaderKind::MaterialLayerBlend, "material layer blend")
                    .map_err(|d| Diagnostic::new(layer_ref.line, layer_ref.column, d.message))?;
                if !blend_shader.hooks.iter().any(|h| h.name == "blend") {
                    return Err(Diagnostic::new(layer_ref.line, layer_ref.column, format!(
                        "material layer blend '{}' ({}) must define blend(inout Surface s, in Surface layer, in Fragment f)",
                        layer_ref.name,
                        blend_path.display()
                    )));
                }
                let blend_refl = reflect::reflect(&blend_shader)
                    .map_err(|d| Diagnostic::new(d.line, d.column, format!("{}: {d}", blend_path.display())))?;
                blend = Some(MaterialBlendSpec { shader: blend_shader, refl: blend_refl, path: blend_path });
            }
        }
        layers.push(MaterialLayerSpec {
            name: layer_ref.name.clone(),
            shader: layer_shader,
            refl: layer_refl,
            blend,
            blend_mode,
            path: layer_path,
        });
    }
    Ok(layers)
}

fn combine_base(base: ResolvedMaterial, own: ParsedShader, own_layers: Vec<MaterialLayerSpec>,
                base_path: &Path, own_path: &Path) -> Result<ResolvedMaterial, Diagnostic> {
    let mut uniforms = base.shader.uniforms.clone();
    let seen_uniforms: BTreeSet<String> = uniforms.iter().map(|u| u.name.clone()).collect();
    for u in &own.uniforms {
        if seen_uniforms.contains(&u.name) {
            return Err(Diagnostic::new(u.line, u.column, format!(
                "uniform '{}' in '{}' conflicts with base material '{}'",
                u.name,
                own_path.display(),
                base_path.display()
            )));
        }
        uniforms.push(u.clone());
    }
    let mut features = base.shader.features.clone();
    let seen_features: BTreeSet<String> = features.iter().map(|f| f.name.clone()).collect();
    for f in &own.features {
        if seen_features.contains(&f.name) {
            return Err(Diagnostic::new(f.line, f.column, format!(
                "feature '{}' in '{}' conflicts with base material '{}'",
                f.name,
                own_path.display(),
                base_path.display()
            )));
        }
        features.push(f.clone());
    }
    let mut hooks = base.shader.hooks.clone();
    let seen_hooks: BTreeSet<String> = hooks.iter().map(|h| h.name.clone()).collect();
    for h in &own.hooks {
        if seen_hooks.contains(&h.name) {
            return Err(Diagnostic::new(h.line, h.column, format!(
                "hook {}() in '{}' conflicts with base material '{}'; layers can only modify surface attributes",
                h.name,
                own_path.display(),
                base_path.display()
            )));
        }
        hooks.push(h.clone());
    }
    let mut deps = base.deps;
    let mut feature_overrides = base.shader.feature_overrides.clone();
    feature_overrides.extend(own.feature_overrides.iter().cloned());
    let mut layers = base.layers;
    let mut names: BTreeSet<String> = layers.iter().map(|l| l.name.clone()).collect();
    for layer in own_layers {
        if !names.insert(layer.name.clone()) {
            return Err(Diagnostic::new(1, 1, format!(
                "duplicate material layer name '{}' while composing '{}'",
                layer.name,
                own_path.display()
            )));
        }
        layers.push(layer);
    }
    let mut render_modes = base.shader.render_modes;
    render_modes.extend(own.render_modes.iter().cloned());
    let mut body = base.shader.body;
    body.push('\n');
    body.push_str(&own.body);
    let composite = ParsedShader {
        name: own.name,
        kind: Some(ShaderKind::Material),
        render_modes,
        uniforms,
        features,
        layers: Vec::new(),
        base: None,
        feature_overrides,
        hooks,
        body,
    };
    let composite_refl = reflect::reflect(&composite)
        .map_err(|d| Diagnostic::new(d.line, d.column, format!("{}: {d}", own_path.display())))?;
    let metadata = composite_refl.clone();
    Ok(ResolvedMaterial { shader: composite, refl: composite_refl, layers, metadata, deps })
}

pub fn resolve(material_path: &Path, parsed: ParsedShader, refl: Reflection, depth: usize)
    -> Result<ResolvedMaterial, Diagnostic> {
    if depth > 16 {
        return Err(Diagnostic::new(1, 1, format!(
            "{}: material base chain is too deep or cyclic",
            material_path.display()
        )));
    }
    if parsed.kind != Some(ShaderKind::Material) {
        return Err(Diagnostic::new(1, 1, format!(
            "{}: material stack requires shader_type material;",
            material_path.display()
        )));
    }
    let own_layers = load_own_layers(material_path, &parsed)?;
    let own_layer_deps = layer_deps(&own_layers);
    let parent = material_path.parent().unwrap_or_else(|| Path::new("."));
    let mut resolved = if let Some(base_ref) = &parsed.base {
        let base_path = parent.join(&base_ref.path);
        let base_shader = parse_file(&base_path, "material base")
            .map_err(|d| Diagnostic::new(base_ref.line, base_ref.column, d.message))?;
        let base_refl = reflect::reflect(&base_shader)
            .map_err(|d| Diagnostic::new(d.line, d.column, format!("{}: {d}", base_path.display())))?;
        let base = match base_shader.kind {
            Some(ShaderKind::Spatial) => {
                let metadata = base_refl.clone();
                let deps = vec![base_path.clone()];
                ResolvedMaterial { shader: base_shader, refl: base_refl, layers: Vec::new(), metadata, deps }
            }
            Some(ShaderKind::Material) => resolve(&base_path, base_shader, base_refl, depth + 1)?,
            other => return Err(Diagnostic::new(base_ref.line, base_ref.column, format!(
                "material base '{}' must be a spatial or material shader (found {})",
                base_path.display(),
                other.map(|k| k.as_str()).unwrap_or("unknown")
            ))),
        };
        combine_base(base, parsed, own_layers, &base_path, material_path)?
    } else {
        if own_layers.is_empty() {
            return Err(Diagnostic::new(1, 1, format!(
                "{}: material shader must declare at least one layer or base",
                material_path.display()
            )));
        }
        let mut shader = parsed;
        shader.layers.clear();
        shader.base = None;
        let metadata = refl.clone();
        let deps = Vec::new();
        ResolvedMaterial { shader, refl, layers: own_layers, metadata, deps }
    };
    resolved.deps.extend(own_layer_deps);
    let mut metadata = resolved.refl.clone();
    metadata.kind = ShaderKind::Material;
    if !resolved.layers.is_empty() && !metadata.hook("surface") {
        metadata.hooks.push("surface".to_string());
        metadata.hooks.sort();
        metadata.hooks.dedup();
    }
    let mut seen: BTreeSet<String> = metadata.uniforms.iter().map(|u| u.name.clone()).collect();
    let mut seen_features: BTreeSet<String> =
        metadata.features.iter().map(|f| f.name.clone()).collect();
    let mut offset = metadata.param_size;
    let mut names: BTreeSet<String> = BTreeSet::new();
    for layer in &mut resolved.layers {
        if !names.insert(layer.name.clone()) {
            return Err(Diagnostic::new(1, 1, format!(
                "duplicate material layer name '{}' in '{}'",
                layer.name,
                material_path.display()
            )));
        }
        remap_uniforms(&mut layer.refl, &mut offset, &layer.name, &mut seen, &mut metadata, &layer.path)?;
        for feature in &layer.shader.features {
            let exposed = format!("{}.{}", layer.name, feature.name);
            if !seen_features.insert(exposed.clone()) {
                return Err(Diagnostic::new(feature.line, feature.column, format!(
                    "feature '{}' conflicts with another material feature '{}'",
                    feature.name, exposed
                )));
            }
            metadata.features.push(ReflectedFeature {
                name: exposed,
                default: feature.default,
            });
        }
        if let Some(blend) = &mut layer.blend {
            remap_uniforms(&mut blend.refl, &mut offset, &layer.name, &mut seen, &mut metadata, &blend.path)?;
            for feature in &blend.shader.features {
                let exposed = format!("{}.{}", layer.name, feature.name);
                if !seen_features.insert(exposed.clone()) {
                    return Err(Diagnostic::new(feature.line, feature.column, format!(
                        "feature '{}' conflicts with another material feature '{}'",
                        feature.name, exposed
                    )));
                }
                metadata.features.push(ReflectedFeature {
                    name: exposed,
                    default: feature.default,
                });
            }
        }
    }
    metadata.param_size = offset;
    resolved.metadata = metadata;
    resolved.deps.push(material_path.to_path_buf());
    Ok(resolved)
}

