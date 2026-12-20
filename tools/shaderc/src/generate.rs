use std::collections::BTreeMap;

use crate::material::MaterialLayerSpec;
use crate::reflect::{ReflectedUniform, Reflection};
use crate::source::{Diagnostic, ParsedShader, ShaderKind, UniformType};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookTarget {
    Post,
    Vertex,
    Surface,
    Shadow,
    Alpha,
}

impl HookTarget {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "post" | "post_process" => Some(Self::Post),
            "vertex" => Some(Self::Vertex),
            "surface" => Some(Self::Surface),
            "shadow" | "shadow_vertex" => Some(Self::Shadow),
            "alpha" => Some(Self::Alpha),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Post => "post",
            Self::Vertex => "vertex",
            Self::Surface => "surface",
            Self::Shadow => "shadow",
            Self::Alpha => "alpha",
        }
    }

    pub fn hook_name(self) -> &'static str {
        match self {
            Self::Post => "post_process",
            Self::Vertex => "vertex",
            Self::Surface => "surface",
            Self::Shadow => "vertex",
            Self::Alpha => "alpha",
        }
    }
}

fn alias_preamble() -> &'static str {
    "typedef float2 vec2;\n\
     typedef float3 vec3;\n\
     typedef float4 vec4;\n\
     typedef float2x2 mat2;\n\
     typedef float3x3 mat3;\n\
     typedef float4x4 mat4;\n\
     #define mix lerp\n\
     #define fract frac\n"
}

fn builtin_macros() -> &'static str {
    "#define TIME (bmLoadGlobals(pc.globals).time + bmArtistTimeOffset)\n\
     #define DELTA_TIME (bmLoadGlobals(pc.globals).delta_time)\n\
     #define FRAME_INDEX (bmLoadGlobals(pc.globals).frame_index)\n\
     #define SCREEN_SIZE (float2(bmLoadGlobals(pc.globals).render_size))\n"
}

fn artist_structs() -> &'static str {
    "struct Vertex {\n\
         float3 world_pos;\n\
         float3 local_pos;\n\
         float3 normal;\n\
         float2 uv;\n\
     };\n\
     struct Fragment {\n\
         float3 world_pos;\n\
         float3 view_dir;\n\
         float2 uv;\n\
         float4 color;\n\
         float2 uv_ddx;\n\
         float2 uv_ddy;\n\
         float3 world_pos_ddx;\n\
         float3 world_pos_ddy;\n\
         float pixel_world_size;\n\
         float3 normal;\n\
         float3 geometric_normal;\n\
         float3 tangent;\n\
         float3 bitangent;\n\
         uint material_index;\n\
         uint entity_index;\n\
     };\n\
     struct Screen {\n\
         float2 uv;\n\
         float2 size;\n\
         float2 pixel;\n\
         uint frame_index;\n\
     };\n\
     struct Surface {\n\
         float3 albedo;\n\
         float roughness;\n\
         float metalness;\n\
         float3 emission;\n\
         float3 normal;\n\
         float alpha;\n\
         float ior;\n\
         float transmission;\n\
         float clearcoat;\n\
         float clearcoat_roughness;\n\
         float3 clearcoat_normal;\n\
         float thickness;\n\
         float attenuation_distance;\n\
         float3 attenuation_color;\n\
         float specular_factor;\n\
         float3 specular_color;\n\
         float ambient_occlusion;\n\
     };\n\
     struct Alpha {\n\
         float alpha;\n\
     };\n\
     struct Layer {\n\
         float3 albedo;\n\
         float roughness;\n\
         float metalness;\n\
         float3 emission;\n\
         float3 normal;\n\
         float alpha;\n\
         float ior;\n\
         float transmission;\n\
         float clearcoat;\n\
         float clearcoat_roughness;\n\
         float3 clearcoat_normal;\n\
         float thickness;\n\
         float attenuation_distance;\n\
         float3 attenuation_color;\n\
         float specular_factor;\n\
         float3 specular_color;\n\
         float ambient_occlusion;\n\
         float height;\n\
         float opacity;\n\
         float mask;\n\
     };\n\
     Layer bmLayerFromSurface(Surface s) {\n\
         Layer l;\n\
         l.albedo = s.albedo; l.roughness = s.roughness; l.metalness = s.metalness;\n\
         l.emission = s.emission; l.normal = s.normal; l.alpha = s.alpha; l.ior = s.ior;\n\
         l.transmission = s.transmission; l.clearcoat = s.clearcoat;\n\
         l.clearcoat_roughness = s.clearcoat_roughness; l.clearcoat_normal = s.clearcoat_normal;\n\
         l.thickness = s.thickness; l.attenuation_distance = s.attenuation_distance;\n\
         l.attenuation_color = s.attenuation_color; l.specular_factor = s.specular_factor;\n\
         l.specular_color = s.specular_color; l.ambient_occlusion = s.ambient_occlusion;\n\
         l.height = 1.0; l.opacity = 1.0; l.mask = 1.0;\n\
         return l;\n\
     }\n\
     Surface bmSurfaceFromLayer(Layer l) {\n\
         Surface s;\n\
         s.albedo = l.albedo; s.roughness = l.roughness; s.metalness = l.metalness;\n\
         s.emission = l.emission; s.normal = l.normal; s.alpha = l.alpha; s.ior = l.ior;\n\
         s.transmission = l.transmission; s.clearcoat = l.clearcoat;\n\
         s.clearcoat_roughness = l.clearcoat_roughness; s.clearcoat_normal = l.clearcoat_normal;\n\
         s.thickness = l.thickness; s.attenuation_distance = l.attenuation_distance;\n\
         s.attenuation_color = l.attenuation_color; s.specular_factor = l.specular_factor;\n\
         s.specular_color = l.specular_color; s.ambient_occlusion = l.ambient_occlusion;\n\
         return s;\n\
     }\n\
     Surface bmBlendSurface(Surface base, Surface layer, float t) {\n\
         const float w = saturate(t);\n\
         Surface s;\n\
         s.albedo = lerp(base.albedo, layer.albedo, w);\n\
         s.roughness = lerp(base.roughness, layer.roughness, w);\n\
         s.metalness = lerp(base.metalness, layer.metalness, w);\n\
         s.emission = lerp(base.emission, layer.emission, w);\n\
         s.normal = normalize(lerp(base.normal, layer.normal, w));\n\
         s.alpha = lerp(base.alpha, layer.alpha, w);\n\
         s.ior = lerp(base.ior, layer.ior, w);\n\
         s.transmission = lerp(base.transmission, layer.transmission, w);\n\
         s.clearcoat = lerp(base.clearcoat, layer.clearcoat, w);\n\
         s.clearcoat_roughness = lerp(base.clearcoat_roughness, layer.clearcoat_roughness, w);\n\
         s.clearcoat_normal = normalize(lerp(base.clearcoat_normal, layer.clearcoat_normal, w));\n\
         s.thickness = lerp(base.thickness, layer.thickness, w);\n\
         s.attenuation_distance = lerp(base.attenuation_distance, layer.attenuation_distance, w);\n\
         s.attenuation_color = lerp(base.attenuation_color, layer.attenuation_color, w);\n\
         s.specular_factor = lerp(base.specular_factor, layer.specular_factor, w);\n\
         s.specular_color = lerp(base.specular_color, layer.specular_color, w);\n\
         s.ambient_occlusion = lerp(base.ambient_occlusion, layer.ambient_occlusion, w);\n\
         return s;\n\
     }\n"
}

fn feature_prelude(shader: &ParsedShader, features: &BTreeMap<String, bool>) -> String {
    let mut out = String::new();
    for feature in &shader.features {
        let enabled = features.get(&feature.name).copied().unwrap_or(feature.default);
        out.push_str(&format!("static const bool {} = {};\n", feature.name, enabled));
        out.push_str(&format!(
            "#define BM_FEATURE_{} {}\n",
            feature.name.to_ascii_uppercase(),
            if enabled { 1 } else { 0 }
        ));
    }
    out
}

fn uniform_macros(refl: &Reflection) -> Result<String, Diagnostic> {
    let mut out = String::new();
    for u in &refl.uniforms {
        let base = u.offset.unwrap_or(0) / 4;
        if u.ty.is_sampler() {
            out.push_str(&format!(
                "uint bmArtistSlot_{}() {{ return BM_ARTIST_PARAM_UINT({}); }}\n",
                u.name, base
            ));
            out.push_str(&format!("#define BM_U_{} (bmArtistSlot_{}())\n", u.name, u.name));
            continue;
        }
        let expr = match u.ty {
            UniformType::Float => format!("BM_ARTIST_PARAM({})", base),
            UniformType::Int => format!("BM_ARTIST_PARAM_INT({})", base),
            UniformType::Uint => format!("BM_ARTIST_PARAM_UINT({})", base),
            UniformType::Bool => format!("(BM_ARTIST_PARAM_UINT({}) != 0u)", base),
            UniformType::Vec2 => format!("float2(BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}))", base, base + 1),
            UniformType::Vec3 => format!(
                "float3(BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}))",
                base, base + 1, base + 2
            ),
            UniformType::Vec4 => format!(
                "float4(BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}))",
                base, base + 1, base + 2, base + 3
            ),
            UniformType::Mat3 => format!(
                "float3x3(BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}))",
                base, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 7, base + 8
            ),
            UniformType::Mat4 => format!(
                "float4x4({})",
                (0..16).map(|c| format!("BM_ARTIST_PARAM({})", base + c)).collect::<Vec<_>>().join(", ")
            ),
            UniformType::Sampler2D | UniformType::SamplerCube => unreachable!(),
        };
        out.push_str(&format!("#define BM_U_{} ({})\n", u.name, expr));
    }
    Ok(out)
}

fn common_artist_block(shader: &ParsedShader, refl: &Reflection,
                       features: &BTreeMap<String, bool>, post: bool,
                       extra_sampler: bool) -> Result<String, Diagnostic> {
    let mut out = String::new();
    out.push_str(alias_preamble());
    out.push_str("static float bmArtistTimeOffset = 0.0;\n");
    out.push_str("static uint bmArtistOffset = 0u;\n");
    out.push_str(builtin_macros());
    out.push_str("#define BM_ARTIST_PARAM(i) bmLoadArtistParam(pc.artist_params_slot, bmArtistOffset + (i))\n");
    out.push_str("#define BM_ARTIST_PARAM_INT(i) bmLoadArtistParamInt(pc.artist_params_slot, bmArtistOffset + (i))\n");
    out.push_str("#define BM_ARTIST_PARAM_UINT(i) bmLoadArtistParamUint(pc.artist_params_slot, bmArtistOffset + (i))\n");
    let any_sampler = refl.uniforms.iter().any(|u| u.ty.is_sampler());
    if post || any_sampler || extra_sampler {
        out.push_str("float4 bmArtistSample2D(uint slot, float2 uv) { return tex[NonUniformResourceIndex(slot)].SampleLevel(smp[NonUniformResourceIndex(pc.artist_sampler_slot)], uv, 0.0); }\n");
        out.push_str("float4 bmArtistSample2DLod(uint slot, float2 uv, float lod) { return tex[NonUniformResourceIndex(slot)].SampleLevel(smp[NonUniformResourceIndex(pc.artist_sampler_slot)], uv, lod); }\n");
        out.push_str("float4 bmArtistSampleCube(uint slot, float3 dir) { return texCube[NonUniformResourceIndex(slot)].SampleLevel(smp[NonUniformResourceIndex(pc.artist_sampler_slot)], dir, 0.0); }\n");
        out.push_str("float4 bmArtistSampleCubeLod(uint slot, float3 dir, float lod) { return texCube[NonUniformResourceIndex(slot)].SampleLevel(smp[NonUniformResourceIndex(pc.artist_sampler_slot)], dir, lod); }\n");
        out.push_str("#define texture(slot, uv) bmArtistSample2D(uint(slot), uv)\n");
        out.push_str("#define texture_lod(slot, uv, lod) bmArtistSample2DLod(uint(slot), uv, lod)\n");
        out.push_str("#define texture_cube(slot, dir) bmArtistSampleCube(uint(slot), dir)\n");
        out.push_str("#define texture_cube_lod(slot, dir, lod) bmArtistSampleCubeLod(uint(slot), dir, lod)\n");
        out.push_str("float bmParallaxHeight(uint slot, float2 uv, float lod, float contrast) { return saturate((texture_lod(slot, uv, lod).r - 0.5) * contrast + 0.5); }\n");
        out.push_str("float2 bmParallaxOcclusion(uint heightSlot, float2 uv, float3 viewTS, float heightScale, float minSteps, float maxSteps, float lod, float heightContrast, out float heightOut) {\n");
        out.push_str("    const float vz = max(abs(viewTS.z), 0.12);\n");
        out.push_str("    const float grazeFade = smoothstep(0.12, 0.45, abs(viewTS.z));\n");
        out.push_str("    const float scaledHeight = heightScale * grazeFade;\n");
        out.push_str("    float2 ray = -viewTS.xy / vz * scaledHeight;\n");
        out.push_str("    const float maxRay = abs(scaledHeight) * 2.5;\n");
        out.push_str("    const float rayLen = length(ray);\n");
        out.push_str("    if (rayLen > maxRay && rayLen > 1e-6) { ray *= maxRay / rayLen; }\n");
        out.push_str("    const int steps = int(clamp(lerp(maxSteps, minSteps, saturate(abs(viewTS.z))), 1.0, 32.0) + 0.5);\n");
        out.push_str("    float h0 = bmParallaxHeight(heightSlot, uv, lod, heightContrast);\n");
        out.push_str("    if (1.0 - h0 <= 0.001) { heightOut = h0; return uv; }\n");
        out.push_str("    float prevD = 0.0;\n    float d = 0.0;\n    float2 cur = uv;\n    float h = h0;\n");
        out.push_str("    for (int i = 0; i < 32; ++i) {\n");
        out.push_str("        if (i >= steps) { break; }\n");
        out.push_str("        prevD = d;\n        d += 1.0 / float(steps);\n");
        out.push_str("        cur = uv + ray * d;\n        h = bmParallaxHeight(heightSlot, cur, lod, heightContrast);\n");
        out.push_str("        if (d >= 1.0 - h) { break; }\n    }\n");
        out.push_str("    float lo = prevD;\n    float hi = d;\n");
        out.push_str("    for (int j = 0; j < 4; ++j) {\n");
        out.push_str("        float mid = (lo + hi) * 0.5;\n        float2 mc = uv + ray * mid;\n");
        out.push_str("        float mh = bmParallaxHeight(heightSlot, mc, lod, heightContrast);\n");
        out.push_str("        if (mid >= 1.0 - mh) { hi = mid; } else { lo = mid; }\n    }\n");
        out.push_str("    cur = uv + ray * hi;\n    heightOut = bmParallaxHeight(heightSlot, cur, lod, heightContrast);\n    return cur;\n}\n");
    }
    if post {
        out.push_str("float4 bmArtistScreenSample(float2 uv) { return tex[NonUniformResourceIndex(pc.input_slot)].SampleLevel(smp[NonUniformResourceIndex(pc.artist_sampler_slot)], uv, 0.0); }\n");
        out.push_str("#define screen_color(uv) bmArtistScreenSample(uv)\n");
    }
    out.push_str(&feature_prelude(shader, features));
    out.push_str(&uniform_macros(refl)?);
    out.push('\n');
    let mut map: BTreeMap<&str, String> = BTreeMap::new();
    for u in &refl.uniforms {
        map.insert(u.name.as_str(), format!("BM_U_{}", u.name));
    }
    let body = rewrite_body_with_map(&shader.body, &map);
    out.push_str(&body);
    out.push('\n');
    Ok(out)
}

fn layers_have_sampler(layers: &[MaterialLayerSpec]) -> bool {
    layers.iter().any(|layer| {
        layer.refl.uniforms.iter().any(|u| u.ty.is_sampler())
            || layer.blend.as_ref().map(|b| b.refl.uniforms.iter().any(|u| u.ty.is_sampler())).unwrap_or(false)
    })
}

fn layer_macro_prefix(root: &str, index: usize, blend: bool) -> String {
    format!("{}{}{}_", root, if blend { "B" } else { "L" }, index)
}

fn layer_uniform_expr(u: &ReflectedUniform) -> String {
    let base = u.offset.unwrap_or(0) / 4;
    match u.ty {
        UniformType::Float => format!("BM_ARTIST_PARAM({})", base),
        UniformType::Int => format!("BM_ARTIST_PARAM_INT({})", base),
        UniformType::Uint => format!("BM_ARTIST_PARAM_UINT({})", base),
        UniformType::Bool => format!("(BM_ARTIST_PARAM_UINT({}) != 0u)", base),
        UniformType::Vec2 => format!("float2(BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}))", base, base + 1),
        UniformType::Vec3 => format!(
            "float3(BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}))",
            base, base + 1, base + 2
        ),
        UniformType::Vec4 => format!(
            "float4(BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}))",
            base, base + 1, base + 2, base + 3
        ),
        UniformType::Mat3 => format!(
            "float3x3({})",
            (0..9).map(|c| format!("BM_ARTIST_PARAM({})", base + c)).collect::<Vec<_>>().join(", ")
        ),
        UniformType::Mat4 => format!(
            "float4x4({})",
            (0..16).map(|c| format!("BM_ARTIST_PARAM({})", base + c)).collect::<Vec<_>>().join(", ")
        ),
        UniformType::Sampler2D | UniformType::SamplerCube => String::new(),
    }
}

fn emit_layer_macros(out: &mut String, layers: &[MaterialLayerSpec], root: &str) -> Result<(), Diagnostic> {
    for (index, layer) in layers.iter().enumerate() {
        let prefix = layer_macro_prefix(root, index, false);
        for u in &layer.refl.uniforms {
            if u.ty.is_sampler() {
                let base = u.offset.unwrap_or(0) / 4;
                out.push_str(&format!("#define {}{} (BM_ARTIST_PARAM_UINT({}))\n", prefix, u.name, base));
            } else {
                out.push_str(&format!("#define {}{} ({})\n", prefix, u.name, layer_uniform_expr(u)));
            }
        }
        if let Some(blend) = &layer.blend {
            let prefix = layer_macro_prefix(root, index, true);
            for u in &blend.refl.uniforms {
                if u.ty.is_sampler() {
                    let base = u.offset.unwrap_or(0) / 4;
                    out.push_str(&format!("#define {}{} (BM_ARTIST_PARAM_UINT({}))\n", prefix, u.name, base));
                } else {
                    out.push_str(&format!("#define {}{} ({})\n", prefix, u.name, layer_uniform_expr(u)));
                }
            }
        }
    }
    Ok(())
}

fn layer_feature_enabled(features: &BTreeMap<String, bool>, layer: &str,
                         feature: &crate::source::FeatureDecl) -> bool {
    features
        .get(&format!("{}.{}", layer, feature.name))
        .copied()
        .unwrap_or(feature.default)
}

fn write_layer_namespaces(out: &mut String, layers: &[MaterialLayerSpec], root: &str,
                          layer_ns: &str, blend_ns: &str, features: &BTreeMap<String, bool>) {
    for (index, layer) in layers.iter().enumerate() {
        let prefix = layer_macro_prefix(root, index, false);
        let mut map: BTreeMap<&str, String> = BTreeMap::new();
        let mut consts = String::new();
        for feature in &layer.shader.features {
            let local = format!("{}F_{}", prefix, feature.name);
            let enabled = layer_feature_enabled(features, &layer.name, feature);
            consts.push_str(&format!("static const bool {} = {};\n", local, enabled));
            map.insert(feature.name.as_str(), local);
        }
        for u in &layer.refl.uniforms {
            map.insert(u.name.as_str(), format!("{}{}", prefix, u.name));
        }
        let body = rewrite_body_with_map(&layer.shader.body, &map);
        out.push_str(&format!("namespace {}_{} {{\n{}{}\n}}\n\n", layer_ns, index, consts, body));
        if let Some(blend) = &layer.blend {
            let prefix = layer_macro_prefix(root, index, true);
            let mut map: BTreeMap<&str, String> = BTreeMap::new();
            let mut consts = String::new();
            for feature in &blend.shader.features {
                let local = format!("{}F_{}", prefix, feature.name);
                let enabled = layer_feature_enabled(features, &layer.name, feature);
                consts.push_str(&format!("static const bool {} = {};\n", local, enabled));
                map.insert(feature.name.as_str(), local);
            }
            for u in &blend.refl.uniforms {
                map.insert(u.name.as_str(), format!("{}{}", prefix, u.name));
            }
            let body = rewrite_body_with_map(&blend.shader.body, &map);
            out.push_str(&format!("namespace {}_{} {{\n{}{}\n}}\n\n", blend_ns, index, consts, body));
        }
    }
}

fn write_apply_layers(out: &mut String, layers: &[MaterialLayerSpec], function: &str,
                      layer_ns: &str, blend_ns: &str) {
    out.push_str(&format!("void {}(inout Surface a, Fragment f)\n{{\n", function));
    for (index, layer) in layers.iter().enumerate() {
        out.push_str("    {\n        Surface base = a;\n        Layer l = bmLayerFromSurface(a);\n");
        out.push_str(&format!("        {}_{}::layer(l, f);\n", layer_ns, index));
        if layer.blend.is_some() {
            out.push_str("        Surface lb = bmSurfaceFromLayer(l);\n");
            out.push_str(&format!("        {}_{}::blend(a, lb, f);\n", blend_ns, index));
        } else if let Some(mode) = &layer.blend_mode {
            out.push_str("        Surface lb = bmSurfaceFromLayer(l);\n");
            let weight = match mode.as_str() {
                "height" => "saturate(l.opacity * l.mask) * saturate(l.height)",
                "normal" => "saturate(l.opacity * l.mask) * 1.0",
                _ => "saturate(l.opacity * l.mask)",
            };
            out.push_str(&format!("        const float w = {};\n", weight));
            out.push_str("        a = bmBlendSurface(base, lb, w);\n");
        } else {
            out.push_str("        a = bmSurfaceFromLayer(l);\n");
        }
        out.push_str("    }\n");
    }
    out.push_str("}\n");
}

fn write_single_layer_support(out: &mut String, layers: &[MaterialLayerSpec],
                              features: &BTreeMap<String, bool>) -> Result<(), Diagnostic> {
    if layers.is_empty() {
        return Ok(());
    }
    let root = "BM_S";
    emit_layer_macros(out, layers, root)?;
    out.push('\n');
    write_layer_namespaces(out, layers, root, "bm_layer", "bm_blend", features);
    write_apply_layers(out, layers, "bmApplyMaterialLayers", "bm_layer", "bm_blend");
    out.push('\n');
    Ok(())
}

fn generate_post(shader: &ParsedShader, refl: &Reflection, features: &BTreeMap<String, bool>)
    -> Result<String, Diagnostic> {
    let mut out = String::new();
    out.push_str("#include \"common/buffer_heap.slang\"\n");
    out.push_str("#include \"common/bindless.slang\"\n\n");
    out.push_str("struct BmPostPush {\n\
                     BM_REF(GlobalData) globals;\n\
                     uint ldr_slot;\n\
                     uint input_slot;\n\
                     uint artist_params_slot;\n\
                     uint artist_params_offset;\n\
                     uint artist_sampler_slot;\n\
                 };\n\
                 [[vk::push_constant]] BmPostPush pc;\n\
                 [[vk::binding(2, 0)]] [[vk::image_format(\"rgba8\")]] RWTexture2D<float4> bmPostLdr[4096];\n\n");
    out.push_str(artist_structs());
    out.push('\n');
    out.push_str(&common_artist_block(shader, refl, features, true, false)?);
    out.push_str("[shader(\"compute\")]\n[numthreads(8, 8, 1)]\n");
    out.push_str("void bmPostProcess(uint3 tid : SV_DispatchThreadID)\n{\n");
    out.push_str("    const GlobalData g = bmLoadGlobals(pc.globals);\n");
    out.push_str("    const uint2 px = tid.xy;\n");
    out.push_str("    if (any(px >= g.render_size)) { return; }\n");
    out.push_str("    const float2 uv = (float2(px) + 0.5) / float2(g.render_size);\n");
    out.push_str("    float4 color = tex[NonUniformResourceIndex(pc.input_slot)].Load(int3(int2(px), 0));\n");
    out.push_str("    Screen s;\n");
    out.push_str("    s.uv = uv;\n    s.size = float2(g.render_size);\n");
    out.push_str("    s.pixel = float2(px);\n    s.frame_index = g.frame_index;\n");
    out.push_str("    bmArtistOffset = pc.artist_params_offset;\n");
    out.push_str("    post_process(color, s);\n");
    out.push_str("    bmPostLdr[pc.ldr_slot][px] = color;\n}\n");
    Ok(out)
}

fn vertex_hook_bodies(dynamic: bool, prev: bool) -> String {
    let mut out = String::new();
    if !prev {
        out.push_str("void bmVertexHook(inout float3 worldPos, float3 localPos, inout float3 normal, float2 uv,\n\
                       uint materialIndex, uint entityIndex, GlobalData g)\n{\n");
        if dynamic {
            out.push_str("    const uint id = bmShaderInstanceFor(g, materialIndex, entityIndex);\n");
            out.push_str("    if (id == 0u) { return; }\n");
            out.push_str("    bmArtistOffset = (id & 0xFFu) * 256u;\n");
        } else {
            out.push_str("    bmArtistOffset = pc.artist_params_offset;\n");
        }
        out.push_str("    bmArtistTimeOffset = 0.0;\n");
        out.push_str("    Vertex v;\n    v.world_pos = worldPos;\n    v.local_pos = localPos;\n");
        out.push_str("    v.normal = normal;\n    v.uv = uv;\n    vertex(v);\n");
        out.push_str("    worldPos = v.world_pos;\n    normal = v.normal;\n    bmArtistTimeOffset = 0.0;\n}\n");
    } else {
        out.push_str("void bmVertexHookPrev(inout float3 worldPos, float3 localPos, float2 uv,\n\
                       uint materialIndex, uint entityIndex, GlobalData g)\n{\n");
        if dynamic {
            out.push_str("    const uint id = bmShaderInstanceFor(g, materialIndex, entityIndex);\n");
            out.push_str("    if (id == 0u) { return; }\n");
            out.push_str("    bmArtistOffset = (id & 0xFFu) * 256u;\n");
        } else {
            out.push_str("    bmArtistOffset = pc.artist_params_offset;\n");
        }
        out.push_str("    bmArtistTimeOffset = -bmLoadGlobals(pc.globals).delta_time;\n");
        out.push_str("    Vertex v;\n    v.world_pos = worldPos;\n    v.local_pos = localPos;\n");
        out.push_str("    v.normal = float3(0.0, 1.0, 0.0);\n    v.uv = uv;\n    vertex(v);\n");
        out.push_str("    worldPos = v.world_pos;\n    bmArtistTimeOffset = 0.0;\n}\n");
    }
    out
}

fn generate_vertex(shader: &ParsedShader, refl: &Reflection, features: &BTreeMap<String, bool>,
                   dynamic: bool) -> Result<String, Diagnostic> {
    let mut out = String::new();
    out.push_str("#define BM_CUSTOM_VERTEX_HOOK 1\n");
    out.push_str("#include \"draw_visbuffer.slang\"\n\n");
    out.push_str(artist_structs());
    out.push('\n');
    out.push_str(&common_artist_block(shader, refl, features, false, false)?);
    out.push_str(&vertex_hook_bodies(dynamic, false));
    out.push_str(&vertex_hook_bodies(dynamic, true));
    Ok(out)
}

fn generate_alpha(shader: &ParsedShader, refl: &Reflection, features: &BTreeMap<String, bool>)
    -> Result<String, Diagnostic> {
    let mut out = String::new();
    out.push_str("#define BM_CUSTOM_ALPHA_HOOK 1\n");
    if refl.hook("vertex") {
        out.push_str("#define BM_CUSTOM_VERTEX_HOOK 1\n");
    }
    out.push_str(artist_structs());
    out.push_str("#include \"draw_visbuffer.slang\"\n\n");
    out.push_str(&common_artist_block(shader, refl, features, false, false)?);
    if refl.hook("vertex") {
        out.push_str(&vertex_hook_bodies(true, false));
        out.push_str(&vertex_hook_bodies(true, true));
    }
    out.push_str("void bmAlphaHook(inout Alpha a, Fragment f, GlobalData g)\n{\n");
    out.push_str("    const uint id = bmShaderInstanceFor(g, f.material_index, f.entity_index);\n");
    out.push_str("    if (id == 0u) { return; }\n");
    out.push_str("    bmArtistOffset = (id & 0xFFu) * 256u;\n");
    out.push_str("    alpha(a, f);\n}\n");
    Ok(out)
}

fn generate_shadow(shader: &ParsedShader, refl: &Reflection, features: &BTreeMap<String, bool>,
                   dynamic: bool) -> Result<String, Diagnostic> {
    let mut out = String::new();
    out.push_str("#define BM_CUSTOM_VERTEX_HOOK 1\n");
    out.push_str("#include \"draw_shadow_depth.slang\"\n\n");
    out.push_str(artist_structs());
    out.push('\n');
    out.push_str(&common_artist_block(shader, refl, features, false, false)?);
    out.push_str(&vertex_hook_bodies(dynamic, false));
    out.push_str("void bmVertexHookPrev(inout float3 worldPos, float3 localPos, float2 uv,\n\
                       uint materialIndex, uint entityIndex, GlobalData g)\n{\n}\n");
    Ok(out)
}

fn generate_surface(shader: &ParsedShader, refl: &Reflection, features: &BTreeMap<String, bool>,
                    layers: &[MaterialLayerSpec])
    -> Result<String, Diagnostic> {
    let mut out = String::new();
    out.push_str("#define BM_CUSTOM_SURFACE_HOOK 1\n");
    if refl.hook("alpha") {
        out.push_str("#define BM_CUSTOM_ALPHA_HOOK 1\n");
    }
    out.push_str(artist_structs());
    out.push_str("#include \"shade_opaque.slang\"\n\n");
    out.push_str(&common_artist_block(shader, refl, features, false, layers_have_sampler(layers))?);
    write_single_layer_support(&mut out, layers, features)?;
    out.push_str("void bmSurfaceHook(inout SurfaceSample s, TriangleGeometry geo, GlobalData g)\n{\n");
    out.push_str("    Surface a;\n");
    out.push_str("    a.albedo = s.albedo;\n    a.roughness = s.roughness;\n");
    out.push_str("    a.metalness = s.metalness;\n    a.emission = s.emissive;\n");
    out.push_str("    a.normal = s.normal;\n    a.alpha = s.alpha;\n    a.ior = s.ior;\n");
    out.push_str("    a.transmission = s.transmission;\n    a.clearcoat = s.clearcoat;\n");
    out.push_str("    a.clearcoat_roughness = s.clearcoat_roughness;\n");
    out.push_str("    a.clearcoat_normal = s.clearcoat_normal;\n    a.thickness = s.thickness;\n");
    out.push_str("    a.attenuation_distance = s.attenuation_distance;\n");
    out.push_str("    a.attenuation_color = s.attenuation_color;\n");
    out.push_str("    a.specular_factor = s.specular_factor;\n    a.specular_color = s.specular_color;\n    a.ambient_occlusion = s.ambient_occlusion;\n");
    out.push_str("    Fragment f;\n    f.world_pos = geo.worldPos;\n");
    out.push_str("    f.view_dir = normalize(g.camera.position - geo.worldPos);\n");
    out.push_str("    f.uv = geo.uv;\n    f.color = geo.color;\n    f.uv_ddx = geo.uvDdx;\n    f.uv_ddy = geo.uvDdy;\n    f.world_pos_ddx = geo.worldPosDdx;\n    f.world_pos_ddy = geo.worldPosDdy;\n    f.pixel_world_size = max(length(geo.worldPosDdx), length(geo.worldPosDdy));\n    f.normal = geo.worldNormal;\n    f.geometric_normal = geo.geometricNormal;\n    f.tangent = geo.tangent;\n    f.bitangent = geo.bitangent;\n");
    out.push_str("    f.material_index = geo.materialIndex;\n    f.entity_index = geo.entityIndex;\n");
    out.push_str("    const uint id = bmShaderInstanceFor(g, geo.materialIndex, geo.entityIndex);\n");
    out.push_str("    if (id == 0u) { return; }\n");
    out.push_str("    bmArtistOffset = (id & 0xFFu) * 256u;\n");
    if refl.hook("surface") {
        out.push_str("    surface(a, f);\n");
    }
    if !layers.is_empty() {
        out.push_str("    bmApplyMaterialLayers(a, f);\n");
    }
    out.push_str("    s.albedo = a.albedo;\n    s.roughness = a.roughness;\n");
    out.push_str("    s.metalness = a.metalness;\n    s.emissive = a.emission;\n");
    out.push_str("    s.normal = a.normal;\n    s.alpha = a.alpha;\n    s.ior = a.ior;\n");
    out.push_str("    s.transmission = a.transmission;\n    s.clearcoat = a.clearcoat;\n");
    out.push_str("    s.clearcoat_roughness = a.clearcoat_roughness;\n");
    out.push_str("    s.clearcoat_normal = a.clearcoat_normal;\n    s.thickness = a.thickness;\n");
    out.push_str("    s.attenuation_distance = a.attenuation_distance;\n");
    out.push_str("    s.attenuation_color = a.attenuation_color;\n");
    out.push_str("    s.specular_factor = a.specular_factor;\n    s.specular_color = a.specular_color;\n    s.ambient_occlusion = a.ambient_occlusion;\n}\n");
    if refl.hook("alpha") {
        out.push_str("void bmAlphaHook(inout Alpha a, Fragment f, GlobalData g)\n{\n");
        out.push_str("    const uint id = bmShaderInstanceFor(g, f.material_index, f.entity_index);\n");
        out.push_str("    if (id == 0u) { return; }\n");
        out.push_str("    bmArtistOffset = (id & 0xFFu) * 256u;\n");
        out.push_str("    alpha(a, f);\n}\n");
    }
    Ok(out)
}

fn generate_displace(shader: &ParsedShader, refl: &Reflection, features: &BTreeMap<String, bool>)
    -> Result<String, Diagnostic> {
    if !refl.hook("vertex") {
        return Err(Diagnostic::new(1, 1, "shader has no vertex() hook"));
    }
    let mut out = String::new();
    out.push_str("#define BM_CUSTOM_VERTEX_HOOK 1\n");
    out.push_str("#include \"displace_vertices.slang\"\n\n");
    out.push_str(artist_structs());
    out.push('\n');
    out.push_str(&common_artist_block(shader, refl, features, false, false)?);
    out.push_str(&vertex_hook_bodies(true, false));
    Ok(out)
}

fn generate_surface_wrapped(shader: &ParsedShader, refl: &Reflection, features: &BTreeMap<String, bool>,
                            layers: &[MaterialLayerSpec], module: &str) -> Result<String, Diagnostic> {
    let mut out = String::new();
    out.push_str("#define BM_CUSTOM_SURFACE_HOOK 1\n");
    if refl.hook("alpha") {
        out.push_str("#define BM_CUSTOM_ALPHA_HOOK 1\n");
    }
    out.push_str(artist_structs());
    out.push_str(&format!("#include \"{module}.slang\"\n\n"));
    out.push_str(&common_artist_block(shader, refl, features, false, layers_have_sampler(layers))?);
    write_single_layer_support(&mut out, layers, features)?;
    out.push_str("void bmSurfaceHook(inout SurfaceSample s, TriangleGeometry geo, GlobalData g)\n{\n");
    out.push_str("    Surface a;\n");
    out.push_str("    a.albedo = s.albedo;\n    a.roughness = s.roughness;\n");
    out.push_str("    a.metalness = s.metalness;\n    a.emission = s.emissive;\n");
    out.push_str("    a.normal = s.normal;\n    a.alpha = s.alpha;\n    a.ior = s.ior;\n");
    out.push_str("    a.transmission = s.transmission;\n    a.clearcoat = s.clearcoat;\n");
    out.push_str("    a.clearcoat_roughness = s.clearcoat_roughness;\n");
    out.push_str("    a.clearcoat_normal = s.clearcoat_normal;\n    a.thickness = s.thickness;\n");
    out.push_str("    a.attenuation_distance = s.attenuation_distance;\n");
    out.push_str("    a.attenuation_color = s.attenuation_color;\n");
    out.push_str("    a.specular_factor = s.specular_factor;\n    a.specular_color = s.specular_color;\n    a.ambient_occlusion = s.ambient_occlusion;\n");
    out.push_str("    Fragment f;\n    f.world_pos = geo.worldPos;\n");
    out.push_str("    f.view_dir = normalize(g.camera.position - geo.worldPos);\n");
    out.push_str("    f.uv = geo.uv;\n    f.color = geo.color;\n    f.uv_ddx = geo.uvDdx;\n    f.uv_ddy = geo.uvDdy;\n    f.world_pos_ddx = geo.worldPosDdx;\n    f.world_pos_ddy = geo.worldPosDdy;\n    f.pixel_world_size = max(length(geo.worldPosDdx), length(geo.worldPosDdy));\n    f.normal = geo.worldNormal;\n    f.geometric_normal = geo.geometricNormal;\n    f.tangent = geo.tangent;\n    f.bitangent = geo.bitangent;\n");
    out.push_str("    f.material_index = geo.materialIndex;\n    f.entity_index = geo.entityIndex;\n");
    out.push_str("    const uint id = bmShaderInstanceFor(g, geo.materialIndex, geo.entityIndex);\n");
    out.push_str("    if (id == 0u) { return; }\n");
    out.push_str("    bmArtistOffset = (id & 0xFFu) * 256u;\n");
    if refl.hook("surface") {
        out.push_str("    surface(a, f);\n");
    }
    if !layers.is_empty() {
        out.push_str("    bmApplyMaterialLayers(a, f);\n");
    }
    out.push_str("    s.albedo = a.albedo;\n    s.roughness = a.roughness;\n");
    out.push_str("    s.metalness = a.metalness;\n    s.emissive = a.emission;\n");
    out.push_str("    s.normal = a.normal;\n    s.alpha = a.alpha;\n    s.ior = a.ior;\n");
    out.push_str("    s.transmission = a.transmission;\n    s.clearcoat = a.clearcoat;\n");
    out.push_str("    s.clearcoat_roughness = a.clearcoat_roughness;\n");
    out.push_str("    s.clearcoat_normal = a.clearcoat_normal;\n    s.thickness = a.thickness;\n");
    out.push_str("    s.attenuation_distance = a.attenuation_distance;\n");
    out.push_str("    s.attenuation_color = a.attenuation_color;\n");
    out.push_str("    s.specular_factor = a.specular_factor;\n    s.specular_color = a.specular_color;\n    s.ambient_occlusion = a.ambient_occlusion;\n}\n");
    if refl.hook("alpha") {
        out.push_str("void bmAlphaHook(inout Alpha a, Fragment f, GlobalData g)\n{\n");
        out.push_str("    const uint id = bmShaderInstanceFor(g, f.material_index, f.entity_index);\n");
        out.push_str("    if (id == 0u) { return; }\n");
        out.push_str("    bmArtistOffset = (id & 0xFFu) * 256u;\n");
        out.push_str("    alpha(a, f);\n}\n");
    }
    Ok(out)
}

fn generate_alpha_rt(shader: &ParsedShader, refl: &Reflection, features: &BTreeMap<String, bool>,
                     module: &str) -> Result<String, Diagnostic> {
    let mut out = String::new();
    out.push_str("#define BM_CUSTOM_ALPHA_HOOK 1\n");
    out.push_str(artist_structs());
    out.push_str(&format!("#include \"{module}.slang\"\n\n"));
    out.push_str(&common_artist_block(shader, refl, features, false, false)?);
    out.push_str("void bmAlphaHook(inout Alpha a, Fragment f, GlobalData g)\n{\n");
    out.push_str("    const uint id = bmShaderInstanceFor(g, f.material_index, f.entity_index);\n");
    out.push_str("    if (id == 0u) { return; }\n");
    out.push_str("    bmArtistOffset = (id & 0xFFu) * 256u;\n");
    out.push_str("    alpha(a, f);\n}\n");
    Ok(out)
}

pub fn generate(shader: &ParsedShader, refl: &Reflection, target: HookTarget,
                features: &BTreeMap<String, bool>, layers: &[MaterialLayerSpec], bound: bool)
    -> Result<String, Diagnostic> {
    let kind = shader.kind.ok_or_else(|| Diagnostic::new(1, 1, "missing 'shader_type' declaration"))?;
    let implied_surface = kind == ShaderKind::Material && target == HookTarget::Surface && !layers.is_empty();
    if !refl.hook(target.hook_name()) && !implied_surface {
        return Err(Diagnostic::new(1, 1,
            format!("shader '{}' has no {}() hook", shader.name, target.hook_name())));
    }
    match (kind, target) {
        (ShaderKind::Post, HookTarget::Post) => generate_post(shader, refl, features),
        (ShaderKind::Spatial | ShaderKind::Material, HookTarget::Vertex) => generate_vertex(shader, refl, features, bound),
        (ShaderKind::Spatial | ShaderKind::Material, HookTarget::Shadow) => generate_shadow(shader, refl, features, bound),
        (ShaderKind::Spatial | ShaderKind::Material, HookTarget::Surface) => generate_surface(shader, refl, features, layers),
        (ShaderKind::Spatial | ShaderKind::Material, HookTarget::Alpha) => generate_alpha(shader, refl, features),
        _ => Err(Diagnostic::new(1, 1,
            format!("{}() is not valid in a '{}' shader", target.hook_name(), kind.as_str()))),
    }
}

pub fn generate_wrapped(shader: &ParsedShader, refl: &Reflection, target: HookTarget,
                        features: &BTreeMap<String, bool>, layers: &[MaterialLayerSpec],
                        wrap: &str, bound: bool) -> Result<String, Diagnostic> {
    let kind = shader.kind.ok_or_else(|| Diagnostic::new(1, 1, "missing 'shader_type' declaration"))?;
    let implied_surface = kind == ShaderKind::Material && target == HookTarget::Surface && !layers.is_empty();
    if !refl.hook(target.hook_name()) && !implied_surface {
        return Err(Diagnostic::new(1, 1,
            format!("shader '{}' has no {}() hook", shader.name, target.hook_name())));
    }
    match (kind, target) {
        (ShaderKind::Spatial | ShaderKind::Material, HookTarget::Alpha) => {
            let _ = bound;
            generate_alpha_rt(shader, refl, features, wrap)
        }
        (ShaderKind::Spatial | ShaderKind::Material, HookTarget::Surface) => {
            let _ = bound;
            generate_surface_wrapped(shader, refl, features, layers, wrap)
        }
        (ShaderKind::Spatial | ShaderKind::Material, HookTarget::Vertex) if wrap == "displace" => {
            let _ = bound;
            generate_displace(shader, refl, features)
        }
        _ => Err(Diagnostic::new(1, 1,
            format!("--wrap is not supported for {}()", target.hook_name()))),
    }
}


#[derive(Clone, Copy)]
pub struct Member<'a> {
    pub shader: &'a ParsedShader,
    pub refl: &'a Reflection,
    pub features: &'a BTreeMap<String, bool>,
    pub layers: &'a [MaterialLayerSpec],
}

fn collection_macro_name(slot: usize, name: &str) -> String {
    format!("BM_U_{}_{}", slot, name)
}

fn collection_feature_name(slot: usize, name: &str) -> String {
    format!("BM_F_{}_{}", slot, name)
}

fn write_collection_members(out: &mut String, members: &[Member<'_>], with_layers: bool) -> Result<(), Diagnostic> {
    for (slot, member) in members.iter().enumerate() {
        for u in &member.refl.uniforms {
            let base = u.offset.unwrap_or(0) / 4;
            let macro_name = collection_macro_name(slot, &u.name);
            if u.ty.is_sampler() {
                out.push_str(&format!("#define {} (BM_ARTIST_PARAM_UINT({}))\n", macro_name, base));
                continue;
            }
            let expr = match u.ty {
                UniformType::Float => format!("BM_ARTIST_PARAM({})", base),
                UniformType::Int => format!("BM_ARTIST_PARAM_INT({})", base),
                UniformType::Uint => format!("BM_ARTIST_PARAM_UINT({})", base),
                UniformType::Bool => format!("(BM_ARTIST_PARAM_UINT({}) != 0u)", base),
                UniformType::Vec2 => format!("float2(BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}))", base, base + 1),
                UniformType::Vec3 => format!(
                    "float3(BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}))",
                    base, base + 1, base + 2
                ),
                UniformType::Vec4 => format!(
                    "float4(BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}), BM_ARTIST_PARAM({}))",
                    base, base + 1, base + 2, base + 3
                ),
                UniformType::Mat3 => format!(
                    "float3x3({})",
                    (0..9).map(|c| format!("BM_ARTIST_PARAM({})", base + c)).collect::<Vec<_>>().join(", ")
                ),
                UniformType::Mat4 => format!(
                    "float4x4({})",
                    (0..16).map(|c| format!("BM_ARTIST_PARAM({})", base + c)).collect::<Vec<_>>().join(", ")
                ),
                UniformType::Sampler2D | UniformType::SamplerCube => unreachable!(),
            };
            out.push_str(&format!("#define {} ({})\n", macro_name, expr));
        }
    }
    if with_layers {
        for (slot, member) in members.iter().enumerate() {
            if !member.layers.is_empty() {
                let root = format!("BM_P{}", slot);
                emit_layer_macros(out, member.layers, &root)?;
            }
        }
    }
    out.push('\n');
    for (slot, member) in members.iter().enumerate() {
        out.push_str(&format!("namespace bm_program_{} {{\n", slot));
        for feature in &member.shader.features {
            let enabled = member.features.get(&feature.name).copied().unwrap_or(feature.default);
            out.push_str(&format!(
                "static const bool {} = {};\n",
                collection_feature_name(slot, &feature.name),
                enabled
            ));
        }
        let mut map: BTreeMap<&str, String> = BTreeMap::new();
        for u in &member.refl.uniforms {
            map.insert(u.name.as_str(), collection_macro_name(slot, &u.name));
        }
        for f in &member.shader.features {
            map.insert(f.name.as_str(), collection_feature_name(slot, &f.name));
        }
        let body = rewrite_body_with_map(&member.shader.body, &map);
        out.push_str(&body);
        out.push('\n');
        if with_layers && !member.layers.is_empty() {
            let root = format!("BM_P{}", slot);
            write_layer_namespaces(out, member.layers, &root, "layer", "blend", member.features);
            write_apply_layers(out, member.layers, "bmApplyLayers", "layer", "blend");
            out.push('\n');
        }
        out.push_str("}\n\n");
    }
    Ok(())
}

fn rewrite_body_with_map(body: &str, map: &BTreeMap<&str, String>) -> String {
    let mut out = String::with_capacity(body.len() + 64);
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&body[start..i]);
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push_str(&body[start..i]);
            continue;
        }
        if b == b'"' {
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push_str(&body[start..i]);
            continue;
        }
        if b == b'_' || b.is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i] == b'_' || bytes[i].is_ascii_alphanumeric()) {
                i += 1;
            }
            let ident = &body[start..i];
            let mut member = false;
            let mut back = start;
            while back > 0 {
                let prev = bytes[back - 1];
                if prev == b' ' || prev == b'\t' || prev == b'\r' || prev == b'\n' {
                    back -= 1;
                    continue;
                }
                member = prev == b'.';
                break;
            }
            if !member {
                if let Some(replacement) = map.get(ident) {
                    out.push_str(replacement);
                    continue;
                }
            }
            out.push_str(ident);
            continue;
        }
        let ch = body[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn write_collection_common(out: &mut String, members: &[Member<'_>], with_layers: bool) -> Result<(), Diagnostic> {
    out.push_str(alias_preamble());
    out.push_str("static float bmArtistTimeOffset = 0.0;\n");
    out.push_str("static uint bmArtistOffset = 0u;\n");
    out.push_str(builtin_macros());
    out.push_str("#define BM_ARTIST_PARAM(i) bmLoadArtistParam(pc.artist_params_slot, bmArtistOffset + (i))\n");
    out.push_str("#define BM_ARTIST_PARAM_INT(i) bmLoadArtistParamInt(pc.artist_params_slot, bmArtistOffset + (i))\n");
    out.push_str("#define BM_ARTIST_PARAM_UINT(i) bmLoadArtistParamUint(pc.artist_params_slot, bmArtistOffset + (i))\n");
    let any_sampler = members.iter().any(|m| {
        m.refl.uniforms.iter().any(|u| u.ty.is_sampler())
            || (with_layers && layers_have_sampler(m.layers))
    });
    if any_sampler {
        out.push_str("float4 bmArtistSample2D(uint slot, float2 uv) { return tex[NonUniformResourceIndex(slot)].SampleLevel(smp[NonUniformResourceIndex(pc.artist_sampler_slot)], uv, 0.0); }\n");
        out.push_str("float4 bmArtistSample2DLod(uint slot, float2 uv, float lod) { return tex[NonUniformResourceIndex(slot)].SampleLevel(smp[NonUniformResourceIndex(pc.artist_sampler_slot)], uv, lod); }\n");
        out.push_str("float4 bmArtistSampleCube(uint slot, float3 dir) { return texCube[NonUniformResourceIndex(slot)].SampleLevel(smp[NonUniformResourceIndex(pc.artist_sampler_slot)], dir, 0.0); }\n");
        out.push_str("float4 bmArtistSampleCubeLod(uint slot, float3 dir, float lod) { return texCube[NonUniformResourceIndex(slot)].SampleLevel(smp[NonUniformResourceIndex(pc.artist_sampler_slot)], dir, lod); }\n");
        out.push_str("#define texture(slot, uv) bmArtistSample2D(uint(slot), uv)\n");
        out.push_str("#define texture_lod(slot, uv, lod) bmArtistSample2DLod(uint(slot), uv, lod)\n");
        out.push_str("#define texture_cube(slot, dir) bmArtistSampleCube(uint(slot), dir)\n");
        out.push_str("#define texture_cube_lod(slot, dir, lod) bmArtistSampleCubeLod(uint(slot), dir, lod)\n");
        out.push_str("float bmParallaxHeight(uint slot, float2 uv, float lod, float contrast) { return saturate((texture_lod(slot, uv, lod).r - 0.5) * contrast + 0.5); }\n");
        out.push_str("float2 bmParallaxOcclusion(uint heightSlot, float2 uv, float3 viewTS, float heightScale, float minSteps, float maxSteps, float lod, float heightContrast, out float heightOut) {\n");
        out.push_str("    const float vz = max(abs(viewTS.z), 0.12);\n");
        out.push_str("    const float grazeFade = smoothstep(0.12, 0.45, abs(viewTS.z));\n");
        out.push_str("    const float scaledHeight = heightScale * grazeFade;\n");
        out.push_str("    float2 ray = -viewTS.xy / vz * scaledHeight;\n");
        out.push_str("    const float maxRay = abs(scaledHeight) * 2.5;\n");
        out.push_str("    const float rayLen = length(ray);\n");
        out.push_str("    if (rayLen > maxRay && rayLen > 1e-6) { ray *= maxRay / rayLen; }\n");
        out.push_str("    const int steps = int(clamp(lerp(maxSteps, minSteps, saturate(abs(viewTS.z))), 1.0, 32.0) + 0.5);\n");
        out.push_str("    float h0 = bmParallaxHeight(heightSlot, uv, lod, heightContrast);\n");
        out.push_str("    if (1.0 - h0 <= 0.001) { heightOut = h0; return uv; }\n");
        out.push_str("    float prevD = 0.0;\n    float d = 0.0;\n    float2 cur = uv;\n    float h = h0;\n");
        out.push_str("    for (int i = 0; i < 32; ++i) {\n");
        out.push_str("        if (i >= steps) { break; }\n");
        out.push_str("        prevD = d;\n        d += 1.0 / float(steps);\n");
        out.push_str("        cur = uv + ray * d;\n        h = bmParallaxHeight(heightSlot, cur, lod, heightContrast);\n");
        out.push_str("        if (d >= 1.0 - h) { break; }\n    }\n");
        out.push_str("    float lo = prevD;\n    float hi = d;\n");
        out.push_str("    for (int j = 0; j < 4; ++j) {\n");
        out.push_str("        float mid = (lo + hi) * 0.5;\n        float2 mc = uv + ray * mid;\n");
        out.push_str("        float mh = bmParallaxHeight(heightSlot, mc, lod, heightContrast);\n");
        out.push_str("        if (mid >= 1.0 - mh) { hi = mid; } else { lo = mid; }\n    }\n");
        out.push_str("    cur = uv + ray * hi;\n    heightOut = bmParallaxHeight(heightSlot, cur, lod, heightContrast);\n    return cur;\n}\n");
    }
    write_collection_members(out, members, with_layers)?;
    Ok(())
}

fn write_collection_vertex_hook(out: &mut String, members: &[Member<'_>], slot: usize,
                                 prev: bool) {
    let member = &members[slot];
    if !member.refl.hook("vertex") {
        return;
    }
    if !prev {
        out.push_str("        {\n");
        out.push_str("            bmArtistTimeOffset = 0.0;\n");
        out.push_str("            Vertex v;\n            v.world_pos = worldPos;\n            v.local_pos = localPos;\n");
        out.push_str("            v.normal = normal;\n            v.uv = uv;\n");
        out.push_str(&format!("            bm_program_{}::vertex(v);\n", slot));
        out.push_str("            worldPos = v.world_pos;\n            normal = v.normal;\n");
        out.push_str("            bmArtistTimeOffset = 0.0;\n        }\n");
    } else {
        out.push_str("        {\n");
        out.push_str("            bmArtistTimeOffset = -bmLoadGlobals(pc.globals).delta_time;\n");
        out.push_str("            Vertex v;\n            v.world_pos = worldPos;\n            v.local_pos = localPos;\n");
        out.push_str("            v.normal = float3(0.0, 1.0, 0.0);\n            v.uv = uv;\n");
        out.push_str(&format!("            bm_program_{}::vertex(v);\n", slot));
        out.push_str("            worldPos = v.world_pos;\n");
        out.push_str("            bmArtistTimeOffset = 0.0;\n        }\n");
    }
}

fn write_collection_vertex_dispatch(out: &mut String, members: &[Member<'_>], material_count: usize,
                                    fallback: bool, prev: bool) {
    if !prev {
        out.push_str("void bmVertexHook(inout float3 worldPos, float3 localPos, inout float3 normal, float2 uv,\n");
        out.push_str("                  uint materialIndex, uint entityIndex, GlobalData g)\n{\n");
    } else {
        out.push_str("void bmVertexHookPrev(inout float3 worldPos, float3 localPos, float2 uv,\n");
        out.push_str("                   uint materialIndex, uint entityIndex, GlobalData g)\n{\n");
    }
    out.push_str("    const uint entry = bmShaderInstanceFor(g, materialIndex, entityIndex);\n");
    out.push_str("    const uint block = entry & 0xFFu;\n");
    out.push_str("    const uint prog = entry >> 8u;\n");
    out.push_str("    if (block == 0u) {\n");
    if fallback {
        let fallback_slot = material_count;
        out.push_str("        bmArtistOffset = pc.artist_params_offset;\n");
        write_collection_vertex_hook(out, members, fallback_slot, prev);
    }
    out.push_str("        return;\n    }\n");
    out.push_str("    bmArtistOffset = block * 256u;\n");
    out.push_str("    switch (prog) {\n");
    for slot in 0..material_count {
        if members[slot].refl.hook("vertex") {
            out.push_str(&format!("    case {}u:\n", slot));
            write_collection_vertex_hook(out, members, slot, prev);
            out.push_str("        break;\n");
        } else if fallback {
            out.push_str(&format!("    case {}u:\n", slot));
            out.push_str("        bmArtistOffset = pc.artist_params_offset;\n");
            write_collection_vertex_hook(out, members, material_count, prev);
            out.push_str("        break;\n");
        } else {
            out.push_str(&format!("    case {}u:\n        break;\n", slot));
        }
    }
    out.push_str("    default: break;\n    }\n");
    out.push_str("    bmArtistOffset = 0u;\n}\n");
}

fn write_collection_alpha_dispatch(out: &mut String, members: &[Member<'_>], material_count: usize) {
    out.push_str("void bmAlphaHook(inout Alpha a, Fragment f, GlobalData g)\n{\n");
    out.push_str("    const uint entry = bmShaderInstanceFor(g, f.material_index, f.entity_index);\n");
    out.push_str("    const uint block = entry & 0xFFu;\n");
    out.push_str("    const uint prog = entry >> 8u;\n");
    out.push_str("    if (block == 0u) { return; }\n");
    out.push_str("    bmArtistOffset = block * 256u;\n");
    out.push_str("    switch (prog) {\n");
    for slot in 0..material_count {
        if members[slot].refl.hook("alpha") {
            out.push_str(&format!("    case {}u:\n        bm_program_{}::alpha(a, f);\n        break;\n", slot, slot));
        } else {
            out.push_str(&format!("    case {}u:\n        break;\n", slot));
        }
    }
    out.push_str("    default: break;\n    }\n");
    out.push_str("    bmArtistOffset = 0u;\n}\n");
}

fn write_collection_surface_dispatch(out: &mut String, members: &[Member<'_>]) {
    out.push_str("void bmSurfaceHook(inout SurfaceSample s, TriangleGeometry geo, GlobalData g)\n{\n");
    out.push_str("    Surface a;\n");
    out.push_str("    a.albedo = s.albedo;\n    a.roughness = s.roughness;\n");
    out.push_str("    a.metalness = s.metalness;\n    a.emission = s.emissive;\n");
    out.push_str("    a.normal = s.normal;\n    a.alpha = s.alpha;\n    a.ior = s.ior;\n");
    out.push_str("    a.transmission = s.transmission;\n    a.clearcoat = s.clearcoat;\n");
    out.push_str("    a.clearcoat_roughness = s.clearcoat_roughness;\n");
    out.push_str("    a.clearcoat_normal = s.clearcoat_normal;\n    a.thickness = s.thickness;\n");
    out.push_str("    a.attenuation_distance = s.attenuation_distance;\n");
    out.push_str("    a.attenuation_color = s.attenuation_color;\n");
    out.push_str("    a.specular_factor = s.specular_factor;\n    a.specular_color = s.specular_color;\n    a.ambient_occlusion = s.ambient_occlusion;\n");
    out.push_str("    Fragment f;\n    f.world_pos = geo.worldPos;\n");
    out.push_str("    f.view_dir = normalize(g.camera.position - geo.worldPos);\n");
    out.push_str("    f.uv = geo.uv;\n    f.color = geo.color;\n    f.uv_ddx = geo.uvDdx;\n    f.uv_ddy = geo.uvDdy;\n    f.world_pos_ddx = geo.worldPosDdx;\n    f.world_pos_ddy = geo.worldPosDdy;\n    f.pixel_world_size = max(length(geo.worldPosDdx), length(geo.worldPosDdy));\n    f.normal = geo.worldNormal;\n    f.geometric_normal = geo.geometricNormal;\n    f.tangent = geo.tangent;\n    f.bitangent = geo.bitangent;\n");
    out.push_str("    f.material_index = geo.materialIndex;\n    f.entity_index = geo.entityIndex;\n");
    out.push_str("    const uint entry = bmShaderInstanceFor(g, geo.materialIndex, geo.entityIndex);\n");
    out.push_str("    const uint block = entry & 0xFFu;\n");
    out.push_str("    const uint prog = entry >> 8u;\n");
    out.push_str("    if (block != 0u) {\n");
    out.push_str("        bmArtistOffset = block * 256u;\n");
    out.push_str("        switch (prog) {\n");
    for (slot, member) in members.iter().enumerate() {
        let has_surface = member.refl.hook("surface");
        let has_layers = !member.layers.is_empty();
        if has_surface || has_layers {
            out.push_str(&format!("        case {}u:\n", slot));
            if has_surface {
                out.push_str(&format!("            bm_program_{}::surface(a, f);\n", slot));
            }
            if has_layers {
                out.push_str(&format!("            bm_program_{}::bmApplyLayers(a, f);\n", slot));
            }
            out.push_str("            break;\n");
        } else {
            out.push_str(&format!("        case {}u:\n            break;\n", slot));
        }
    }
    out.push_str("        default: break;\n        }\n");
    out.push_str("        bmArtistOffset = 0u;\n    }\n");
    out.push_str("    s.albedo = a.albedo;\n    s.roughness = a.roughness;\n");
    out.push_str("    s.metalness = a.metalness;\n    s.emissive = a.emission;\n");
    out.push_str("    s.normal = a.normal;\n    s.alpha = a.alpha;\n    s.ior = a.ior;\n");
    out.push_str("    s.transmission = a.transmission;\n    s.clearcoat = a.clearcoat;\n");
    out.push_str("    s.clearcoat_roughness = a.clearcoat_roughness;\n");
    out.push_str("    s.clearcoat_normal = a.clearcoat_normal;\n    s.thickness = a.thickness;\n");
    out.push_str("    s.attenuation_distance = a.attenuation_distance;\n");
    out.push_str("    s.attenuation_color = a.attenuation_color;\n");
    out.push_str("    s.specular_factor = a.specular_factor;\n    s.specular_color = a.specular_color;\n    s.ambient_occlusion = a.ambient_occlusion;\n}\n");
}

pub fn generate_collection(members: &[Member<'_>], target: HookTarget, wrap: Option<&str>,
                           fallback_vertex: bool) -> Result<String, Diagnostic> {
    if members.is_empty() {
        return Err(Diagnostic::new(1, 1, "shader collection is empty"));
    }
    let slot_count = if fallback_vertex { members.len().saturating_sub(1) } else { members.len() };
    if fallback_vertex && members.len() < 2 {
        return Err(Diagnostic::new(1, 1, "shader collection has no material programs"));
    }
    let any_alpha = members.iter().any(|m| m.refl.hook("alpha"));
    for member in members {
        if !matches!(member.shader.kind, Some(ShaderKind::Spatial) | Some(ShaderKind::Material)) {
            return Err(Diagnostic::new(1, 1, "collection members must be spatial or material shaders"));
        }
    }
    let mut out = String::new();
    match target {
        HookTarget::Surface => {
            out.push_str("#define BM_CUSTOM_SURFACE_HOOK 1\n");
            if any_alpha {
                out.push_str("#define BM_CUSTOM_ALPHA_HOOK 1\n");
            }
            out.push_str(artist_structs());
            if let Some(module) = wrap {
                out.push_str(&format!("#include \"{module}.slang\"\n\n"));
            } else {
                out.push_str("#include \"shade_opaque.slang\"\n\n");
            }
            write_collection_common(&mut out, members, true)?;
            write_collection_surface_dispatch(&mut out, members);
            if any_alpha {
                write_collection_alpha_dispatch(&mut out, members, slot_count);
            }
        }
        HookTarget::Alpha => {
            out.push_str("#define BM_CUSTOM_ALPHA_HOOK 1\n");
            let rt_wrap = wrap.is_some();
            if !rt_wrap && members.iter().any(|m| m.refl.hook("vertex")) {
                out.push_str("#define BM_CUSTOM_VERTEX_HOOK 1\n");
            }
            out.push_str(artist_structs());
            if let Some(module) = wrap {
                out.push_str(&format!("#include \"{module}.slang\"\n\n"));
            } else {
                out.push_str("#include \"draw_visbuffer.slang\"\n\n");
            }
            write_collection_common(&mut out, members, false)?;
            if !rt_wrap && members.iter().any(|m| m.refl.hook("vertex")) {
                write_collection_vertex_dispatch(&mut out, members, slot_count, fallback_vertex, false);
                write_collection_vertex_dispatch(&mut out, members, slot_count, fallback_vertex, true);
            }
            write_collection_alpha_dispatch(&mut out, members, slot_count);
        }
        HookTarget::Vertex => {
            out.push_str("#define BM_CUSTOM_VERTEX_HOOK 1\n");
            let displace = wrap == Some("displace");
            if displace {
                out.push_str("#include \"displace_vertices.slang\"\n\n");
            } else {
                out.push_str("#include \"draw_visbuffer.slang\"\n\n");
            }
            out.push_str(artist_structs());
            out.push('\n');
            write_collection_common(&mut out, members, false)?;
            write_collection_vertex_dispatch(&mut out, members, slot_count, fallback_vertex, false);
            if !displace {
                write_collection_vertex_dispatch(&mut out, members, slot_count, fallback_vertex, true);
            }
        }
        HookTarget::Shadow => {
            out.push_str("#define BM_CUSTOM_VERTEX_HOOK 1\n");
            out.push_str("#include \"draw_shadow_depth.slang\"\n\n");
            out.push_str(artist_structs());
            out.push('\n');
            write_collection_common(&mut out, members, false)?;
            write_collection_vertex_dispatch(&mut out, members, slot_count, fallback_vertex, false);
            out.push_str("void bmVertexHookPrev(inout float3 worldPos, float3 localPos, float2 uv,\n");
            out.push_str("                   uint materialIndex, uint entityIndex, GlobalData g)\n{\n}\n");
        }
        HookTarget::Post => {
            return Err(Diagnostic::new(1, 1, "collections do not support post shaders"));
        }
    }
    if let Some(module) = wrap {
        let ok = match target {
            HookTarget::Alpha => true,
            HookTarget::Surface => matches!(module, "reflection" | "pgi_trace" | "forward_glass"),
            HookTarget::Vertex => module == "displace",
            _ => false,
        };
        if !ok {
            return Err(Diagnostic::new(1, 1, "--wrap is not supported for this hook"));
        }
    }
    Ok(out)
}
