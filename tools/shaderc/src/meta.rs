use std::fs;
use std::io;
use std::path::Path;

use crate::reflect::{Reflection, ReflectedUniform};
use crate::source::{ShaderKind, UniformType};

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_str(out: &mut Vec<u8>, value: &str) {
    push_u32(out, value.len() as u32);
    out.extend_from_slice(value.as_bytes());
}

fn push_opt_str(out: &mut Vec<u8>, value: Option<&str>) {
    match value {
        Some(text) => push_str(out, text),
        None => push_u32(out, u32::MAX),
    }
}

fn type_code(ty: UniformType) -> u8 {
    match ty {
        UniformType::Float => 0,
        UniformType::Int => 1,
        UniformType::Uint => 2,
        UniformType::Bool => 3,
        UniformType::Vec2 => 4,
        UniformType::Vec3 => 5,
        UniformType::Vec4 => 6,
        UniformType::Mat3 => 7,
        UniformType::Mat4 => 8,
        UniformType::Sampler2D => 9,
        UniformType::SamplerCube => 10,
    }
}

fn render_mode_mask(refl: &Reflection) -> u32 {
    let mut mask = 0u32;
    for mode in &refl.render_modes {
        mask |= match mode.as_str() {
            "unlit" => 1,
            "masked" => 2,
            "translucent" => 4,
            "additive" => 8,
            "two_sided" => 16,
            "depth_write" => 32,
            "no_shadow" => 64,
            _ => 0,
        };
    }
    mask
}

fn hook_mask(refl: &Reflection) -> u32 {
    let mut mask = 0u32;
    for hook in &refl.hooks {
        mask |= match hook.as_str() {
            "post_process" => 1,
            "vertex" => 2,
            "surface" => 4,
            "alpha" => 8,
            _ => 0,
        };
    }
    mask
}

fn write_uniform(out: &mut Vec<u8>, u: &ReflectedUniform) {
    push_str(out, &u.name);
    out.push(type_code(u.ty));
    out.push(u.components as u8);
    out.extend_from_slice(&0u16.to_le_bytes());
    push_u32(out, u.offset.unwrap_or(u32::MAX));
    push_u32(out, u.default.len() as u32);
    for value in &u.default {
        out.extend_from_slice(&value.to_le_bytes());
    }
    push_opt_str(out, u.hint.as_deref());
}

pub fn encode_reflection(refl: &Reflection) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"BMREFL01");
    push_u32(&mut out, 2);
    push_u32(&mut out, match refl.kind {
        ShaderKind::Post => 0,
        ShaderKind::Spatial => 1,
        ShaderKind::Material => 1,
        ShaderKind::MaterialLayer => 2,
        ShaderKind::MaterialLayerBlend => 3,
    });
    push_u32(&mut out, refl.max_param_bytes);
    push_u32(&mut out, refl.param_size);
    push_u32(&mut out, hook_mask(refl));
    push_u32(&mut out, render_mode_mask(refl));
    push_str(&mut out, &refl.name);
    push_u32(&mut out, refl.features.len() as u32);
    for feature in &refl.features {
        push_str(&mut out, &feature.name);
        out.push(if feature.default { 1 } else { 0 });
        out.extend_from_slice(&[0, 0, 0]);
    }
    push_u32(&mut out, refl.uniforms.len() as u32);
    for uniform in &refl.uniforms {
        write_uniform(&mut out, uniform);
    }
    out
}

pub fn write_reflection(refl: &Reflection, path: &Path) -> io::Result<()> {
    fs::write(path, encode_reflection(refl))
}
