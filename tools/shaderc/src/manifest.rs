use std::collections::BTreeMap;

use crate::generate::HookTarget;
use crate::reflect::Reflection;

#[derive(Clone, Debug)]
pub struct VariantKey {
    pub backend: String,
    pub pipeline_class: String,
    pub hdr_format: String,
    pub raster: bool,
    pub mesh: bool,
    pub features: BTreeMap<String, bool>,
}

impl VariantKey {
    pub fn canonical(&self) -> String {
        let mut out = format!(
            "backend={};pipeline={};hdr={};raster={};mesh={}",
            self.backend,
            self.pipeline_class,
            self.hdr_format,
            if self.raster { 1 } else { 0 },
            if self.mesh { 1 } else { 0 }
        );
        for (name, value) in &self.features {
            out.push_str(&format!(";feature.{}={}", name, if *value { 1 } else { 0 }));
        }
        out
    }

    pub fn hash(&self) -> u64 {
        let mut hash = 0xcbf29ce484222325u64;
        for b in self.canonical().as_bytes() {
            hash ^= u64::from(*b);
            hash = hash.wrapping_mul(0x100000001b3u64);
        }
        hash
    }

    pub fn id(&self) -> String {
        format!("{:016x}", self.hash())
    }
}

pub fn feature_combinations(shader: &crate::source::ParsedShader,
                            pinned: &BTreeMap<String, bool>) -> Vec<BTreeMap<String, bool>> {
    let mut base = BTreeMap::new();
    let mut free = Vec::new();
    for feature in &shader.features {
        if let Some(value) = pinned.get(&feature.name).copied() {
            base.insert(feature.name.clone(), value);
        } else {
            base.insert(feature.name.clone(), feature.default);
            free.push(feature.name.clone());
        }
    }
    if free.len() > 8 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for mask in 0..(1usize << free.len()) {
        let mut values = base.clone();
        for (bit, name) in free.iter().enumerate() {
            values.insert(name.clone(), (mask & (1 << bit)) != 0);
        }
        out.push(values);
    }
    out
}

pub fn manifest_json(entries: &[ManifestEntry], refl: &Reflection, shader_name: &str) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("  \"shader\": \"{}\",\n", shader_name));
    out.push_str(&format!("  \"reflection\": {},\n", refl.to_json()));
    out.push_str("  \"variants\": [\n");
    for (i, entry) in entries.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        out.push_str(&format!(
            "    {{\"key\": \"{}\", \"key_hash\": \"{:016x}\", \"hook\": \"{}\", \"artifact\": \"{}\", \"features\": {{",
            entry.key.canonical(),
            entry.key.hash(),
            entry.target.as_str(),
            entry.artifact
        ));
        for (j, (name, value)) in entry.key.features.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("\"{}\": {}", name, value));
        }
        out.push_str("}, \"defines\": [");
        for (j, define) in entry.defines.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("\"{}\"", json_escape(define)));
        }
        out.push_str("]}");
    }
    out.push_str("\n  ]\n}\n");
    out
}

fn json_escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

#[derive(Clone, Debug)]
pub struct ManifestEntry {
    pub key: VariantKey,
    pub target: HookTarget,
    pub artifact: String,
    pub defines: Vec<String>,
}
