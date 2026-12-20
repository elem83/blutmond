use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Debug)]
pub struct CompileOptions {
    pub slangc: Option<PathBuf>,
    pub engine_shaders: PathBuf,
    pub source_dir: PathBuf,
    pub defines: Vec<String>,
    pub cache_dir: Option<PathBuf>,
    pub validate: bool,
}

impl CompileOptions {
    pub fn new(source_dir: PathBuf) -> Self {
        Self {
            slangc: None,
            engine_shaders: default_engine_shaders(),
            source_dir,
            defines: Vec::new(),
            cache_dir: None,
            validate: true,
        }
    }
}

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub fn default_engine_shaders() -> PathBuf {
    if let Ok(dir) = env::var("BLUTMOND_SHADER_SRC") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    repo_root().join("shaders")
}

pub fn resolve_slangc(explicit: Option<&Path>) -> String {
    if let Some(path) = explicit {
        return path.to_string_lossy().into_owned();
    }
    if let Ok(path) = env::var("SLANGC") {
        if !path.is_empty() {
            return path;
        }
    }
    let tools = repo_root().join("build/_tools");
    if let Ok(entries) = fs::read_dir(&tools) {
        let mut candidates: Vec<PathBuf> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path().join("bin/slangc"))
            .filter(|p| p.is_file())
            .collect();
        candidates.sort();
        if let Some(found) = candidates.pop() {
            return found.to_string_lossy().into_owned();
        }
    }
    "slangc".to_string()
}

pub fn default_cache_dir() -> PathBuf {
    if let Ok(dir) = env::var("BLUTMOND_SHADER_CACHE") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    env::temp_dir().join("blutmond_shader_cache")
}

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

fn fnv_bytes(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn fnv_str(hash: &mut u64, text: &str) {
    fnv_bytes(hash, text.as_bytes());
}

fn extract_include(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    if !trimmed.starts_with("#include") {
        return None;
    }
    let rest = trimmed["#include".len()..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let end = rest[1..].find('"')?;
    Some(&rest[1..1 + end])
}

fn resolve_include(include: &str, current_parent: &Path, opts: &CompileOptions) -> Option<PathBuf> {
    let local = current_parent.join(include);
    if local.is_file() {
        return Some(local);
    }
    let engine = opts.engine_shaders.join(include);
    if engine.is_file() {
        return Some(engine);
    }
    let source = opts.source_dir.join(include);
    if source.is_file() {
        return Some(source);
    }
    None
}

fn hash_file_tree(hash: &mut u64, path: &Path, opts: &CompileOptions, visited: &mut BTreeSet<PathBuf>,
                  depth: usize) {
    if depth > 32 {
        return;
    }
    let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    if !visited.insert(canonical) {
        return;
    }
    let Ok(bytes) = fs::read(path) else {
        return;
    };
    fnv_str(hash, &path.to_string_lossy());
    fnv_bytes(hash, &(bytes.len() as u64).to_le_bytes());
    fnv_bytes(hash, &bytes);
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return;
    };
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    for line in text.lines() {
        if let Some(include) = extract_include(line) {
            if let Some(dep) = resolve_include(include, parent, opts) {
                hash_file_tree(hash, &dep, opts, visited, depth + 1);
            }
        }
    }
}

fn compute_cache_key(generated: &str, opts: &CompileOptions, slangc: &str) -> u64 {
    let mut hash = FNV_OFFSET;
    fnv_str(&mut hash, "blutmond-shaderc-v1");
    fnv_str(&mut hash, generated);
    let mut defines = opts.defines.clone();
    defines.sort();
    for define in &defines {
        fnv_str(&mut hash, define);
    }
    fnv_str(&mut hash, slangc);
    if let Ok(output) = Command::new(slangc).arg("-v").output() {
        fnv_bytes(&mut hash, &output.stdout);
        fnv_bytes(&mut hash, &output.stderr);
    }
    let mut visited = BTreeSet::new();
    for line in generated.lines() {
        if let Some(include) = extract_include(line) {
            if let Some(dep) = resolve_include(include, &opts.source_dir, opts) {
                hash_file_tree(&mut hash, &dep, opts, &mut visited, 0);
            }
        }
    }
    hash
}

fn run_tool(program: &str, args: &[String]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("could not start '{program}': {e}"))?;
    let mut text = String::new();
    text.push_str(&String::from_utf8_lossy(&output.stdout));
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    if output.status.success() {
        Ok(text)
    } else {
        Err(text)
    }
}

fn validate_spirv(spv: &Path) -> Result<(), String> {
    let tool = env::var("SPIRV_VAL").unwrap_or_else(|_| "spirv-val".to_string());
    let args = vec![
        "--target-env".to_string(),
        "vulkan1.3".to_string(),
        "--scalar-block-layout".to_string(),
        spv.to_string_lossy().into_owned(),
    ];
    match Command::new(&tool).args(&args).output() {
        Ok(output) if output.status.success() => Ok(()),
        Ok(output) => {
            let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&output.stderr));
            Err(format!("spirv-val failed for '{}':\n{}", spv.display(), text))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("could not start '{tool}': {e}")),
    }
}

pub fn compile_generated(generated: &str, opts: &CompileOptions) -> Result<Vec<u8>, String> {
    let slangc = resolve_slangc(opts.slangc.as_deref());
    let key = compute_cache_key(generated, opts, &slangc);
    let cache_dir = opts.cache_dir.clone().unwrap_or_else(default_cache_dir);
    fs::create_dir_all(&cache_dir)
        .map_err(|e| format!("shader cache: cannot create '{}': {e}", cache_dir.display()))?;
    let source_path = cache_dir.join(format!("{key:016x}.slang"));
    let spv_path = cache_dir.join(format!("{key:016x}.spv"));

    if !spv_path.is_file() || fs::metadata(&spv_path).map(|m| m.len() == 0).unwrap_or(true) {
        let _ = fs::remove_file(&spv_path);
        fs::write(&source_path, generated)
            .map_err(|e| format!("shader cache: cannot write '{}': {e}", source_path.display()))?;
        let mut args = vec![
            source_path.to_string_lossy().into_owned(),
            "-target".to_string(),
            "spirv".to_string(),
            "-profile".to_string(),
            "spirv_1_6".to_string(),
            "-capability".to_string(),
            "spvMeshShadingEXT".to_string(),
            "-capability".to_string(),
            "spvRayQueryKHR".to_string(),
            "-capability".to_string(),
            "spvInt64Atomics".to_string(),
            "-fvk-use-entrypoint-name".to_string(),
            "-fvk-use-scalar-layout".to_string(),
            "-O2".to_string(),
            "-I".to_string(),
            opts.engine_shaders.to_string_lossy().into_owned(),
            "-I".to_string(),
            opts.source_dir.to_string_lossy().into_owned(),
        ];
        for define in &opts.defines {
            args.push(format!("-D{define}"));
        }
        args.push("-o".to_string());
        args.push(spv_path.to_string_lossy().into_owned());
        if let Err(output) = run_tool(&slangc, &args) {
            let _ = fs::remove_file(&spv_path);
            return Err(format!(
                "slangc failed (generated source kept at '{}'):\n{output}",
                source_path.display()
            ));
        }
        if !spv_path.is_file() {
            return Err(format!("slangc produced no output at '{}'", spv_path.display()));
        }
        if opts.validate {
            if let Err(err) = validate_spirv(&spv_path) {
                let _ = fs::remove_file(&spv_path);
                return Err(err);
            }
        }
    }
    fs::read(&spv_path).map_err(|e| format!("shader cache: cannot read '{}': {e}", spv_path.display()))
}
