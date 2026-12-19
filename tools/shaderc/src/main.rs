use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use shaderc::compile::{default_engine_shaders, CompileOptions};
use shaderc::generate::{generate, generate_collection, generate_wrapped, HookTarget, Member};
use shaderc::manifest::{manifest_json, ManifestEntry, VariantKey};
use shaderc::material::{self, MaterialLayerSpec};
use shaderc::reflect::{reflect, Reflection};
use shaderc::source::{self, ParsedShader, ShaderKind};

struct Cli {
    command: String,
    files: Vec<String>,
    engine_shaders: PathBuf,
    slangc: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    features: Vec<String>,
    defines: Vec<String>,
    hook: Option<String>,
    wrap: Option<String>,
    bound: bool,
    fallback_vertex: bool,
    collection: bool,
    members: Vec<String>,
    out: Option<PathBuf>,
    meta: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    backend: String,
    pipeline: String,
    hdr: String,
    raster: bool,
    mesh: bool,
    json: bool,
    validate: bool,
}

fn usage() -> &'static str {
    "shaderc: blutmond shader compiler\n\n\
     Usage:\n\
       shaderc reflect <file.slang> [--json]\n\
       shaderc check <file.slang> [options]\n\
       shaderc compile <file.slang> --out <file.spv> [options]\n\
       shaderc cook <file.slang> --out-dir <dir> [options]\n\n\
     Options:\n\
       --engine-shaders <dir>     engine shader include root\n\
       --slangc <path>            slangc executable (default: $SLANGC or build output)\n\
       --cache <dir>              compile cache directory\n\
       --feature <name[=bool]>    set a shader permutation feature\n\
       --define <NAME[=VALUE]>    extra Slang preprocessor define\n\
       --raster                   define BLUTMOND_RASTER=1\n\
       --hook <post|vertex|surface|alpha> select target hook\n\
       --wrap <engine_shader>      wrap an RT shader with the alpha hook\n\
       --bound                     bind vertex/shadow hooks to material/entity instances\n\
       --member <file.slang>       additional material program in a combined collection\n\
       --collection                compile even a single member through the collection wrapper\n\
       --fallback-vertex           last member is the global fallback vertex shader\n\
       --meta <file>               write binary reflection metadata\n\
       --backend <name>            cook variant backend (default vulkan)\n\
       --pipeline <name>           cook variant pipeline class (default standard)\n\
       --hdr <name>                cook variant HDR format (default auto)\n\
       --mesh                      mesh shader variant\n\
       --no-validate              skip spirv-val\n"
}

fn parse_cli() -> Result<Cli, String> {
    let mut args = std::env::args().skip(1);
    let command = args.next().ok_or_else(|| "missing command".to_string())?;
    if command == "--help" || command == "-h" {
        return Err(String::new());
    }
    let mut cli = Cli {
        command,
        files: Vec::new(),
        engine_shaders: default_engine_shaders(),
        slangc: None,
        cache_dir: None,
        features: Vec::new(),
        defines: Vec::new(),
        hook: None,
        wrap: None,
        bound: false,
        fallback_vertex: false,
        collection: false,
        members: Vec::new(),
        out: None,
        meta: None,
        out_dir: None,
        backend: "vulkan".to_string(),
        pipeline: "standard".to_string(),
        hdr: "auto".to_string(),
        raster: false,
        mesh: false,
        json: false,
        validate: true,
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--engine-shaders" => {
                cli.engine_shaders =
                    PathBuf::from(args.next().ok_or("--engine-shaders needs a value")?);
            }
            "--slangc" => {
                cli.slangc = Some(PathBuf::from(args.next().ok_or("--slangc needs a value")?));
            }
            "--cache" => {
                cli.cache_dir = Some(PathBuf::from(args.next().ok_or("--cache needs a value")?));
            }
            "--feature" => cli
                .features
                .push(args.next().ok_or("--feature needs a value")?),
            "--define" => cli
                .defines
                .push(args.next().ok_or("--define needs a value")?),
            "--hook" => cli.hook = Some(args.next().ok_or("--hook needs a value")?),
            "--wrap" => cli.wrap = Some(args.next().ok_or("--wrap needs a value")?),
            "--bound" => cli.bound = true,
            "--fallback-vertex" => cli.fallback_vertex = true,
            "--collection" => cli.collection = true,
            "--member" => cli.members.push(args.next().ok_or("--member needs a value")?),
            "--out" => cli.out = Some(PathBuf::from(args.next().ok_or("--out needs a value")?)),
            "--meta" => cli.meta = Some(PathBuf::from(args.next().ok_or("--meta needs a value")?)),
            "--out-dir" => {
                cli.out_dir = Some(PathBuf::from(args.next().ok_or("--out-dir needs a value")?))
            }
            "--backend" => cli.backend = args.next().ok_or("--backend needs a value")?,
            "--pipeline" => cli.pipeline = args.next().ok_or("--pipeline needs a value")?,
            "--hdr" => cli.hdr = args.next().ok_or("--hdr needs a value")?,
            "--json" => cli.json = true,
            "--raster" => {
                cli.raster = true;
                cli.defines.push("BLUTMOND_RASTER=1".to_string());
            }
            "--mesh" => cli.mesh = true,
            "--no-validate" => cli.validate = false,
            "-h" | "--help" => {
                print!("{}", usage());
                process::exit(0);
            }
            value if value.starts_with('-') => return Err(format!("unknown option '{value}'")),
            value => cli.files.push(value.to_string()),
        }
    }
    if cli.files.is_empty() {
        return Err("missing shader file".to_string());
    }
    Ok(cli)
}

fn parse_bool_value(name: &str, value: &str) -> Result<bool, String> {
    match value {
        "true" | "1" | "on" => Ok(true),
        "false" | "0" | "off" => Ok(false),
        other => Err(format!("invalid feature value '{other}' for '{name}' (expected true/false)")),
    }
}

fn feature_values(
    file: &ParsedShader,
    meta: &Reflection,
    overrides: &[String],
) -> Result<BTreeMap<String, bool>, String> {
    let mut values: BTreeMap<String, bool> = meta
        .features
        .iter()
        .map(|f| (f.name.clone(), f.default))
        .collect();
    for over in &file.feature_overrides {
        if !values.contains_key(&over.name) {
            return Err(format!(
                "shader '{}' feature_override '{}' is not declared",
                file.name, over.name
            ));
        }
        values.insert(over.name.clone(), over.value);
    }
    for raw in overrides {
        let (name, value) = match raw.split_once('=') {
            Some((name, value)) => (name, value),
            None => (raw.as_str(), "true"),
        };
        if !values.contains_key(name) {
            return Err(format!(
                "shader '{}' does not declare feature '{}'",
                file.name, name
            ));
        }
        values.insert(name.to_string(), parse_bool_value(name, value)?);
    }
    Ok(values)
}

fn feature_combinations_for(
    meta: &Reflection,
    parsed: &ParsedShader,
    cli_features: &[String],
) -> Result<Vec<BTreeMap<String, bool>>, String> {
    let mut base: BTreeMap<String, bool> = meta
        .features
        .iter()
        .map(|f| (f.name.clone(), f.default))
        .collect();
    let mut pinned = BTreeSet::new();
    for over in &parsed.feature_overrides {
        if !base.contains_key(&over.name) {
            return Err(format!(
                "shader '{}' feature_override '{}' is not declared",
                parsed.name, over.name
            ));
        }
        base.insert(over.name.clone(), over.value);
        pinned.insert(over.name.clone());
    }
    for raw in cli_features {
        let (name, value) = match raw.split_once('=') {
            Some((name, value)) => (name, value),
            None => (raw.as_str(), "true"),
        };
        if !base.contains_key(name) {
            return Err(format!(
                "shader '{}' does not declare feature '{}'",
                parsed.name, name
            ));
        }
        base.insert(name.to_string(), parse_bool_value(name, value)?);
        pinned.insert(name.to_string());
    }
    let mut free = Vec::new();
    for feature in &meta.features {
        if !pinned.contains(&feature.name) {
            free.push(feature.name.clone());
        }
    }
    if free.len() > 8 {
        return Err("too many unpinned features to cook all combinations".to_string());
    }
    let mut out = Vec::new();
    for mask in 0..(1usize << free.len()) {
        let mut values = base.clone();
        for (bit, name) in free.iter().enumerate() {
            values.insert(name.clone(), (mask & (1 << bit)) != 0);
        }
        out.push(values);
    }
    Ok(out)
}

fn write_deps(meta_path: &Path, deps: &[PathBuf]) -> Result<(), String> {
    let sidecar = PathBuf::from(format!("{}.deps", meta_path.display()));
    if let Some(parent) = sidecar.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create '{}': {e}", parent.display()))?;
        }
    }
    let mut seen = BTreeSet::new();
    let mut out = String::new();
    for dep in deps {
        let abs = fs::canonicalize(dep).unwrap_or_else(|_| dep.clone());
        let text = abs.to_string_lossy().into_owned();
        if seen.insert(text.clone()) {
            out.push_str(&text);
            out.push('\n');
        }
    }
    fs::write(&sidecar, out)
        .map_err(|e| format!("cannot write '{}': {e}", sidecar.display()))
}

fn compile_options(cli: &Cli, source_dir: &Path) -> CompileOptions {
    let mut opts = CompileOptions::new(source_dir.to_path_buf());
    opts.slangc = cli.slangc.clone();
    opts.engine_shaders = cli.engine_shaders.clone();
    opts.defines = cli.defines.clone();
    opts.cache_dir = cli.cache_dir.clone();
    opts.validate = cli.validate;
    opts
}

fn selected_targets(
    refl: &shaderc::reflect::Reflection,
    requested: Option<&str>,
    allow_all: bool,
) -> Result<Vec<HookTarget>, String> {
    if let Some(name) = requested {
        let target = HookTarget::parse(name).ok_or_else(|| format!("unknown hook '{name}'"))?;
        if !refl.hook(target.hook_name()) {
            return Err(format!(
                "shader '{}' has no {}() hook",
                refl.name,
                target.hook_name()
            ));
        }
        return Ok(vec![target]);
    }
    let mut targets = Vec::new();
    for name in &refl.hooks {
        if let Some(target) = HookTarget::parse(name) {
            targets.push(target);
            if target == HookTarget::Vertex {
                targets.push(HookTarget::Shadow);
            }
        }
    }
    if targets.is_empty() {
        return Err(format!("shader '{}' declares no supported hook", refl.name));
    }
    if targets.len() > 1 && !allow_all {
        return Err(format!(
            "shader '{}' has multiple hooks; pass --hook",
            refl.name
        ));
    }
    Ok(targets)
}

struct ShaderUnit {
    parsed: ParsedShader,
    refl: Reflection,
    metadata: Reflection,
    layers: Vec<MaterialLayerSpec>,
    deps: Vec<PathBuf>,
}

impl ShaderUnit {
    fn layers(&self) -> &[MaterialLayerSpec] {
        &self.layers
    }
}

fn load_unit(file_path: &Path) -> Result<ShaderUnit, String> {
    let text = fs::read_to_string(file_path)
        .map_err(|e| format!("cannot read '{}': {e}", file_path.display()))?;
    let name = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("shader")
        .to_string();
    let parsed =
        source::parse(&name, &text).map_err(|d| format!("{}: {d}", file_path.display()))?;
    let refl = reflect(&parsed).map_err(|d| format!("{}: {d}", file_path.display()))?;
    if parsed.kind == Some(ShaderKind::Material) {
        let resolved = material::resolve(file_path, parsed, refl, 0)
            .map_err(|d| format!("{}: {d}", file_path.display()))?;
        Ok(ShaderUnit {
            parsed: resolved.shader,
            refl: resolved.refl,
            metadata: resolved.metadata,
            layers: resolved.layers,
            deps: resolved.deps,
        })
    } else {
        let metadata = refl.clone();
        Ok(ShaderUnit {
            parsed,
            refl,
            metadata,
            layers: Vec::new(),
            deps: vec![file_path.to_path_buf()],
        })
    }
}

fn run(cli: &Cli) -> Result<(), String> {
    let file_path = PathBuf::from(&cli.files[0]);
    let unit = load_unit(&file_path)?;
    let parsed = &unit.parsed;
    let refl = &unit.refl;
    let meta_refl = &unit.metadata;
    let layers = unit.layers();
    match cli.command.as_str() {
        "reflect" => {
            if cli.json {
                println!("{}", meta_refl.to_json());
            } else {
                println!("name: {}", meta_refl.name);
                println!("shader_type: {}", meta_refl.kind.as_str());
                println!("hooks: {}", meta_refl.hooks.join(", "));
                println!(
                    "param_size: {}/{} bytes",
                    meta_refl.param_size, meta_refl.max_param_bytes
                );
                for feature in &meta_refl.features {
                    println!("feature {} = {}", feature.name, feature.default);
                }
                for u in &meta_refl.uniforms {
                    let offset = u
                        .offset
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "bindless".to_string());
                    println!(
                        "uniform {} : {} @ {} ({} bytes, default {:?})",
                        u.name,
                        u.ty.slang_name(),
                        offset,
                        u.bytes,
                        u.default
                    );
                }
            }
            if let Some(meta) = &cli.meta {
                if let Some(parent) = meta.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)
                            .map_err(|e| format!("cannot create '{}': {e}", parent.display()))?;
                    }
                }
                shaderc::meta::write_reflection(meta_refl, meta)
                    .map_err(|e| format!("cannot write '{}': {e}", meta.display()))?;
                write_deps(meta, &unit.deps)?;
            }
            Ok(())
        }
        "check" | "compile" => {
            if cli.command == "compile" && cli.out.is_none() {
                return Err("compile requires --out <file.spv>".to_string());
            }
            if cli.collection || !cli.members.is_empty() || cli.fallback_vertex {
                let mut units = vec![unit];
                let mut paths = vec![file_path.clone()];
                for member in &cli.members {
                    let path = PathBuf::from(member);
                    units.push(load_unit(&path)?);
                    paths.push(path);
                }
                let target = match cli.hook.as_deref() {
                    Some(name) => HookTarget::parse(name).ok_or_else(|| format!("unknown hook '{name}'"))?,
                    None => return Err("combined collection requires --hook".to_string()),
                };
                if !units.iter().any(|u| u.metadata.hook(target.hook_name())) {
                    return Err(format!("no collection member has {}() hook", target.hook_name()));
                }
                let mut known_override = false;
                let mut features_list: Vec<BTreeMap<String, bool>> = Vec::new();
                for u in &units {
                    let mut values: BTreeMap<String, bool> = u.metadata.features.iter()
                        .map(|f| (f.name.clone(), f.default))
                        .collect();
                    for over in &u.parsed.feature_overrides {
                        if !values.contains_key(&over.name) {
                            return Err(format!(
                                "shader '{}' feature_override '{}' is not declared",
                                u.parsed.name, over.name
                            ));
                        }
                        values.insert(over.name.clone(), over.value);
                    }
                    for raw in &cli.features {
                        let (name, value) = match raw.split_once('=') {
                            Some((n, v)) => (n, v),
                            None => (raw.as_str(), "true"),
                        };
                        if let Some(slot) = values.get_mut(name) {
                            known_override = true;
                            *slot = parse_bool_value(name, value)?;
                        }
                    }
                    features_list.push(values);
                }
                if !cli.features.is_empty() && !known_override {
                    return Err("feature override not declared by any collection member".to_string());
                }
                let members: Vec<Member<'_>> = units.iter().zip(features_list.iter())
                    .map(|(u, f)| Member { shader: &u.parsed, refl: &u.refl, features: f, layers: u.layers() })
                    .collect();
                let generated = generate_collection(&members, target, cli.wrap.as_deref(), cli.fallback_vertex)
                    .map_err(|d| format!("{}: {d}", file_path.display()))?;
                let source_dir = file_path.parent().unwrap_or_else(|| Path::new("."));
                let opts = compile_options(cli, source_dir);
                let bytes = shaderc::compile::compile_generated(&generated, &opts)
                    .map_err(|e| format!("{} [{}]: {e}", file_path.display(), target.as_str()))?;
                if cli.command == "check" {
                    println!("ok collection [{}] ({} members, {} bytes SPIR-V)", target.as_str(), paths.len(), bytes.len());
                } else {
                    let out = cli.out.as_ref().unwrap();
                    if let Some(parent) = out.parent() {
                        if !parent.as_os_str().is_empty() {
                            fs::create_dir_all(parent).map_err(|e| format!("cannot create '{}': {e}", parent.display()))?;
                        }
                    }
                    fs::write(out, &bytes).map_err(|e| format!("cannot write '{}': {e}", out.display()))?;
                    println!("wrote {} ({} bytes SPIR-V)", out.display(), bytes.len());
                    if let Some(meta) = &cli.meta {
                        if let Some(parent) = meta.parent() {
                            if !parent.as_os_str().is_empty() {
                                fs::create_dir_all(parent).map_err(|e| format!("cannot create '{}': {e}", parent.display()))?;
                            }
                        }
                        shaderc::meta::write_reflection(&units[0].metadata, meta)
                            .map_err(|e| format!("cannot write '{}': {e}", meta.display()))?;
                        let mut deps = Vec::new();
                        for u in &units {
                            deps.extend(u.deps.iter().cloned());
                        }
                        write_deps(meta, &deps)?;
                    }
                }
                return Ok(());
            }
            let features = feature_values(parsed, meta_refl, &cli.features)?;
            let targets = selected_targets(meta_refl, cli.hook.as_deref(), cli.command == "check")?;
            let source_dir = file_path.parent().unwrap_or_else(|| Path::new("."));
            let opts = compile_options(cli, source_dir);
            let mut last_bytes = Vec::new();
            for target in targets {
                let generated = match &cli.wrap {
                    Some(wrap) => generate_wrapped(parsed, refl, target, &features, layers, wrap, cli.bound),
                    None => generate(parsed, refl, target, &features, layers, cli.bound),
                }
                .map_err(|d| format!("{}: {d}", file_path.display()))?;
                let bytes = shaderc::compile::compile_generated(&generated, &opts)
                    .map_err(|e| format!("{} [{}]: {e}", file_path.display(), target.as_str()))?;
                if cli.command == "check" {
                    println!(
                        "ok {} [{}] ({} bytes SPIR-V)",
                        refl.name,
                        target.as_str(),
                        bytes.len()
                    );
                }
                last_bytes = bytes;
            }
            if cli.command == "compile" {
                let out = cli.out.as_ref().unwrap();
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)
                            .map_err(|e| format!("cannot create '{}': {e}", parent.display()))?;
                    }
                }
                fs::write(out, &last_bytes)
                    .map_err(|e| format!("cannot write '{}': {e}", out.display()))?;
                println!(
                    "wrote {} ({} bytes SPIR-V)",
                    out.display(),
                    last_bytes.len()
                );
                if let Some(meta) = &cli.meta {
                    if let Some(parent) = meta.parent() {
                        if !parent.as_os_str().is_empty() {
                            fs::create_dir_all(parent).map_err(|e| {
                                format!("cannot create '{}': {e}", parent.display())
                            })?;
                        }
                    }
                    shaderc::meta::write_reflection(meta_refl, meta)
                        .map_err(|e| format!("cannot write '{}': {e}", meta.display()))?;
                    write_deps(meta, &unit.deps)?;
                }
            }
            Ok(())
        }
        "cook" => {
            if cli.wrap.is_some() {
                return Err("cook does not support --wrap".to_string());
            }
            let out_dir = cli
                .out_dir
                .as_ref()
                .ok_or("cook requires --out-dir <dir>")?;
            fs::create_dir_all(out_dir)
                .map_err(|e| format!("cannot create '{}': {e}", out_dir.display()))?;
            let combos = feature_combinations_for(meta_refl, parsed, &cli.features)?;
            if combos.is_empty() {
                return Err("too many unpinned features to cook all combinations".to_string());
            }
            let targets = selected_targets(meta_refl, cli.hook.as_deref(), true)?;
            let source_dir = file_path.parent().unwrap_or_else(|| Path::new("."));
            let opts = compile_options(cli, source_dir);
            let mut entries = Vec::new();
            for features in combos {
                for &target in &targets {
                    let key = VariantKey {
                        backend: cli.backend.clone(),
                        pipeline_class: cli.pipeline.clone(),
                        hdr_format: cli.hdr.clone(),
                        raster: cli.raster,
                        mesh: cli.mesh,
                        features: features.clone(),
                    };
                    let generated = generate(parsed, refl, target, &features, layers, cli.bound)
                        .map_err(|d| format!("{}: {d}", file_path.display()))?;
                    let bytes =
                        shaderc::compile::compile_generated(&generated, &opts).map_err(|e| {
                            format!("{} [{}]: {e}", file_path.display(), target.as_str())
                        })?;
                    let artifact = format!("{}.{}.{}.spv", refl.name, target.as_str(), key.id());
                    fs::write(out_dir.join(&artifact), &bytes).map_err(|e| {
                        format!("cannot write '{}': {e}", out_dir.join(&artifact).display())
                    })?;
                    entries.push(ManifestEntry {
                        key,
                        target,
                        artifact,
                        defines: opts.defines.clone(),
                    });
                }
            }
            let manifest_path = out_dir.join(format!("{}.manifest.json", refl.name));
            fs::write(&manifest_path, manifest_json(&entries, meta_refl, &meta_refl.name))
                .map_err(|e| format!("cannot write '{}': {e}", manifest_path.display()))?;
            println!(
                "cooked {} variants -> {}",
                entries.len(),
                manifest_path.display()
            );
            Ok(())
        }
        other => Err(format!("unknown command '{other}'")),
    }
}

fn main() {
    let cli = match parse_cli() {
        Ok(cli) => cli,
        Err(message) => {
            if message.is_empty() {
                print!("{}", usage());
                process::exit(0);
            }
            eprintln!("error: {message}\n");
            eprint!("{}", usage());
            process::exit(2);
        }
    };
    if let Err(message) = run(&cli) {
        eprintln!("error: {message}");
        process::exit(1);
    }
}
