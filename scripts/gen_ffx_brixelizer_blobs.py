#!/usr/bin/env python3
import argparse
import pathlib
import struct
import subprocess
import sys
import tempfile

OP_NAME = 5
OP_DECORATE = 71
OP_TYPE_ARRAY = 28
OP_TYPE_RUNTIME_ARRAY = 29
OP_TYPE_STRUCT = 30
OP_TYPE_POINTER = 32
OP_TYPE_IMAGE = 25
OP_TYPE_SAMPLED_IMAGE = 27
OP_TYPE_SAMPLER = 26
OP_VARIABLE = 59

DEC_BLOCK = 2
DEC_BUFFER_BLOCK = 3
DEC_NON_WRITABLE = 24
DEC_BINDING = 33
DEC_DESCRIPTOR_SET = 34

SC_UNIFORM_CONSTANT = 0
SC_UNIFORM = 2
SC_STORAGE_BUFFER = 12

DIM_SUBPASS_DATA = 6


def decode_str(words, start):
    raw = struct.pack(f"<{len(words) - start}I", *words[start:])
    nul = raw.find(b"\x00")
    if nul >= 0:
        raw = raw[:nul]
    return raw.decode("utf-8", errors="replace")


def parse_spirv_bindings(spv_bytes):
    if len(spv_bytes) < 20:
        raise RuntimeError("SPIR-V binary too short")
    magic = struct.unpack_from("<I", spv_bytes, 0)[0]
    if magic != 0x07230203:
        raise RuntimeError(f"Bad SPIR-V magic: 0x{magic:08x}")
    words = struct.unpack(f"<{len(spv_bytes) // 4}I", spv_bytes)
    names = {}
    decorations = {}
    constants = {}
    types = {}
    variables = []

    i = 5
    n = len(words)
    while i < n:
        op = words[i] & 0xFFFF
        wc = words[i] >> 16
        if wc == 0:
            raise RuntimeError("Invalid SPIR-V instruction word count 0")
        ins = words[i : i + wc]
        if op == OP_NAME and wc >= 3:
            names[ins[1]] = decode_str(ins, 2)
        elif op == OP_DECORATE and wc >= 3:
            tid = ins[1]
            dec = ins[2]
            decorations.setdefault(tid, {})[dec] = ins[3:]
        elif op == 43 and wc >= 4:
            constants[ins[2]] = ins[3]
        elif op == OP_TYPE_IMAGE and wc >= 9:
            types[ins[1]] = ("image", ins[3], ins[7])
        elif op == OP_TYPE_SAMPLED_IMAGE and wc >= 3:
            types[ins[1]] = ("sampled_image", ins[2])
        elif op == OP_TYPE_SAMPLER and wc >= 2:
            types[ins[1]] = ("sampler",)
        elif op == OP_TYPE_STRUCT and wc >= 2:
            types[ins[1]] = ("struct", ins[2:])
        elif op == OP_TYPE_ARRAY and wc >= 4:
            types[ins[1]] = ("array", ins[2], constants.get(ins[3], 1))
        elif op == OP_TYPE_RUNTIME_ARRAY and wc >= 3:
            types[ins[1]] = ("rarray", ins[2])
        elif op == OP_TYPE_POINTER and wc >= 4:
            types[ins[1]] = ("ptr", ins[2], ins[3])
        elif op == OP_VARIABLE and wc >= 4:
            variables.append((ins[1], ins[2], ins[3]))
        i += wc

    out = {
        "CBV": [],
        "TextureSRV": [],
        "TextureUAV": [],
        "BufferSRV": [],
        "BufferUAV": [],
        "Sampler": [],
        "RTAccelerationStructure": [],
    }

    for type_id, var_id, sc in variables:
        if sc not in (SC_UNIFORM_CONSTANT, SC_UNIFORM, SC_STORAGE_BUFFER):
            continue
        decs = decorations.get(var_id, {})
        if DEC_BINDING not in decs or DEC_DESCRIPTOR_SET not in decs:
            continue
        binding = decs[DEC_BINDING][0]
        dset = decs[DEC_DESCRIPTOR_SET][0]
        ptr_t = types.get(type_id)
        if not ptr_t or ptr_t[0] != "ptr":
            continue
        base_id = ptr_t[2]
        count = 1
        while True:
            t = types.get(base_id)
            if not t:
                break
            if t[0] == "array":
                count *= t[2]
                base_id = t[1]
            elif t[0] == "rarray":
                count = 0
                base_id = t[1]
            else:
                break
        t = types.get(base_id)
        if not t:
            continue
        base_decs = decorations.get(base_id, {})
        name = names.get(var_id, "")
        if not name:
            name = names.get(base_id, f"res_{dset}_{binding}")

        kind = None
        if t[0] == "struct":
            is_buffer_block = DEC_BUFFER_BLOCK in base_decs
            is_block = DEC_BLOCK in base_decs
            if sc == SC_STORAGE_BUFFER or is_buffer_block:
                non_writable = DEC_NON_WRITABLE in decs or DEC_NON_WRITABLE in base_decs
                kind = "BufferSRV" if non_writable else "BufferUAV"
            elif sc == SC_UNIFORM and is_block:
                kind = "CBV"
        elif t[0] == "image":
            dim, sampled = t[1], t[2]
            if dim != DIM_SUBPASS_DATA:
                if sampled == 1:
                    kind = "TextureSRV"
                elif sampled == 2:
                    kind = "TextureUAV"
        elif t[0] == "sampler":
            kind = "Sampler"
        elif t[0] == "sampled_image":
            kind = "TextureSRV"

        if kind is not None:
            out[kind].append((name, binding, count, dset))

    for k in out:
        out[k].sort(key=lambda x: (x[3], x[1]))
    return out


def format_res_arrays(prefix, kind, items):
    if not items:
        return ""
    names = ", ".join(f'"{n}"' for n, _, _, _ in items)
    bindings = ", ".join(str(b) for _, b, _, _ in items)
    counts = ", ".join(str(c) for _, _, c, _ in items)
    sets = ", ".join(str(s) for _, _, _, s in items)
    return (
        f"static const char* g_{prefix}_{kind}ResourceNames[] = {{ {names} }};\n"
        f"static const uint32_t g_{prefix}_{kind}ResourceBindings[] = {{ {bindings} }};\n"
        f"static const uint32_t g_{prefix}_{kind}ResourceCounts[] = {{ {counts} }};\n"
        f"static const uint32_t g_{prefix}_{kind}ResourceSets[] = {{ {sets} }};\n\n"
    )


def format_res_refs(prefix, kind, items):
    if not items:
        return "0, 0, 0, 0, 0, "
    return (
        f"{len(items)}, "
        f"g_{prefix}_{kind}ResourceNames, "
        f"g_{prefix}_{kind}ResourceBindings, "
        f"g_{prefix}_{kind}ResourceCounts, "
        f"g_{prefix}_{kind}ResourceSets, "
    )


def emit_permutation_header(shader_stem, variant_suffix, spv_bytes, bindings, out_path):
    perm_name = f"{shader_stem}{variant_suffix}"
    data_name = f"g_{perm_name}_data"
    kinds = [
        "CBV",
        "TextureSRV",
        "TextureUAV",
        "BufferSRV",
        "BufferUAV",
        "Sampler",
        "RTAccelerationStructure",
    ]
    lines = ["#pragma once\n", "#include <stdint.h>\n\n"]
    lines.append(f"static const uint8_t {data_name}[] = {{\n")
    for off in range(0, len(spv_bytes), 16):
        chunk = spv_bytes[off : off + 16]
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",\n")
    lines.append("};\n\n")
    for kind in kinds:
        lines.append(format_res_arrays(perm_name, kind, bindings[kind]))

    if variant_suffix == "":
        lines.append(f"typedef union {shader_stem}_PermutationKey {{\n")
        lines.append("    struct {\n")
        lines.append("        uint32_t unused : 32;\n")
        lines.append("    };\n")
        lines.append("    uint32_t index;\n")
        lines.append(f"}} {shader_stem}_PermutationKey;\n\n")

    struct_name = f"{perm_name}_PermutationInfo"
    lines.append(f"typedef struct {struct_name} {{\n")
    lines.append("    const uint32_t  blobSize;\n")
    lines.append("    const uint8_t*  blobData;\n")
    lines.append("    const uint32_t  numConstantBuffers;\n")
    lines.append("    const char**    constantBufferNames;\n")
    lines.append("    const uint32_t* constantBufferBindings;\n")
    lines.append("    const uint32_t* constantBufferCounts;\n")
    lines.append("    const uint32_t* constantBufferSpaces;\n")
    lines.append("    const uint32_t  numSRVTextures;\n")
    lines.append("    const char**    srvTextureNames;\n")
    lines.append("    const uint32_t* srvTextureBindings;\n")
    lines.append("    const uint32_t* srvTextureCounts;\n")
    lines.append("    const uint32_t* srvTextureSpaces;\n")
    lines.append("    const uint32_t  numUAVTextures;\n")
    lines.append("    const char**    uavTextureNames;\n")
    lines.append("    const uint32_t* uavTextureBindings;\n")
    lines.append("    const uint32_t* uavTextureCounts;\n")
    lines.append("    const uint32_t* uavTextureSpaces;\n")
    lines.append("    const uint32_t  numSRVBuffers;\n")
    lines.append("    const char**    srvBufferNames;\n")
    lines.append("    const uint32_t* srvBufferBindings;\n")
    lines.append("    const uint32_t* srvBufferCounts;\n")
    lines.append("    const uint32_t* srvBufferSpaces;\n")
    lines.append("    const uint32_t  numUAVBuffers;\n")
    lines.append("    const char**    uavBufferNames;\n")
    lines.append("    const uint32_t* uavBufferBindings;\n")
    lines.append("    const uint32_t* uavBufferCounts;\n")
    lines.append("    const uint32_t* uavBufferSpaces;\n")
    lines.append("    const uint32_t  numSamplers;\n")
    lines.append("    const char**    samplerNames;\n")
    lines.append("    const uint32_t* samplerBindings;\n")
    lines.append("    const uint32_t* samplerCounts;\n")
    lines.append("    const uint32_t* samplerSpaces;\n")
    lines.append("    const uint32_t  numRTAccelerationStructures;\n")
    lines.append("    const char**    rtAccelerationStructureNames;\n")
    lines.append("    const uint32_t* rtAccelerationStructureBindings;\n")
    lines.append("    const uint32_t* rtAccelerationStructureCounts;\n")
    lines.append("    const uint32_t* rtAccelerationStructureSpaces;\n")
    lines.append(f"}} {struct_name};\n\n")

    lines.append(f"static const int32_t g_{perm_name}_IndirectionTable[] = {{ 0 }};\n\n")
    refs = "".join(format_res_refs(perm_name, k, bindings[k]) for k in kinds)
    lines.append(f"static const {struct_name} g_{perm_name}_PermutationInfo[] = {{\n")
    lines.append(f"    {{ {len(spv_bytes)}, {data_name}, {refs} }},\n")
    lines.append("};\n")

    out_path.write_text("".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffx-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slangc", required=True)
    args = ap.parse_args()

    ffx_root = pathlib.Path(args.ffx_root)
    shader_dir = ffx_root / "src/shaders"
    inc_gpu = ffx_root / "include/FidelityFX/gpu"
    inc_brix = inc_gpu / "brixelizer"
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shaders = sorted(shader_dir.glob("*.hlsl"))
    if not shaders:
        raise RuntimeError(f"No HLSL shaders found in {shader_dir}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        for shader in shaders:
            stem = shader.stem
            compiled = {}
            for base_suffix, extra in [
                ("", ["-profile", "cs_6_2", "-DFFX_HALF=0", "-DFFX_HLSL_SM=62", "-DFFX_PREFER_WAVE64="]),
                ("_wave64", ["-profile", "cs_6_6", "-DFFX_HALF=0", "-DFFX_HLSL_SM=66", "-DFFX_PREFER_WAVE64=[WaveSize(64)]"]),
            ]:
                spv_path = tmp_path / f"{stem}{base_suffix}.spv"
                cmd = [
                    args.slangc,
                    "-target",
                    "spirv",
                    "-entry",
                    "CS",
                    "-DFFX_GPU=1",
                    "-DFFX_HLSL=1",
                    "-fvk-s-shift",
                    "1000",
                    "0",
                    "-fvk-u-shift",
                    "2000",
                    "0",
                    "-fvk-b-shift",
                    "3000",
                    "0",
                    f"-I{inc_gpu}",
                    f"-I{inc_brix}",
                    *extra,
                    str(shader),
                    "-o",
                    str(spv_path),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    sys.stderr.write(f"Failed compiling {shader.name} ({base_suffix}):\n{res.stdout}\n{res.stderr}\n")
                    return 1
                spv_bytes = spv_path.read_bytes()
                bindings = parse_spirv_bindings(spv_bytes)
                compiled[base_suffix] = (spv_bytes, bindings)

            for suffix, src_suffix in [
                ("", ""),
                ("_wave64", "_wave64"),
                ("_16bit", ""),
                ("_wave64_16bit", "_wave64"),
            ]:
                spv_bytes, bindings = compiled[src_suffix]
                hdr_path = out_dir / f"{stem}{suffix}_permutations.h"
                emit_permutation_header(stem, suffix, spv_bytes, bindings, hdr_path)

    print(f"Generated {len(shaders) * 4} Brixelizer shader permutation headers via slangc in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
