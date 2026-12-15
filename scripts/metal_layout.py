#!/usr/bin/env python3
import argparse
import pathlib
import re
import sys

ID_RE = re.compile(r"\[\[id\((\d+)\)\]\]")
ARRAY_RE = re.compile(r"array<.*,\s*(\d+)>")
TAIL_RE = re.compile(r"\[\[id\(\d+\)\]\]\[(\d+)\]")
DECL_RE = re.compile(r"\[\[vk::binding\((\d+),\s*0\)\]\](?:\s*\[\[vk::image_format\([^]]+\)\]\])?\s*[^\n;]*?\b([A-Za-z_]\w*)\s*\[")


def binding_map(shader_dir):
    out = {}
    for src in pathlib.Path(shader_dir).rglob("*.slang"):
        for binding, name in DECL_RE.findall(src.read_text()):
            out.setdefault(name, int(binding))
    return out


def klass_of(binding):
    if binding == 0:
        return 0
    if binding == 1:
        return 1
    if binding == 2:
        return 2
    if binding == 3:
        return 4
    return 3


def members_for(metal_text, names, reflect):
    counts = {}
    for key in ("separate_images", "separate_samplers", "images", "ssbos", "acceleration_structures"):
        for res in reflect.get(key, []):
            arr = res.get("array") or [0]
            counts[res["name"]] = int(arr[0]) if arr else 1
    members = []
    for line in metal_text.splitlines():
        m = ID_RE.search(line)
        if not m:
            continue
        alias = line.lstrip().startswith("//")
        code = line.split("//")[0] if not alias else line
        before = code[: m.start()]
        wm = re.search(r"([A-Za-z_]\w*)\s*(?:\[\d+\])?\s*$", before)
        if not wm:
            continue
        name = wm.group(1)
        if name not in names:
            continue
        tail = TAIL_RE.search(code)
        arr = ARRAY_RE.search(code)
        count = int(tail.group(1)) if tail else (int(arr.group(1)) if arr else 1)
        binding = names[name]
        if alias:
            heap_caps = [64, 64, 64, 64, 256, 256, 256, 1024, 256, 64, 64, 64, 64, 64, 256,
                         256, 256, 256, 256, 256, 64, 64, 64, 1024, 64, 64, 64, 64, 64, 64,
                         64, 64, 64, 64, 64, 64, 64]
            caps = {0: 16384, 1: 64, 2: 4096, 3: 2}
            count = counts.get(name, 0) or caps.get(binding, heap_caps[binding - 4] if binding >= 4 else 1)
        members.append((binding, int(m.group(1)), count, klass_of(binding), 1 if alias else 0))
    members.sort(key=lambda t: (t[1], t[4]))
    return members


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shaders-dir", required=True)
    ap.add_argument("--shader-src", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    names = binding_map(args.shader_src)
    outdir = pathlib.Path(args.shaders_dir)
    lines = [
        "#pragma once",
        "#include <cstdint>",
        "#include <string_view>",
        "#include <unordered_map>",
        "#include <vector>",
        "",
        "struct MetalArgMember {",
        "    uint32_t binding = 0;",
        "    uint32_t encoderIndex = 0;",
        "    uint32_t count = 0;",
        "    uint8_t klass = 0;",
        "    uint8_t alias = 0;",
        "};",
        "",
        "struct MetalEntryLayout {",
        "    std::vector<MetalArgMember> members;",
        "    uint32_t workgroupX = 1;",
        "    uint32_t workgroupY = 1;",
        "    uint32_t workgroupZ = 1;",
        "};",
        "",
        "inline auto metalEntryLayout(std::string_view key) -> const MetalEntryLayout* {",
        "    static const std::unordered_map<std::string_view, MetalEntryLayout> table = {",
    ]
    for reflect_path in sorted(outdir.glob("*.reflect.json")):
        stem = reflect_path.name[: -len(".reflect.json")]
        import json

        reflect = json.loads(reflect_path.read_text())
        entries = {e["name"]: e for e in reflect.get("entryPoints", [])}
        for entry_name, entry in entries.items():
            metal = outdir / f"{stem}__{entry_name}.metal"
            if not metal.exists():
                continue
            wg = (entry.get("workgroup_size") or [1, 1, 1]) + [1, 1, 1]
            mem = members_for(metal.read_text(), names, reflect)
            body = ", ".join(
                f"{{.binding = {b}, .encoderIndex = {i}, .count = {c}, .klass = {k}, .alias = {a}}}"
                for b, i, c, k, a in mem
            )
            lines.append(
                f'        {{"{stem}/{entry_name}", {{.members = {{{body}}}, .workgroupX = {wg[0]}, .workgroupY = {wg[1]}, .workgroupZ = {wg[2]}}}}},'
            )
    lines += [
        "    };",
        "    const auto it = table.find(key);",
        "    return it != table.end() ? &it->second : nullptr;",
        "}",
        "",
    ]
    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
