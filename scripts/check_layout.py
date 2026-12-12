#!/usr/bin/env python3
"""Check that slangc's shared-struct layout matches the C++ static_asserts.

usage: check_layout.py <spirv-dis> <layout_check.spv> <src/shared dir>
"""
import re
import subprocess
import sys
from pathlib import Path

REQUIRED = [
    "LayoutCheck", "Transform3x4", "CameraInfo", "Readback", "GlobalData", "GPUScenePointers", "GPUMaterial",
    "GPUMesh", "Meshlet", "BoundingSphere", "Aabb", "MeshInstance", "MeshletInstance", "MeshInstancesHead",
    "WorkExpansionHead", "MeshletInstancesHead", "VisbufferDrawCommand", "HizInfo", "AutoExposureState",
    "PgiData", "PgiProbeState",  # PgiCascade is checked through PgiData (an array member, size via sizeof(PgiData))
    "GpuLight", "LightsRegion",  # lights.inl: the pooled light and the per-frame ring (mask reached by pointer)
    "RtInstance",  # scene.inl: CommittedInstanceIndex -> entity table (common/trace.slang)
    "CsmData", "CsmCullMeshesPush", "CsmCullMeshletsPush", "CsmDrawPush",
]
LAYOUT_SUFFIX = re.compile(r"_(natural|std430|std140|scalar)$")


def parse_cpp(shared_dir: Path):
    offsets: dict[str, dict[str, int]] = {}
    sizes: dict[str, int] = {}
    for inl in sorted(shared_dir.glob("*.inl")):
        text = inl.read_text()
        for struct, member, off in re.findall(r"offsetof\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*==\s*(\d+)", text):
            offsets.setdefault(struct, {})[member] = int(off)
        for struct, size in re.findall(r"sizeof\(\s*(\w+)\s*\)\s*==\s*(\d+)", text):
            sizes[struct] = int(size)
    return offsets, sizes


def main() -> int:
    spirv_dis, spv, shared = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    text = subprocess.run([spirv_dis, spv], check=True, capture_output=True, text=True).stdout
    cpp_offsets, cpp_sizes = parse_cpp(shared)

    display = {i: n for i, n in re.findall(r'OpName (%\S+) "(\S+)"', text)}
    members: dict[tuple[str, int], str] = {
        (t, int(i)): n for t, i, n in re.findall(r'OpMemberName (%\S+) (\d+) "(\w+)"', text)
    }
    # struct id -> base struct name (LayoutCheck_natural / LayoutCheck_natural_0 -> LayoutCheck)
    base = {i: LAYOUT_SUFFIX.sub("", n) for i, n in display.items() if LAYOUT_SUFFIX.search(n)}
    struct_offsets: dict[str, dict[str, int]] = {}
    for t, idx, off in re.findall(r"OpMemberDecorate (%\S+) (\d+) Offset (\d+)", text):
        if t in base and (t, int(idx)) in members:
            struct_offsets.setdefault(t, {})[members[(t, int(idx))]] = int(off)
    strides = re.findall(r"OpDecorate (%\S+) ArrayStride (\d+)", text)

    errors = []
    for name in REQUIRED:
        ids = sorted(t for t, b in base.items() if b == name)
        if not ids:
            errors.append(f"{name}: not found in the SPIR-V (is it probed in layout_check.slang?)")
            continue
        expected = cpp_offsets.get(name, {})
        if name not in cpp_sizes:
            errors.append(f"{name}: no `sizeof({name}) == N` static_assert in src/shared/*.inl")
        for t in ids:
            got = struct_offsets.get(t, {})
            for member, off in expected.items():
                if member not in got:
                    errors.append(f"{name} ({t}): member '{member}' missing from the SPIR-V layout")
                elif got[member] != off:
                    errors.append(f"{name}.{member}: slang offset {got[member]} != C++ offsetof {off} ({t})")
        # sizeof: every pointer / runtime array of the struct carries ArrayStride == sizeof.
        pointer_strides, buffer_strides = [], []
        for ident, n in strides:
            for t in ids:
                if ident.endswith("_" + t[1:]):
                    (pointer_strides if "_ptr_PhysicalStorageBuffer_" in ident else buffer_strides).append((ident, int(n)))
        for ident, n in pointer_strides + buffer_strides:
            if name in cpp_sizes and n != cpp_sizes[name]:
                errors.append(f"{name}: sizeof slang {n} != C++ {cpp_sizes[name]} ({ident})")
        if not pointer_strides:
            errors.append(f"{name}: no pointer ArrayStride found (size through a pointer not verified)")
        if not buffer_strides:
            errors.append(f"{name}: no buffer ArrayStride found (size through a StructuredBuffer not verified)")

    if errors:
        print("layout_check: C++/Slang layout mismatch (is -fvk-use-scalar-layout set?)", file=sys.stderr)
        for e in errors:
            print("  " + e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
