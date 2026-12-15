#!/usr/bin/env python3
import argparse
import json
import pathlib
import re
import subprocess
import sys

KNOWN_UNSUPPORTED = {
    ("draw_visbuffer", "meshMain"),
    ("draw_visbuffer", "fsOpaque"),
    ("draw_visbuffer", "fsMasked"),
    ("forward_glass", "glassMesh"),
    ("forward_glass", "glassFragment"),
    ("forward_glass", "glassFragmentTaa"),
    ("forward_glass.raster", "glassMesh"),
    ("forward_glass.raster", "glassFragment"),
    ("forward_glass.raster", "glassFragmentTaa"),
    ("spike", "spike_atomic"),
}


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spv", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--spirv-cross", required=True)
    ap.add_argument("--xcrun", required=True)
    args = ap.parse_args()

    spv = pathlib.Path(args.spv)
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = spv.name[: -len(".spv")]

    reflect = run([args.spirv_cross, str(spv), "--reflect"])
    if reflect.returncode != 0:
        print(f"metal_shaders: reflect failed for {spv.name}: {reflect.stderr[:300]}", file=sys.stderr)
        return 1
    data = json.loads(reflect.stdout)
    (outdir / f"{stem}.reflect.json").write_text(json.dumps(data))

    failures = 0
    for entry in data.get("entryPoints", []):
        name = entry["name"]
        tag = f"{stem}__{name}"
        metal = outdir / f"{tag}.metal"
        r = run([args.spirv_cross, str(spv), "--entry", name, "--msl", "--msl-version", "30000",
                 "--msl-argument-buffers", "--msl-argument-buffer-tier", "1",
                 "--msl-device-argument-buffer", "0", "--msl-discrete-descriptor-set", "1",
                 "--output", str(metal)])
        if r.returncode != 0:
            if (stem, name) in KNOWN_UNSUPPORTED:
                print(f"metal_shaders: skipping unsupported {tag}")
                continue
            print(f"metal_shaders: spirv-cross failed for {tag}: {(r.stderr or r.stdout)[:300]}", file=sys.stderr)
            failures += 1
            continue
        if stem in ("taa", "gen_gbuffer", "gen_hiz"):
            text = metal.read_text()
            text = text.replace("spvDescriptor<texture2d<float>> depthTex", "spvDescriptor<depth2d<float>> depthTex")
            text = text.replace("spvDescriptorArray<texture2d<float>> depthTex", "spvDescriptorArray<depth2d<float>> depthTex")
            text = text.replace("array<texture2d<float>, 16384> depthTex", "array<depth2d<float>, 16384> depthTex")
            text = re.sub(
                r"depthTex\[pc\.depth_slot\]\.read\(uint2\(int2\(int\(([^)]*)\), int\(([^)]*)\)\)\), 0\)\.x",
                r"depthTex[pc.depth_slot].read(uint2(uint(\1), uint(\2)), 0)",
                text,
            )
            metal.write_text(text)
        air = outdir / f"{tag}.air"
        r = run([args.xcrun, "-sdk", "macosx", "metal", "-c", str(metal), "-o", str(air)])
        if r.returncode != 0:
            if (stem, name) in KNOWN_UNSUPPORTED:
                print(f"metal_shaders: skipping unsupported {tag}")
                continue
            first = next((l for l in (r.stderr + r.stdout).splitlines() if "error" in l), "?")
            print(f"metal_shaders: metal failed for {tag}: {first[:300]}", file=sys.stderr)
            failures += 1
            continue
        r = run([args.xcrun, "-sdk", "macosx", "metallib", "-o", str(outdir / f"{tag}.metallib"), str(air)])
        if r.returncode != 0:
            print(f"metal_shaders: metallib failed for {tag}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
