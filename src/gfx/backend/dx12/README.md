# DX12 backend — spike findings (plan Task 6, not yet implemented)

Status: **spike only**. `BLUTMOND_GPU_BACKEND=dx12` intentionally fails CMake
configure with a clear diagnostic on every platform. There is no Windows host
available to this project yet, so no D3D12 code is landed unverified.

## What was verified (2026-12-15, macOS, Slang 2026.23)

Slang's DXIL target needs `dxc` as a pass-through compiler, which is not
present in the macOS SlangSDK and not installed on the dev machine
(`slangc -target dxil` → `failed to load downstream compiler 'dxc'`).
The HLSL stage, which is what `dxc` consumes, works today:

- `bloom.slang` (`bloomDown`, cs_6_6) → HLSL, exit 0.
- `shade_opaque.slang` raster variant (`shadeOpaque`, cs_6_6,
  `-DBLUTMOND_RASTER=1`) → HLSL, exit 0. This is the largest shader and
  exercises the full pointer-free ABI: bindless texture/sampler/storage
  arrays, the typed buffer heaps, and the globals root ref.

Reproduce:

```
S=<slangc>
$S shaders/shade_opaque.slang -entry shadeOpaque -target hlsl -profile cs_6_6 \
  -DBLUTMOND_RASTER=1 -O2 -I shaders -o /tmp/shade_opaque.hlsl
```

## Binding model observed in emitted HLSL

- Fixed-size arrays are preserved (`Texture2D<float4> tex_0[16384L]`,
  storage textures `[4096L]`, samplers `[64L]`, per-kind buffer heaps).
  The fixed-size decision made for spirv-cross/Metal pays off here too:
  no runtime-sized descriptor arrays are needed.
- Slang turns each `[[vk::binding(n, set)]]` into a register-range start
  (e.g. sampled textures `t1344`, sampler `s0`, UAV textures `u4736`,
  globals heap `u64`). A DX12 root signature therefore needs descriptor
  ranges with matching counts/offsets per register class, or a
  register-remapping pass in the build.
- Push constants become `cbuffer pc_0 : register(b0)` — maps directly to a
  32-bit root constant / CBV upload, same as the Metal push pool.

## Open risks to resolve on a Windows host before writing the backend

1. **Heap indexing.** Whether `dxc` compiles dynamic indexing into these
   arrays (`NonUniformResourceIndex` in Slang source) into
   `ResourceDescriptorHeap` loads, or into large static descriptor ranges
   with `DescriptorHeap` root flags, must be confirmed from DXIL disassembly.
   The backend design (one heap copy per register class plus a base offset,
   SM 6.6 bindless) assumes heap indexing works; if not, the fallback is a
   Slang-level rewrite of the heap accessor calls, same as the Metal route.
2. **dxc acquisition in CI.** Windows runners ship the Windows SDK `dxc.exe`
   with Visual Studio; the CMake rule must locate it (or fetch the
   DirectXShaderCompiler release) instead of Slang's pass-through search.
3. **Depth sampling.** CSM depth sampled through the generic `tex[]` array
   works on Vulkan and (per shadow-debug histograms) on Metal; under DX12
   the same array will hold depth SRVs created from D32 textures — needs
   the same empirical check.
4. **Wave/matrix features.** The neutral API already abstracts these via
   `Caps`; DX12 caps mapping (wave size control, mesh shaders via SM 6.6
   `SV_MeshThreadID`) is mechanical once 1–3 are answered.

## Next step when a Windows host exists

1. Compile `shade_opaque` to DXIL with the SDK `dxc`, disassemble, answer
   risk 1.
2. Add `src/gfx/backend/dx12/` behind the neutral API (context, resources,
   pipelines, encoder, swapchain) mirroring the Metal backend's structure,
   gated by the existing `dx12` CMake option.
3. Verify: standalone cube screenshot on DX12 vs Vulkan (pixel diff at
   noise level), then sandbox.
