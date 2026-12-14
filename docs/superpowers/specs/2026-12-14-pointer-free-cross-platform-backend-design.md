# Pointer-Free Cross-Platform Backend Design

Date: 2026-12-14. Status: approved ("go ahead", ABI/API changes allowed).

## Intent

One shader ABI and one host API that run on Vulkan (Linux/Windows/macOS),
Metal 4 (macOS), and DX12 (Windows). No device pointers stored in GPU
structs anywhere: they are illegal in Metal buffer/constant/argument-buffer
pointee types (verified, both toolchains) and have no DX12 equivalent.

## Approaches considered

A. Keep BM_PTR device pointers; fork shaders per backend.
Rejected: forks diverge, Metal/DXIL cannot represent the pointers at all.

B. Unified refs + typed buffer heaps (chosen).
Every stored pointer becomes `BMRef { uint slot; uint elem; }` (8 bytes,
same size as the old DevicePtr, so struct offsets do not move). `slot`
indexes a typed bindless heap array in shader global space
(`RWStructuredBuffer<T> bmHeaps[]` at set 0, bindings 4+); `elem` is the
element offset within the bound buffer. Deref sites become accessor calls
(`bmLoad(ref, i)`, per-type atomic helpers). Slang has no operator[] over
structs (verified), so syntax-level compatibility is impossible; the
accessor rewrite is mechanical.
- Vulkan: SPIR-V SSBO descriptor arrays (existing bindless set, new
  bindings). Push structs stay push constants (scalar-only after migration).
- Metal: same SPIR-V through spirv-cross, tier-2 device argument buffers
  for set 0 (verified end-to-end on a probe: compiles to .metallib).
- DX12: Slang -> DXIL (dxc), descriptor-heap arrays; exact heap mapping is
  a spike task on Windows (no Windows host available here).

C. One universal uint word-heap for all buffers.
Rejected: typed loads/stores from raw words for ~30 struct types is more
code and worse lifetimes than typed heaps.

## ABI rules

- `BM_REF(T)` is 8 bytes in C++ (`DeviceRef<T>`) and Slang (`BMRef`).
- Null ref: `slot == 0xFFFFFFFF` (`bmIsNull`). Slot 0 is never null-special.
- Heap bindings (set 0): 0 sampled images, 1 samplers, 2 storage images,
  3 TLAS (optional), 4+ typed buffer heaps in `BufferHeapKind` order.
  Shader declarations live in `shaders/common/buffer_heap.slang`; host
  capacities/allocators live in `Bindless` (neutral API, Vulkan impl in
  `gfx/backend/vulkan/bindless.cpp`).
- Host registers a buffer once (`Bindless::addHeapBuffer(kind, buffer)`)
  and stores the returned slot in refs. Graph-managed (DeclarationMode)
  buffers register at allocation time in graph exec (separate task).
- Push structs must contain scalars and BMRefs only (no pointers).
- No comments in code (project rule).

## Migration order (each step: Vulkan screenshot-vs-baseline green)

1. Readback ref (this change; slice proving the pattern).
2. GlobalData root: push `globals` fields -> BMRef(GlobalData); globals
   heap from GlobalsRing buffers. Touches every shader's `pc.globals`.
3. GPUScenePointers fields (meshes/materials/transforms/...).
4. GPUMesh/Meshlet geometry refs, skin verts (double-pointer field dies).
5. Heads/counters (WorkExpansionHead, MeshletInstancesHead, CsmData,
   PgiData, GpuLight, exposure_state via graph-exec registration).
6. Delete BM_PTR/DevicePtr entirely; delete BLUTMOND_METAL push macro.

## Backend work after ABI migration

- Metal backend (`gfx/backend/metal/`): spirv-cross MSL (tier 2, device
  argument buffer set 0, discrete set 1) -> metallib at build time;
  argument-buffer encoder from the same descriptor metadata; CAMetalLayer
  presenter. Existing Slang `-target metal` CMake route is replaced.
- DX12 backend (`gfx/backend/dx12/`, Windows only): Slang -> DXIL,
  descriptor heaps mirroring the same heap kinds, fence/queue model behind
  the existing neutral `api/` types. CMake option `dx12` errors on
  non-Windows hosts.
- Linux: Vulkan backend only (unchanged path).

## Verification

- Every shader: Slang SPIR-V compile (Vulkan) on each step.
- Migrated shaders additionally: spirv-cross MSL + `xcrun metal` compile.
- Vulkan runtime: standalone cube scene screenshot MD5 must match the
  pre-change baseline (`ef004a8f45c509d19a5b12309e20149c`); sandbox
  screenshot visual check per step.

## Non-goals

- Bit-exactness beyond identical math: addressing changes, arithmetic does
  not. L0/L1 determinism rules from Phase 2 still apply.
- Older macOS (pre-Metal 4 / no tier-2 argument buffers): stays on the
  KosmicKrisp Vulkan path.
