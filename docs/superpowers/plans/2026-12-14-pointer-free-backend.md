# Pointer-Free Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace every stored GPU device pointer (BM_PTR) with slot+element refs into typed bindless buffer heaps, making one shader ABI compilable to Vulkan SPIR-V, Metal (spirv-cross), and DX12 DXIL.

**Architecture:** Spec: `docs/superpowers/specs/2026-12-14-pointer-free-cross-platform-backend-design.md`. BMRef is 8 bytes (slot, elem); typed heap arrays live at set-0 bindings 4+ (`shaders/common/buffer_heap.slang`, host `Bindless`).

**Tech Stack:** C++20, Slang, SPIR-V/spirv-cross, Metal (xcrun metal), DXC (Windows, later).

## Global Constraints

- No comments in code (zero new comments).
- Vulkan default build must stay green after every task, with cube pixel-diff vs the pre-migration baseline at temporal-noise level (PNG MD5 is unstable run-to-run on unchanged code; verified Task 1).
- Struct sizes/offsets must not move during migration (BMRef is 8 bytes like DevicePtr); update `static_assert`s only when a field's type changes.
- Metal compile proof per migrated shader: `spirv-cross --msl --msl-version 30000 --msl-argument-buffers --msl-argument-buffer-tier 2 --msl-device-argument-buffer 0 --msl-discrete-descriptor-set 1` then `xcrun metal -c`.

## Review Focus

- Atomic sites moved to heap buffers must keep the same InterlockedAdd targets (lost adds = silently wrong readback counters).
- Null-ref semantics: every former `!= nullptr` check becomes `!bmIsNull(...)`; Declare-mode (no GPU buffers) must yield null refs, never slot 0.
- Graph-managed buffers (exposure_state, heads) registered in graph exec must not recycle slots while frames are in flight.
- Push structs on Metal go through discrete buffers (set 1); any remaining BM_PTR field in a push struct breaks spirv-cross MSL compile — CI compile loop must cover all shaders, not just migrated ones.
- DX12 heap mapping is unverified until the Windows spike; do not bake DXIL assumptions into the shared ABI beyond typed heaps.

---

### Task 1: Readback ref slice (foundation)

**Files:**
- Modify: `src/shared/types.inl` (add `BMRef`/`DeviceRef<T>`/`BM_REF`), `src/shared/globals.inl` (`readback` field)
- Create: `shaders/common/buffer_heap.slang` (Readback heap + atomic helpers + `bmIsNull`)
- Modify: `src/gfx/bindless.hpp`, `src/gfx/backend/vulkan/bindless.cpp` (binding 4 SSBO array, `addHeapBuffer`)
- Modify: `src/render/cull.hpp`, `src/render/cull.cpp` (register stats buffer, `statsRef()`)
- Modify: `src/render/globals.hpp`, `src/render/globals.cpp`, `src/frame/default_frame.cpp` (ref plumbing)
- Modify shaders: `cull_meshes.slang`, `cull_meshlets.slang`, `draw_visbuffer.slang`, `common/cull_util.slang`, `layout_check.slang`

**Interfaces:**
- Produces: `DeviceRef<T>{uint32_t slot, elem}` (C++), `BMRef` (Slang), `bmIsNull(BMRef)`, `Bindless::addHeapBuffer(BufferHeapKind::Readback, const Buffer&) -> std::optional<uint32_t>`, `CullPasses::statsRef() -> DeviceRef<Readback>`, `makeGlobalData(..., DeviceRef<Readback>, ...)`.

- [ ] Add BMRef/DeviceRef to types.inl; switch GlobalData::readback to BM_REF; fix asserts.
- [ ] Add BufferHeapKind + addHeapBuffer to Bindless (Vulkan binding 4, cap 64).
- [ ] Register stats_ in CullPasses ctor; plumb statsRef through makeGlobalData.
- [ ] Rewrite shader readback sites to heap atomic helpers; layout_check null/store sites.
- [ ] Verify: SPIR-V compile all shaders; spirv-cross+metal compile culled shaders; Vulkan build; cube screenshot MD5 matches baseline.
- [ ] Commit.

### Task 2: Globals root ref

Push structs' `globals` fields -> BMRef(GlobalData); GlobalsRing buffers registered in globals heap (new kind); every shader `pc.globals->` -> `bmGlobals(pc.globals).` accessors in `common/globals.slang`; host upload returns refs. Verify as Task 1.

### Task 3: GPUScenePointers refs

Scene buffers registered per kind (meshes, materials, transforms, uint arrays...); accessors in scene common header; kill `entity_skin_verts` double pointer (skin-verts buffer + elem offsets). Verify as Task 1 + sandbox screenshot.

### Task 4: Geometry + remaining struct refs

GPUMesh/Meshlet fields, heads (work/meshlet/csm/gtao), lights, pgi, exposure_state (register at graph-exec allocation), transparent draws. Delete BM_PTR/DevicePtr and BLUTMOND_METAL push macro when count reaches zero.

### Task 5: Metal backend

CMake: SPIR-V -> spirv-cross MSL -> metallib (replace Slang-metal route). `src/gfx/backend/metal/`: context, resources, pipelines (argument buffers tier 2), encoder, CAMetalLayer presenter. Verify: standalone cube scene on Metal, screenshot.

### Task 6: DX12 backend (Windows)

Spike Slang->DXIL heap mapping (descriptor heaps); `src/gfx/backend/dx12/` behind neutral api types; CMake `dx12` option (fatal on non-Windows). Verify on Windows host/CI.

### Task 7: Linux/CI matrix

Presets: linux+vulkan, macos+vulkan(KosmicKrisp)+metal, windows+vulkan+dx12; shader compile loop (SPIR-V + spirv-cross) in CI.
