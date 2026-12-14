# Metal backend spike findings (2026-12-14)

Status: shader-level Metal compatibility done; backend implementation blocked on
shader ABI redesign (see blockers). Vulkan remains the default backend.

## What works

- All 30 shaders compile with `slangc -target metal` after three fixes:
  - Wave intrinsics (`WaveActiveCountBits` etc.) are unavailable in Slang's
    Metal backend. `cull_meshlets`/`csm_cull_meshlets` use per-thread atomics
    under `#ifdef BLUTMOND_METAL`; Vulkan keeps wave aggregation.
  - `sphereInCsmFrustum` takes `CsmCascade` by value (Metal has no
    address-of into device buffers).
  - Mesh outputs assigned as whole structs (`verts[v] = MeshVertex(...)`,
    `prims[t] = MeshPrim(...)`) in draw_visbuffer, draw_shadow_depth,
    forward_glass, spike. SPIR-V output unchanged semantically.
- Push constants can switch to a StructuredBuffer global via the
  `BLUTMOND_METAL` macro in each shader (inactive for Vulkan builds).

## Blockers (need shader ABI redesign)

1. KernelContext flexible arrays: Slang emits a `KernelContext` struct
   holding every global bindless array (`tex[]`, `smp[]`, per-shader storage
   arrays) as flexible C99 arrays. The Metal compiler rejects multiple
   flexible arrays mid-struct (also with fixed sizes: direct texture
   arguments are capped at 128). Reproduces with a 15-line shader on
   Slang 2026.23 and 2026.24. Single flexible array + fixed sampler array
   compiles, so the limit is specifically multiple unbounded arrays.
2. Pointer-containing structs cannot be Metal buffer/constant/argument
   buffer pointee types. Our BM_PTR design stores device pointers inside
   `GlobalData`, `GPUScenePointers`, and every push struct
   (e.g. `const device GlobalData* globals`). Both Slang-native Metal and
   SPIR-V -> spirv-cross -> MSL fail downstream compile with
   "cannot be used in buffer pointee type" / "not valid for attribute
   'buffer'". This is the same wall that makes MoltenVK unusable here.

## Proposed redesign (next step)

Pointer-free shader parameters for Metal, without disturbing Vulkan:

- Push structs: scalar fields stay in the push constant; pointer fields
  resolve through a small set of buffer bindings (e.g. scene/globals/data
  buffers bound by slot), with offsets computed in-shader from a
  `device uchar*` base plus byte offset (legal in MSL).
- GlobalData/GPUScenePointers: store (slot, offset) pairs instead of
  device pointers; deref via accessor helpers per struct type.
- Bindless textures/samplers/storage: keep Vulkan descriptor layout;
  for Metal use spirv-cross argument buffers (tier 2, device argument
  buffers for the 64K-entry sampled array) generated from the SPIR-V
  built with BLUTMOND_METAL ABI. Slang-native metallibblocked by
  blocker 1 regardless.

Toolchain notes: `xcodebuild -downloadComponent MetalToolchain` is
required on this machine for the `metal`/`metallib` tools (Xcode 27 does
not ship them by default). spirv-cross is available via Homebrew.

## Follow-up experiments (2026-12-14)

- Hand-written MSL probes: discrete SSBO params whose structs contain
  nested device pointers (3 levels, const fields) compile fine. The
  pointee restriction only bites constant structs and argument-buffer
  structs. So Slang-native metallib would work for push/SSBO data if
  not for blocker 1.
- spirv-cross route fails differently: it emits double pointers
  (`const device float3* const device *`) for pointer fields of structs
  stored in buffers, which Metal rejects in pointee types. No spirv-cross
  option avoids this for nested pointer structs.
- Slang descriptor-heap bindless (`ResourceDescriptorHeap[...]`) is
  reported unavailable on the Metal target.
- KernelContext field order follows first-use order in the entry point;
  binding-number reordering does not change it. Force-inlining helpers
  (`[ForceInline]`) removes helper functions but KernelContext is still
  emitted for the entry point. Entry-point array parameters with
  `[[vk::binding]]` are unsupported.
- Conclusion: both toolchains require stored pointers to be eliminated
  from GPU structs (flatten to addresses/offsets with accessor helpers)
  before Metal can compile our shaders. That redesign touches every
  BM_PTR dereference site (~600) and is the next work item, behind the
  existing BLUTMOND_METAL macro switches.
