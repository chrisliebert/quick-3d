# Sprint S20 — Audit remediation: P0/P1 Vulkan, WebGPU, Core/Scene/Assets, and FFI safety fixes plus high-impact CPU/GPU optimizations

| Field | Value |
| :--- | :---- |
| Goal | Audit remediation: P0/P1 Vulkan, WebGPU, Core/Scene/Assets, and FFI safety fixes plus high-impact CPU/GPU optimizations |
| Dates | 2026-12-28..2027-01-11 |
| Capacity | 4 concurrent lanes |
| Status | completed |
| Updated | 2026-12-29T21:23Z |

## Progress

- **Items:** 37 total — 37 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-194 | P0 | core | done | vulkan-worker @ 2026-12-29T00:34Z | - | Vulkan: Fix double-buffered auto_instance_capacity overflow across MAX_FRAMES_IN_FLIGHT=2 (per-frame capacity + deferred buffer retirement) |
| B-195 | P0 | core | done | vulkan-worker @ 2026-12-29T00:34Z | - | Vulkan: Fix reflection probe bake (per-face UBO slot, per-layer layout transition, -up clip Y-flip cancel, mipmap chain for roughness blur) |
| B-196 | P0 | core | done | vulkan-worker @ 2026-12-29T00:34Z | - | Vulkan: Fix local shadow sparse-vs-packed slot index mismatch and clamp slot/face in vulkan_shadow_depth.vert |
| B-197 | P0 | core | done | vulkan-worker @ 2026-12-29T00:34Z | - | Vulkan: Apply vulkan_clip_matrix() to particle view_proj (fixes vertical flip and front-frustum clipping) |
| B-198 | P0 | core | done | webgpu-worker @ 2026-12-29T00:34Z | - | WebGPU: Fix spot-light shadow Y-inversion in spot_local_shadow (0.5 - ndc.y * 0.5) |
| B-199 | P0 | core | done | webgpu-worker @ 2026-12-29T00:34Z | - | WebGPU: Fix WebGL2 downlevel init failure by gating SSBOs and CubeArray texture views on adapter capabilities |
| B-200 | P0 | core | done | webgpu-worker @ 2026-12-29T00:34Z | - | WebGPU: Fix SSAO darkening OIT transparencies and additive/emissive particles (composite OIT/particles after SSAO) |
| B-201 | P0 | core | done | webgpu-worker @ 2026-12-29T00:34Z | - | WebGPU: Fix GPU/Hi-Z culling hardcoded +-100 AABBs and pass previous-frame VP to hiz_occluded |
| B-202 | P0 | ffi | done | ffi-worker @ 2026-12-29T00:34Z | - | FFI: Wrap unprotected extern C exports in catch_unwind, guard null pointers before cstr_to_string, and sanitize embedded NUL in read_console_buffer |
| B-203 | P0 | core | done | scene-worker @ 2026-12-29T00:34Z | - | Core: Write clamped max_p back in ParticleSystem::recompute_layout and guard NaN/Inf on emitter config and dt |
| B-204 | P0 | core | done | scene-worker @ 2026-12-29T00:34Z | - | Scene: Fix lossy Q3D3 OBJ cache dropping PBR/alpha/extension fields, write atomically, and cap untrusted Q3D2/Q3D3 initial allocations |
| B-205 | P1 | core | done | vulkan-p1-worker @ 2026-12-29T00:41Z | - | Vulkan: Fix cross-frame WAR hazard on shared particle_buf under MAX_FRAMES_IN_FLIGHT=2 |
| B-206 | P1 | core | done | vulkan-p1-worker @ 2026-12-29T00:41Z | - | Vulkan: Fix non-HDR swapchain fallback sharing depth_view[0]/msaa_color_view[0] across frames in flight |
| B-207 | P1 | core | done | vulkan-p1-worker @ 2026-12-29T00:41Z | - | Vulkan: Remove invalid DependencyFlags::BY_REGION from shadow render pass external dependencies |
| B-208 | P1 | core | done | vulkan-p1-worker @ 2026-12-29T00:41Z | - | Vulkan: Fix alternating-frame GI probe history divergence (ping-pong prev_frame -> frame) |
| B-209 | P1 | core | done | vulkan-p1-worker @ 2026-12-29T00:41Z | - | Vulkan: Fix mixed particle emitters using global .any() flags for Ribbon/Additive draw mode |
| B-210 | P1 | core | done | vulkan-p1-worker @ 2026-12-29T00:41Z | - | Vulkan: Bind material descriptor set in auto-batch fallback draw loop |
| B-211 | P1 | core | done | vulkan-p1-worker @ 2026-12-29T00:41Z | - | Vulkan: Fix motion blur loop skipping t=-0.5 and double-counting t=0 |
| B-212 | P1 | core | done | vulkan-p1-worker @ 2026-12-29T00:41Z | - | Vulkan: Fix non-uniform instModel normal transform, POM i==0 UV guard, and localLights transmission/iorF0 |
| B-213 | P1 | core | done | webgpu-p1-worker @ 2026-12-29T00:41Z | - | WebGPU: Honor fixed_dt in particle simulation instead of hardcoded 1/60 |
| B-214 | P1 | core | done | webgpu-p1-worker @ 2026-12-29T00:41Z | - | WebGPU: Fix particle grow dropping live particles, per-emitter Ribbon/blend override, and point-shadow bias drift vs Vulkan |
| B-215 | P1 | core | done | webgpu-p1-worker @ 2026-12-29T00:41Z | - | WebGPU: Add refraction scene_history_color lookup in vulkan.frag.wgsl and improve vulkan_oit.frag.wgsl spot/area/shadow/IBL parity |
| B-216 | P1 | core | done | webgpu-p1-worker @ 2026-12-29T00:41Z | - | WebGPU: Clamp render_to_rgba_with_format dimensions to max_texture_dimension_2d and preserve readback_cache on error |
| B-217 | P1 | core | done | scene-p1-worker @ 2026-12-29T00:41Z | - | Assets: Fix glTF cubic-spline stride/overflow, unchecked node indexing, unsorted times validation, and U8/U16 UV reads |
| B-218 | P1 | core | done | scene-p1-worker @ 2026-12-29T00:41Z | - | Assets/LOD: Guard non-multiple-of-3/OOB indices in lod.rs and formats.rs STL loader; scale mesh_world_radius by max XYZ axis |
| B-219 | P1 | core | done | scene-p1-worker @ 2026-12-29T00:41Z | - | Scene: Fix double-applied parent transform in TerrainQuadtree::sync_to_scene_graph and unchecked splat grid multiplication |
| B-220 | P1 | core | done | scene-p1-worker @ 2026-12-29T00:41Z | - | Scene: Ensure clean ancestors in SceneGraph::refresh_subtree_transforms, bounds-check mark_dirty, add cycle guard, and reuse detached nodes |
| B-221 | P1 | core | done | core-p1-worker @ 2026-12-29T00:41Z | - | Core: Guard unguarded .inverse() and NaN clamp propagation in wasm.rs, forward_plus.rs, post.rs, gi.rs, and camera.rs |
| B-222 | P1 | core | done | core-p1-worker @ 2026-12-29T00:41Z | - | Core: Fix remove_texture partial GPU state on error, pick_ray stale BVH check, remove_mesh LOD clear, and RT scratch_align headroom |
| B-223 | P2 | core | done | scene-opt-worker @ 2026-12-29T21:23Z | - | Opt(LOD): Replace O(T^2 log T) edge rebuild/sort per collapse with lazy min-BinaryHeap and closed-form 10-term quadric |
| B-224 | P2 | core | done | scene-opt-worker @ 2026-12-29T21:23Z | - | Opt(SceneGraph): Fix O(N^2) add_child dirty propagation by marking only child_id dirty |
| B-225 | P2 | core | done | vulkan-opt-worker @ 2026-12-29T21:23Z | - | Opt(Vulkan Post): Ping-pong hdr_color_image and scratch_image descriptors instead of full-res vkCmdCopyImage after every post pass |
| B-226 | P2 | core | done | vulkan-opt-worker @ 2026-12-29T21:23Z | - | Opt(Vulkan Shaders): Hoist mat4 viewProj out of 24-step SSR loop and transform lights/decals once per workgroup in vulkan_light_cull.comp |
| B-227 | P2 | core | done | vulkan-opt-worker @ 2026-12-29T21:23Z | - | Opt(Vulkan Draw/CPU): Drop double set-1 bind, sort by (double_sided, material, texture), dirty-gate Hi-Z/skin descriptor updates, reuse local_shadow_slots, drop duplicate shadow pipeline |
| B-228 | P2 | core | done | webgpu-opt-worker @ 2026-12-29T21:23Z | - | Opt(WebGPU): Cache ~34/frame create_bind_group calls, honor shadow_dirty, reuse skin/morph/instance SSBOs via write_buffer, and reuse headless offscreen texture |
| B-229 | P2 | core | done | core-opt-worker @ 2026-12-29T21:23Z | - | Opt(Core CPU): Precompute Fibonacci SH basis in GI bake, hoist inverse/light transforms in forward_plus, validate glTF anims once, clamp heightfield brush to AABB + DDA ray_hit |
| B-230 | P2 | core | done | core-opt-worker @ 2026-12-29T21:23Z | - | Opt(Assets/Memory): Avoid base64 String copy in glTF loader, MaterialDesc clone in set_mesh_material, CullBvh leaf clone, duplicate HashMap keys in objloader, and 5 Vec allocs in blend_splat_at |

## Streams

- **core** (36 items: 36 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **ffi** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `quick3d.i`, `ffi/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (0 active reservation(s), 0 dispatchable lane(s))

## Notes

- (none)
