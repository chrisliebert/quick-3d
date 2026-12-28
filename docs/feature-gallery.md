# Feature Gallery

Visual reference gallery for **`quick-3d`** rendering features (GH #48). Every
entry displays **two** headless renders side by side:

1. **Procedural (`test.bin.gz`, `480×270`)** — committed, unlicensed scene
   stored under [`docs/screenshots/gallery/procedural/`](screenshots/gallery/procedural/).
   This is the **sole scene used by the headless E2E regression suite**
   ([`tests/feature_gallery_e2e.rs`](../tests/feature_gallery_e2e.rs)), so CI is
   fast, deterministic, and completely free of external asset dependencies.
2. **Beach Diorama (`models/scene.obj`, `640×360`)** — detailed showcase scene
   stored under [`docs/screenshots/gallery/beach/`](screenshots/gallery/beach/)
   (optional local asset; see [`beach-scene.md`](beach-scene.md)).

Every feature pairs those renders with a minimal Rust snippet from
[`examples/common/gallery.rs`](../examples/common/gallery.rs), a CLI command via
[`examples/feature_gallery.rs`](../examples/feature_gallery.rs), and a dedicated
`#[test]` that verifies non-blank output, repeat determinism
(`pixel_sha256_match`, except GPU-atomic `particles`), behavioral delta against
a contrasting toggle state, and golden-image regression comparison (emitting
`diff_heatmap.png`, `side_by_side.png`, and `compare_report.json` under
`target/e2e_diffs/gallery/procedural/<id>/` on failure).

---

## Quick Commands

```powershell
# List all 25 gallery features
cargo run --example feature_gallery -- list

# Capture both profiles (or just one: --profile procedural|beach|all)
cargo run --example feature_gallery -- capture --profile all
cargo run --example feature_gallery -- capture --profile procedural --feature ray_tracing

# Verify committed procedural goldens (exact SHA-256 or tolerant cross-driver)
cargo run --example feature_gallery -- verify --profile procedural --tier exact
cargo run --example feature_gallery -- verify --profile procedural --tier tolerant

# Re-bless golden PNGs + metadata JSON after an intentional visual change
cargo run --example feature_gallery -- bless --profile procedural
cargo run --example feature_gallery -- bless --profile beach

# Run the full 25-test headless E2E suite (uses test.bin.gz ONLY)
cargo test --test feature_gallery_e2e
$env:Q3D_GALLERY_EXACT = "1"; cargo test --test feature_gallery_e2e
```

---

## Gallery Index (25 Features)

| Feature | Category | MSAA | RT | Procedural (E2E) | Beach Showcase | E2E Test | Delta Guard |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| [Default PBR Baseline](#default-pbr-baseline) | Core | 1× | - | [`baseline.png`](screenshots/gallery/procedural/baseline.png) | [`baseline.png`](screenshots/gallery/beach/baseline.png) | `gallery_baseline` | non-blank + determinism + golden |
| [Orthographic Camera](#orthographic-camera) | Camera | 1× | - | [`camera_ortho.png`](screenshots/gallery/procedural/camera_ortho.png) | [`camera_ortho.png`](screenshots/gallery/beach/camera_ortho.png) | `gallery_camera_ortho` | non-blank + determinism + golden |
| [Skybox Disabled](#skybox-disabled) | Atmosphere | 1× | - | [`skybox_off.png`](screenshots/gallery/procedural/skybox_off.png) | [`skybox_off.png`](screenshots/gallery/beach/skybox_off.png) | `gallery_skybox_off` | vs `skybox enabled` |
| [Cascaded Directional Shadows](#cascaded-directional-shadows) | Lighting | 1× | - | [`shadows.png`](screenshots/gallery/procedural/shadows.png) | [`shadows.png`](screenshots/gallery/beach/shadows.png) | `gallery_shadows` | vs `shadows off` |
| [Multi-Directional Lights](#multi-directional-lights) | Lighting | 1× | - | [`multi_directional.png`](screenshots/gallery/procedural/multi_directional.png) | [`multi_directional.png`](screenshots/gallery/beach/multi_directional.png) | `gallery_multi_directional` | vs `default single sun` |
| [Dynamic Point & Spot Lights](#dynamic-point--spot-lights) | Lighting | 1× | - | [`local_lights.png`](screenshots/gallery/procedural/local_lights.png) | [`local_lights.png`](screenshots/gallery/beach/local_lights.png) | `gallery_local_lights` | vs `local lights disabled` |
| [Rect & Tube Area Lights](#rect--tube-area-lights) | Lighting | 1× | - | [`area_lights.png`](screenshots/gallery/procedural/area_lights.png) | [`area_lights.png`](screenshots/gallery/beach/area_lights.png) | `gallery_area_lights` | vs `area lights disabled` |
| [Local-Light Cube Shadows](#local-light-cube-shadows) | Lighting | 1× | - | [`local_shadows.png`](screenshots/gallery/procedural/local_shadows.png) | [`local_shadows.png`](screenshots/gallery/beach/local_shadows.png) | `gallery_local_shadows` | vs `local shadows off` |
| [SH L2 GI Probe Volume](#sh-l2-gi-probe-volume) | Lighting | 1× | - | [`gi_probes.png`](screenshots/gallery/procedural/gi_probes.png) | [`gi_probes.png`](screenshots/gallery/beach/gi_probes.png) | `gallery_gi_probes` | vs `GI disabled` |
| [Screen-Space Reflections](#screen-space-reflections) | Reflections & RT | 1× | - | [`reflections_ssr.png`](screenshots/gallery/procedural/reflections_ssr.png) | [`reflections_ssr.png`](screenshots/gallery/beach/reflections_ssr.png) | `gallery_reflections_ssr` | vs `reflections disabled` |
| [Hardware Ray Tracing](#hardware-ray-tracing) | Reflections & RT | 1× | yes | [`ray_tracing.png`](screenshots/gallery/procedural/ray_tracing.png) | [`ray_tracing.png`](screenshots/gallery/beach/ray_tracing.png) | `gallery_ray_tracing` | vs `RT off` (`ray_tracing_active`) |
| [Baked Reflection Probe (PCC)](#baked-reflection-probe-pcc) | Reflections & RT | 1× | - | [`reflection_probe.png`](screenshots/gallery/procedural/reflection_probe.png) | [`reflection_probe.png`](screenshots/gallery/beach/reflection_probe.png) | `gallery_reflection_probe` | vs `reflections disabled` |
| [Weighted Blended OIT](#weighted-blended-oit) | Reflections & RT | 1× | - | [`oit.png`](screenshots/gallery/procedural/oit.png) | [`oit.png`](screenshots/gallery/beach/oit.png) | `gallery_oit` | non-blank + determinism + golden |
| [HDR Exposure (ACES)](#hdr-exposure-aces) | Post-Processing | 1× | - | [`tonemap_exposure.png`](screenshots/gallery/procedural/tonemap_exposure.png) | [`tonemap_exposure.png`](screenshots/gallery/beach/tonemap_exposure.png) | `gallery_tonemap_exposure` | vs `exposure 1.0` |
| [AgX Tonemapper](#agx-tonemapper) | Post-Processing | 1× | - | [`tonemap_agx.png`](screenshots/gallery/procedural/tonemap_agx.png) | [`tonemap_agx.png`](screenshots/gallery/beach/tonemap_agx.png) | `gallery_tonemap_agx` | vs `tonemap none` |
| [Reinhard Tonemapper](#reinhard-tonemapper) | Post-Processing | 1× | - | [`tonemap_reinhard.png`](screenshots/gallery/procedural/tonemap_reinhard.png) | [`tonemap_reinhard.png`](screenshots/gallery/beach/tonemap_reinhard.png) | `gallery_tonemap_reinhard` | vs `tonemap ACES` |
| [Linear HDR Distance & Height Fog](#linear-hdr-distance--height-fog) | Atmosphere | 1× | - | [`fog.png`](screenshots/gallery/procedural/fog.png) | [`fog.png`](screenshots/gallery/beach/fog.png) | `gallery_fog` | vs `fog disabled` |
| [Bloom & SSAO Compositor](#bloom--ssao-compositor) | Post-Processing | 1× | - | [`bloom_ssao.png`](screenshots/gallery/procedural/bloom_ssao.png) | [`bloom_ssao.png`](screenshots/gallery/beach/bloom_ssao.png) | `gallery_bloom_ssao` | vs `bloom & SSAO zeroed` |
| [Depth of Field Bokeh](#depth-of-field-bokeh) | Post-Processing | 1× | - | [`dof.png`](screenshots/gallery/procedural/dof.png) | [`dof.png`](screenshots/gallery/beach/dof.png) | `gallery_dof` | vs `DoF disabled` |
| [Camera Motion Blur](#camera-motion-blur) | Post-Processing | 1× | - | [`motion_blur.png`](screenshots/gallery/procedural/motion_blur.png) | [`motion_blur.png`](screenshots/gallery/beach/motion_blur.png) | `gallery_motion_blur` | vs `motion blur disabled` |
| [3D LUT Color Grading](#3d-lut-color-grading) | Post-Processing | 1× | - | [`color_grading_lut.png`](screenshots/gallery/procedural/color_grading_lut.png) | [`color_grading_lut.png`](screenshots/gallery/beach/color_grading_lut.png) | `gallery_color_grading_lut` | vs `LUT disabled` |
| [FXAA Anti-Aliasing](#fxaa-anti-aliasing) | Post-Processing | 1× | - | [`fxaa.png`](screenshots/gallery/procedural/fxaa.png) | [`fxaa.png`](screenshots/gallery/beach/fxaa.png) | `gallery_fxaa` | vs `FXAA disabled` |
| [Clustered Screen-Space Decals](#clustered-screen-space-decals) | World Effects | 1× | - | [`decals.png`](screenshots/gallery/procedural/decals.png) | [`decals.png`](screenshots/gallery/beach/decals.png) | `gallery_decals` | vs `decals disabled` |
| [GPU Compute Particles](#gpu-compute-particles) | World Effects | 1× | - | [`particles.png`](screenshots/gallery/procedural/particles.png) | [`particles.png`](screenshots/gallery/beach/particles.png) | `gallery_particles` | vs `particles disabled` (tolerant) |
| [MSAA Overlay Grid & Axes](#msaa-overlay-grid--axes) | Tools & Debug | 4× | - | [`overlay_grid.png`](screenshots/gallery/procedural/overlay_grid.png) | [`overlay_grid.png`](screenshots/gallery/beach/overlay_grid.png) | `gallery_overlay_grid` | vs `empty overlay` (GH #51 guard) |

---

## Core & Camera

### Default PBR Baseline

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Default PBR Baseline](screenshots/gallery/procedural/baseline.png) | ![Beach Default PBR Baseline](screenshots/gallery/beach/baseline.png) |

Default PBR lit scene with directional sun, procedural skybox, 3-cascade shadows, and ACES tonemapping.

```rust
renderer.set_shadows_enabled(true);
renderer.set_skybox_enabled(true);
renderer.set_tonemap_mode(TonemapMode::Aces);
renderer.set_exposure(1.0);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature baseline`
- **Test:** `cargo test --test feature_gallery_e2e gallery_baseline`

### Orthographic Camera

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Orthographic Camera](screenshots/gallery/procedural/camera_ortho.png) | ![Beach Orthographic Camera](screenshots/gallery/beach/camera_ortho.png) |

Parallel orthographic projection built with `Camera::orthographic_size`.

```rust
let mut cam = Camera::orthographic_size(width, height, ortho_size, 0.1, far);
cam.position = eye;
cam.direction = (target - eye).normalize_or_zero();
cam.modelview_matrix = Mat4::look_at_rh(eye, target, Vec3::Y).to_cols_array_2d();
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature camera_ortho`
- **Test:** `cargo test --test feature_gallery_e2e gallery_camera_ortho`

### Skybox Disabled

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Skybox Disabled](screenshots/gallery/procedural/skybox_off.png) | ![Beach Skybox Disabled](screenshots/gallery/beach/skybox_off.png) |

Disables the procedural skybox pass so geometry renders cleanly against the clear color.

```rust
renderer.set_skybox_enabled(false);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature skybox_off`
- **Test:** `cargo test --test feature_gallery_e2e gallery_skybox_off`

---

## Lighting & Shadows

### Cascaded Directional Shadows

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Cascaded Directional Shadows](screenshots/gallery/procedural/shadows.png) | ![Beach Cascaded Directional Shadows](screenshots/gallery/beach/shadows.png) |

3-cascade PCF directional shadow mapping (`set_shadow_cascades(3)`). Verified against shadows disabled.

```rust
renderer.set_shadows_enabled(true);
renderer.set_shadow_cascades(3);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature shadows`
- **Test:** `cargo test --test feature_gallery_e2e gallery_shadows`

### Multi-Directional Lights

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Multi-Directional Lights](screenshots/gallery/procedural/multi_directional.png) | ![Beach Multi-Directional Lights](screenshots/gallery/beach/multi_directional.png) |

3-point lighting with warm sunset key, cool sky fill, and rim directional lights (`MAX_DIRECTIONAL_LIGHTS = 4`).

```rust
renderer.set_directional_light(0, DirectionalLight::new(Vec3::new(-0.85, -0.35, -0.40).normalize(), [1.0, 0.62, 0.30], 2.1, true));
renderer.add_directional_light(DirectionalLight::new(Vec3::new(0.75, -0.45, 0.50).normalize(), [0.35, 0.58, 1.0], 0.95, false));
renderer.add_directional_light(DirectionalLight::new(Vec3::new(0.10, -0.25, 0.92).normalize(), [1.0, 0.48, 0.25], 0.75, false));
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature multi_directional`
- **Test:** `cargo test --test feature_gallery_e2e gallery_multi_directional`

### Dynamic Point & Spot Lights

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Dynamic Point & Spot Lights](screenshots/gallery/procedural/local_lights.png) | ![Beach Dynamic Point & Spot Lights](screenshots/gallery/beach/local_lights.png) |

Warm orange point light, cool cyan fill light, and focused golden spotlight via the Forward3D light SSBO.

```rust
renderer.set_local_lights_enabled(true);
renderer.set_forward_plus_enabled(true);
renderer.add_point_light(warm_pos, [1.0, 0.42, 0.10], intensity, range);
renderer.add_point_light(cool_pos, [0.10, 0.72, 1.0], intensity, range);
renderer.add_spot_light(spot_pos, [1.0, 0.92, 0.68], spot_intensity, spot_range, spot_dir, 0.38, 0.65);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature local_lights`
- **Test:** `cargo test --test feature_gallery_e2e gallery_local_lights`

### Rect & Tube Area Lights

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Rect & Tube Area Lights](screenshots/gallery/procedural/area_lights.png) | ![Beach Rect & Tube Area Lights](screenshots/gallery/beach/area_lights.png) |

Warm storefront rect light and cool teal neon tube light shaded via representative-point LTC approximation.

```rust
renderer.add_rect_light(rect_pos, [1.0, 0.68, 0.28], 10.0, range, normal, Vec3::X, half_w, half_h);
renderer.add_tube_light(tube_pos, [0.18, 0.88, 1.0], 9.0, range, Vec3::X, half_len, radius);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature area_lights`
- **Test:** `cargo test --test feature_gallery_e2e gallery_area_lights`

### Local-Light Cube Shadows

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Local-Light Cube Shadows](screenshots/gallery/procedural/local_shadows.png) | ![Beach Local-Light Cube Shadows](screenshots/gallery/beach/local_shadows.png) |

Warm point light casting omnidirectional shadows via the cube-array atlas.

```rust
renderer.set_local_lights_enabled(true);
renderer.add_point_light(lamp_pos, [1.0, 0.82, 0.52], intensity, range);
renderer.set_local_light_shadows_enabled(true);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature local_shadows`
- **Test:** `cargo test --test feature_gallery_e2e gallery_local_shadows`

### SH L2 GI Probe Volume

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural SH L2 GI Probe Volume](screenshots/gallery/procedural/gi_probes.png) | ![Beach SH L2 GI Probe Volume](screenshots/gallery/beach/gi_probes.png) |

Baked `4×2×3` spherical-harmonics L2 irradiance probe grid adding indirect bounce lighting.

```rust
renderer.set_gi_grid_config(GiProbeGridConfig {
    origin,
    spacing,
    dimensions: [4, 2, 3],
    enabled: true,
    intensity: 1.4,
    ..GiProbeGridConfig::default()
});
renderer.bake_gi_probes()?;
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature gi_probes`
- **Test:** `cargo test --test feature_gallery_e2e gallery_gi_probes`

---

## Reflections & Ray Tracing

### Screen-Space Reflections

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Screen-Space Reflections](screenshots/gallery/procedural/reflections_ssr.png) | ![Beach Screen-Space Reflections](screenshots/gallery/beach/reflections_ssr.png) |

Full-resolution SSR history resolve across floors, water, and glass windows.

```rust
renderer.set_reflections_enabled(true);
renderer.set_ray_tracing_enabled(false);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature reflections_ssr`
- **Test:** `cargo test --test feature_gallery_e2e gallery_reflections_ssr`

### Hardware Ray Tracing

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Hardware Ray Tracing](screenshots/gallery/procedural/ray_tracing.png) | ![Beach Hardware Ray Tracing](screenshots/gallery/beach/ray_tracing.png) |

`VK_KHR_ray_query` ray-traced occlusion shadows and reflections enabled on live RTX hardware (note the crisp umbrella shadow across the sand and chairs on the beach diorama). Verifies `stats.ray_tracing_active == true` and pixel delta vs raster/SSR; skips gracefully when unsupported.

```rust
if renderer.is_ray_tracing_supported() {
    renderer.set_reflections_enabled(true);
    renderer.set_ray_tracing_enabled(true);
}
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature ray_tracing`
- **Test:** `cargo test --test feature_gallery_e2e gallery_ray_tracing`

### Baked Reflection Probe (PCC)

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Baked Reflection Probe (PCC)](screenshots/gallery/procedural/reflection_probe.png) | ![Beach Baked Reflection Probe (PCC)](screenshots/gallery/beach/reflection_probe.png) |

Cubemap reflection probe with parallax-corrected proxy bounds baked from the scene center.

```rust
renderer.add_reflection_probe_with_bounds(pos, r * 1.4, min_bounds, max_bounds)?;
renderer.bake_reflection_probes(&shader, &camera)?;
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature reflection_probe`
- **Test:** `cargo test --test feature_gallery_e2e gallery_reflection_probe`

### Weighted Blended OIT

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Weighted Blended OIT](screenshots/gallery/procedural/oit.png) | ![Beach Weighted Blended OIT](screenshots/gallery/beach/oit.png) |

Weighted blended order-independent transparency pass enabled in the compositor chain.

```rust
renderer.set_oit_enabled(true);
renderer.set_post_pass_enabled(PostPass::Oit, true);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature oit`
- **Test:** `cargo test --test feature_gallery_e2e gallery_oit`

---

## Post-Processing & Atmosphere

### HDR Exposure (ACES)

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural HDR Exposure (ACES)](screenshots/gallery/procedural/tonemap_exposure.png) | ![Beach HDR Exposure (ACES)](screenshots/gallery/beach/tonemap_exposure.png) |

Linear HDR render target with Narkowicz ACES tonemapping and exposure boosted to `2.0`.

```rust
renderer.set_tonemap_mode(TonemapMode::Aces);
renderer.set_exposure(2.0);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature tonemap_exposure`
- **Test:** `cargo test --test feature_gallery_e2e gallery_tonemap_exposure`

### AgX Tonemapper

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural AgX Tonemapper](screenshots/gallery/procedural/tonemap_agx.png) | ![Beach AgX Tonemapper](screenshots/gallery/beach/tonemap_agx.png) |

Highlight-preserving AgX tonemapping compared against un-tonemapped output (`TonemapMode::None`).

```rust
renderer.set_tonemap_mode(TonemapMode::Agx);
renderer.set_exposure(1.3);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature tonemap_agx`
- **Test:** `cargo test --test feature_gallery_e2e gallery_tonemap_agx`

### Reinhard Tonemapper

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Reinhard Tonemapper](screenshots/gallery/procedural/tonemap_reinhard.png) | ![Beach Reinhard Tonemapper](screenshots/gallery/beach/tonemap_reinhard.png) |

Classic Reinhard tone curve compared against ACES filmic tonemapping.

```rust
renderer.set_tonemap_mode(TonemapMode::Reinhard);
renderer.set_exposure(1.2);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature tonemap_reinhard`
- **Test:** `cargo test --test feature_gallery_e2e gallery_tonemap_reinhard`

### Linear HDR Distance & Height Fog

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Linear HDR Distance & Height Fog](screenshots/gallery/procedural/fog.png) | ![Beach Linear HDR Distance & Height Fog](screenshots/gallery/beach/fog.png) |

Exponential distance and height mist reconstructed from the depth buffer in `shaders/post_composite.comp`.

```rust
let mut fog = FogConfig::default();
fog.enabled = true;
fog.color = [0.64, 0.74, 0.86];
fog.density = 0.65 / r;
fog.start_distance = r * 0.40;
fog.height_density = 0.35 / r;
fog.max_opacity = 0.72;
renderer.set_fog_config(fog);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature fog`
- **Test:** `cargo test --test feature_gallery_e2e gallery_fog`

### Bloom & SSAO Compositor

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Bloom & SSAO Compositor](screenshots/gallery/procedural/bloom_ssao.png) | ![Beach Bloom & SSAO Compositor](screenshots/gallery/beach/bloom_ssao.png) |

Separable Gaussian HDR bloom glow combined with screen-space ambient occlusion.

```rust
renderer.set_bloom_config(BloomConfig { threshold: 0.45, knee: 0.35, intensity: 0.9, ..BloomConfig::default() });
renderer.set_ssao_config(SsaoConfig { radius: 0.85, intensity: 1.8, power: 1.5, ..SsaoConfig::default() });
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature bloom_ssao`
- **Test:** `cargo test --test feature_gallery_e2e gallery_bloom_ssao`

### Depth of Field Bokeh

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Depth of Field Bokeh](screenshots/gallery/procedural/dof.png) | ![Beach Depth of Field Bokeh](screenshots/gallery/beach/dof.png) |

Circle-of-confusion depth-of-field bokeh blur driven by scene depth.

```rust
renderer.set_dof_config(DepthOfFieldConfig {
    enabled: true,
    focus_distance: r * 0.50,
    focus_range: r * 0.14,
    max_blur_radius: 10.0,
    near_blur_scale: 1.2,
});
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature dof`
- **Test:** `cargo test --test feature_gallery_e2e gallery_dof`

### Camera Motion Blur

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Camera Motion Blur](screenshots/gallery/procedural/motion_blur.png) | ![Beach Camera Motion Blur](screenshots/gallery/beach/motion_blur.png) |

Velocity-driven directional streak blur computed from previous-frame view-projection reprojection.

```rust
renderer.set_motion_blur_config(MotionBlurConfig {
    enabled: true,
    strength: 1.4,
    max_velocity_px: 28.0,
    sample_count: 12,
});
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature motion_blur`
- **Test:** `cargo test --test feature_gallery_e2e gallery_motion_blur`

### 3D LUT Color Grading

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural 3D LUT Color Grading](screenshots/gallery/procedural/color_grading_lut.png) | ![Beach 3D LUT Color Grading](screenshots/gallery/beach/color_grading_lut.png) |

Golden-hour highlight and cool teal shadow split-toning via a `16³` 3D color LUT.

```rust
renderer.set_lut_data(DEFAULT_LUT_SIZE, &lut_data)?;
renderer.set_lut_config(LutConfig { enabled: true, intensity: 1.0, size: DEFAULT_LUT_SIZE });
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature color_grading_lut`
- **Test:** `cargo test --test feature_gallery_e2e gallery_color_grading_lut`

### FXAA Anti-Aliasing

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural FXAA Anti-Aliasing](screenshots/gallery/procedural/fxaa.png) | ![Beach FXAA Anti-Aliasing](screenshots/gallery/beach/fxaa.png) |

Compute-pass Fast Approximate Anti-Aliasing (`FxaaQuality::High`).

```rust
renderer.set_fxaa_config(FxaaConfig::from_quality(FxaaQuality::High, true));
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature fxaa`
- **Test:** `cargo test --test feature_gallery_e2e gallery_fxaa`

---

## World Effects & Tools

### Clustered Screen-Space Decals

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural Clustered Screen-Space Decals](screenshots/gallery/procedural/decals.png) | ![Beach Clustered Screen-Space Decals](screenshots/gallery/beach/decals.png) |

Oriented box decals (`Alpha` & `Additive`) projected via the Forward3D cluster grid.

```rust
let mut desc = DecalDesc::new(transform, [0.95, 0.18, 0.18, 0.85]);
desc.blend_mode = DecalBlendMode::Alpha;
renderer.add_decal(desc);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature decals`
- **Test:** `cargo test --test feature_gallery_e2e gallery_decals`

### GPU Compute Particles

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural GPU Compute Particles](screenshots/gallery/procedural/particles.png) | ![Beach GPU Compute Particles](screenshots/gallery/beach/particles.png) |

Additive sparks and alpha-blended mist simulated on the GPU (`fixed_dt = 1/60`). Validated with tolerant similarity (`ssim >= 0.90`, `rmse <= 15.0`) because `shaders/particle_update.comp` uses `atomicAdd` spawn ordering.

```rust
renderer.set_particles_enabled(true);
renderer.add_particle_emitter(ParticleEmitterConfig {
    mode: ParticleRenderMode::Billboard,
    blend_mode: ParticleBlendMode::Additive,
    emit_rate: 180.0,
    max_particles: 512,
    ..ParticleEmitterConfig::default()
});
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature particles`
- **Test:** `cargo test --test feature_gallery_e2e gallery_particles`

### MSAA Overlay Grid & Axes

| Procedural (`test.bin.gz` — E2E) | Beach Diorama (`models/scene.obj`) |
| :---: | :---: |
| ![Procedural MSAA Overlay Grid & Axes](screenshots/gallery/procedural/overlay_grid.png) | ![Beach MSAA Overlay Grid & Axes](screenshots/gallery/beach/overlay_grid.png) |

World grid and RGB XYZ axis gizmo rendered over an MSAA `4×` post-processed frame (regression guard for GH #51).

```rust
let mut batch = OverlayBatch::new();
batch.add_grid(10, step, [0.42, 0.56, 0.72, 0.80]);
batch.add_axis_gizmo(origin, step * 3.0);
renderer.set_overlay_batch(batch);
```

- **Capture:** `cargo run --example feature_gallery -- capture --profile all --feature overlay_grid`
- **Test:** `cargo test --test feature_gallery_e2e gallery_overlay_grid`

---

## Adding a New Gallery Entry

1. Append a `GalleryFeature` entry to `FEATURES` in [`examples/common/gallery.rs`](../examples/common/gallery.rs).
2. Add a corresponding `#[test] fn gallery_<id>()` in [`tests/feature_gallery_e2e.rs`](../tests/feature_gallery_e2e.rs).
3. Run `cargo run --example feature_gallery -- bless --profile all --feature <id>` to generate both `procedural/<id>.png` and `beach/<id>.png` (+ `.meta.json`).
4. Add a side-by-side section to this page.
5. Verify with `$env:Q3D_GALLERY_EXACT = "1"; cargo test --test feature_gallery_e2e`.
