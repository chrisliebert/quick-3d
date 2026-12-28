// Copyright (C) 2016-2026 Chris Liebert
// TypeScript declarations for quick-3d WebGPU/WASM browser builds (B-170).
//
// Covers:
//   - `examples-wasm/src/scene.rs` (`WasmSceneViewer` built with `--features webgpu,wasm-export`)
//   - `examples-wasm/src/lib.rs` (`wasm_triangle` built with `--features wasm-export`)
//   - `src/renderer/wasm.rs` (`WebGpuRenderer`, `BackendCapabilities`, `RenderStats`, `TonemapMode`)
//   - `src/backend/webgpu/mod.rs` (`WebGpuBackendPreference`, `WebGpuConfig`)
//   - Standard `wasm-bindgen --target web` initialization entrypoints.

export type BackendKind = "vulkan" | "metal" | "webgpu" | "webgl2";

/** Numeric backend codes shared with `quick3d.h` (`renderer_preferred_backend` / `renderer_backend_kind`). */
export const enum BackendKindCode {
  Auto = 0,
  Vulkan = 1,
  Metal = 2,
  WebGpu = 3,
}

/** High-level adapter selection strategy matching `quick3d::webgpu::WebGpuBackendPreference`. */
export type WebGpuBackendPreference = "auto" | "webgpu-only" | "webgl2";

/** Adapter power profile matching `wgpu::PowerPreference`. */
export type PowerPreference = "low-power" | "high-performance";

/** Supported MSAA sample counts (clamped to adapter limits at runtime). */
export type MsaaSampleCount = 1 | 2 | 4;

/** HDR-to-LDR tonemapping curve matching `quick3d::renderer_wasm::TonemapMode`. */
export type TonemapMode = "aces" | "agx" | "reinhard" | "none";

/** Canonical compositor pass identifiers matching `quick3d::renderer_wasm::PostPass`. */
export type PostPassName =
  | "lit"
  | "ssao"
  | "ssr"
  | "oit"
  | "bloom"
  | "tonemap"
  | "fxaa"
  | "ui";

/** Bitmask representation of executed compositor passes (`PostPassSet`). */
export const enum PostPassBit {
  Lit = 1,
  Ssr = 2,
  Bloom = 4,
  Tonemap = 8,
  Ui = 16,
  Ssao = 32,
  Oit = 64,
  Fxaa = 128,
}

/** Configuration mirror of `quick3d::webgpu::WebGpuConfig`. */
export interface WebGpuConfig {
  /** Preferred GPU adapter power profile (default: `"high-performance"`). */
  powerPreference?: PowerPreference;
  /** High-level backend selection strategy (default: `"auto"`). */
  backendPreference?: WebGpuBackendPreference;
  /** Requested MSAA sample count (`1`, `2`, or `4`; clamped to adapter limits). */
  msaaSamples?: MsaaSampleCount;
  /** Prefer FIFO/VSync presentation when supported by the surface (default: `true`). */
  vsync?: boolean;
  /** Force software/fallback adapter selection when available (default: `false`). */
  forceFallbackAdapter?: boolean;
}

/** Portable capability summary mirroring `quick3d::BackendCapabilities`. */
export interface BackendCapabilities {
  /** Compute shader dispatch is available. */
  compute: boolean;
  /** Storage buffers (SSBOs) are supported in shaders. */
  storage_buffers: boolean;
  /** Shader `f16` extension (`shader-f16`) is supported. */
  float16: boolean;
  /** Linear filtering on `Rgba32Float`/`R32Float` textures is supported. */
  float32_filterable: boolean;
  /** Hardware multi-draw indirect is supported (not emulated). */
  multi_draw_indirect: boolean;
  /** `draw_indirect_count` / `multi_draw_indexed_indirect_count` is supported. */
  draw_indirect_count: boolean;
  /** Maximum anisotropic filtering level (`1.0` disables anisotropy). */
  max_anisotropy: number;
  /** Maximum MSAA sample count supported for core color/depth attachments (`1`, `2`, or `4`). */
  max_sample_count: MsaaSampleCount | number;
  /** Maximum byte size of a single storage buffer binding. */
  max_storage_buffer_binding_size: number;
  /** Maximum storage buffers accessible in a single shader stage. */
  max_storage_buffers_per_shader_stage: number;
  /** Maximum 2D texture width/height dimension. */
  max_texture_dimension_2d: number;
  /** Hardware ray tracing (inline ray query / RT pipelines) is supported. */
  ray_tracing_supported: boolean;
}

/**
 * Parsed JSON payload returned by `WasmSceneViewer.capabilitiesJson()`.
 * Matches the exact object keys formatted in `examples-wasm/src/scene.rs`.
 */
export interface BackendCapabilitiesJson {
  downlevel: boolean;
  compute: boolean;
  storage_buffers: boolean;
  forward_plus: boolean;
  bloom: boolean;
  ssao: boolean;
  fxaa: boolean;
  hiz: boolean;
  gpu_particles: boolean;
  float16: boolean;
  float32_filterable: boolean;
  max_anisotropy: number;
  max_sample_count: number;
  max_texture_dimension_2d: number;
  ray_tracing_supported: boolean;
}

/** Portable mirror of `quick3d::renderer_wasm::RenderStats`. */
export interface RenderStats {
  visible_objects: number;
  total_objects: number;
  culled_objects: number;
  draw_calls: number;
  visible_triangles: number;
  cpu_frame_ms: number;
  shadow_pass_rendered: boolean;
  reflections_pass_rendered: boolean;
  ray_tracing_active: boolean;
  msaa_samples: number;
  active_lights: number;
  shadow_cascades: number;
  hdr_target: boolean;
  reflection_probes: number;
  lod_selections: number;
  auto_batches: number;
  forward_plus: boolean;
  /** Bitmask of `PostPassBit` flags executed during the frame. */
  post_passes: number;
}

/**
 * Parsed JSON payload returned by `WasmSceneViewer.renderFrame(dtSeconds)`.
 * Matches the exact object keys formatted in `examples-wasm/src/scene.rs`.
 */
export interface WasmFrameStatsJson {
  frame: number;
  visible_objects: number;
  total_objects: number;
  culled_objects: number;
  draw_calls: number;
  visible_triangles: number;
  active_lights: number;
  msaa_samples: number;
  shadow_pass: boolean;
  forward_plus: boolean;
  downlevel: boolean;
  device_lost: boolean;
  backend: BackendKind | string;
  adapter: string;
  scene: string;
  camera: [number, number, number];
  max_msaa: number;
}

/** Post-processing config mirrors matching `src/renderer/wasm.rs`. */
export interface BloomConfig {
  threshold: number;
  knee: number;
  intensity: number;
  mip_levels: number;
  blur_sigma: number;
}

export interface SsaoConfig {
  radius: number;
  bias: number;
  intensity: number;
  power: number;
}

export type FxaaQuality = "low" | "medium" | "high" | "extreme";

export interface FxaaConfig {
  enabled: boolean;
  quality: FxaaQuality;
  edge_threshold: number;
  edge_threshold_min: number;
  subpix_quality: number;
}

export interface FogConfig {
  enabled: boolean;
  color: [number, number, number];
  density: number;
  start_distance: number;
  max_opacity: number;
  height_density: number;
  height_falloff: number;
  height_base: number;
  horizon_color: [number, number, number];
  aerial_perspective: number;
  sun_color: [number, number, number];
  sun_intensity: number;
  sun_exponent: number;
}

export interface SamplerConfig {
  anisotropy: number;
  mip_lod_bias: number;
}

export interface LutConfig {
  enabled: boolean;
  intensity: number;
  size: number;
}

export interface DepthOfFieldConfig {
  enabled: boolean;
  focus_distance: number;
  focus_range: number;
  max_blur_radius: number;
}

export interface MotionBlurConfig {
  enabled: boolean;
  strength: number;
  max_pixels: number;
  samples: number;
}

/**
 * TypeScript contract mirroring the Rust `quick3d::renderer_wasm::WebGpuRenderer` API
 * for custom `wasm-bindgen` browser hosts embedding `quick-3d` directly.
 *
 * Note: the crate's default `wasm_scene` artifact exposes {@link WasmSceneViewer},
 * which wraps `WebGpuRenderer` with a camera controller and scene loader.
 */
export interface WebGpuRendererContract {
  backendName(): "webgpu";
  capabilities(): BackendCapabilities;
  isDownlevel(): boolean;
  adapterBackendName(): BackendKind | string;
  adapterName(): string;
  activeFeatureReport(): string;
  msaaSamples(): number;
  setMsaaSamples(samples: MsaaSampleCount | number): void;
  setShadowsEnabled(enabled: boolean): void;
  setSkyboxEnabled(enabled: boolean): void;
  setForwardPlusEnabled(enabled: boolean): void;
  setOitEnabled(enabled: boolean): void;
  setTonemappingEnabled(enabled: boolean): void;
  setTonemapMode(mode: TonemapMode): void;
  setExposure(exposure: number): void;
  setBloomEnabled(enabled: boolean): void;
  setSsaoEnabled(enabled: boolean): void;
  setFxaaEnabled(enabled: boolean): void;
  setFogEnabled(enabled: boolean): void;
  setLocalLightsEnabled(enabled: boolean): void;
  addPointLight(
    position: [number, number, number],
    color: [number, number, number],
    intensity: number,
    range: number,
  ): void;
  isDeviceLost(): boolean;
  lastStats(): RenderStats;
}

/**
 * Interactive WebGPU scene viewer exported by `examples-wasm/src/scene.rs`
 * (`--example wasm_scene --no-default-features --features webgpu,wasm-export`).
 */
export class WasmSceneViewer {
  private constructor();

  /** Release the underlying Rust/WASM viewer allocation. */
  free(): void;
  /** Support explicit resource management (`using viewer = ...`). */
  [Symbol.dispose](): void;

  /**
   * Async constructor attaching to an `HTMLCanvasElement`.
   * When `prefer_webgl2` is `false`, `wgpu` tries WebGPU first and automatically
   * falls back to WebGL2 if unavailable. When `true`, forces WebGL2.
   */
  static create(
    canvas: HTMLCanvasElement,
    prefer_webgl2: boolean,
  ): Promise<WasmSceneViewer>;

  /** Update the viewport pixel dimensions (already scaled by `devicePixelRatio`). */
  resize(width: number, height: number): void;

  /** Reset the viewer to the built-in procedural PBR showcase scene. */
  loadDemoScene(): string;

  /**
   * Decode and upload scene bytes (`test.bin.gz` gzip/zlib, Q3D2/Q3D3, or legacy `.bin`).
   * Rejects `.gltf`/`.glb` unless built with `--features format-gltf`.
   */
  loadSceneBytes(bytes: Uint8Array, file_name: string): string;

  /** Forward keyboard state changes (`KeyW`/`KeyA`/`KeyS`/`KeyD`, arrows, `Q`/`E`, `Shift`). */
  setKeyState(key: string, pressed: boolean): void;

  /** Clear all held camera keys (for window blur or visibility loss). */
  resetInputs(): void;

  /** Apply pointer drag delta in CSS pixels to smooth yaw/pitch look. */
  applyMouseLook(dx: number, dy: number): void;

  /** Dolly the camera along its forward vector from mouse wheel delta. */
  applyZoom(delta_y: number): void;

  /** Reset the camera to the default vantage point. */
  resetCamera(): void;

  /**
   * Advance the fly camera and render one frame.
   * Returns a JSON-encoded {@link WasmFrameStatsJson} string for HUD display.
   */
  renderFrame(dt_seconds: number): string;

  /** Runtime toggle: directional/local shadows. */
  setShadows(enabled: boolean): void;
  /** Runtime toggle: procedural skybox. */
  setSkybox(enabled: boolean): void;
  /** Runtime toggle: Forward3D clustered light culling (no-op on downlevel adapters). */
  setForwardPlus(enabled: boolean): void;
  /** Runtime toggle: weighted blended order-independent transparency. */
  setOit(enabled: boolean): void;
  /** Runtime toggle: HDR bloom compute pass (no-op on downlevel adapters). */
  setBloom(enabled: boolean): void;
  /** Runtime toggle: half-resolution SSAO compute pass (no-op on downlevel adapters). */
  setSsao(enabled: boolean): void;
  /** Runtime toggle: FXAA post-processing pass (no-op on downlevel adapters). */
  setFxaa(enabled: boolean): void;
  /** Runtime toggle: linear-HDR exponential fog. */
  setFog(enabled: boolean): void;
  /** Select HDR tonemapper (`"aces"`, `"agx"`, `"reinhard"`, or `"none"`). */
  setTonemapper(mode: TonemapMode | string): void;
  /** Linear exposure multiplier applied before tonemapping (clamped to `[0.05, 8.0]`). */
  setExposure(exposure: number): void;
  /** Update MSAA sample count (`1`, `2`, or `4`; clamped to adapter limits). */
  setMsaa(samples: MsaaSampleCount | number): void;

  /** Active graphics backend name (`"webgpu"`, `"webgl2"`, etc.). */
  backendName(): BackendKind | string;
  /** Active adapter name reported by `wgpu`. */
  adapterName(): string;
  /** Returns `true` when running on a WebGL2/downlevel fallback adapter. */
  isDownlevel(): boolean;
  /** Human-readable summary detailing active vs degraded backend features. */
  featureReport(): string;
  /** Returns a JSON-encoded {@link BackendCapabilitiesJson} string for UI gating. */
  capabilitiesJson(): string;
}

/**
 * Legacy minimal WebGL2 smoke example exports from `examples-wasm/src/lib.rs`
 * (`--example wasm_triangle --no-default-features --features wasm-export`).
 */
export function describeScene(): string;
export function start(canvas_id: string): void;

/** `wasm-bindgen --target web` initialization types. */
export type InitInput =
  | RequestInfo
  | URL
  | Response
  | BufferSource
  | WebAssembly.Module;

export interface InitOutput {
  readonly memory: WebAssembly.Memory;
  readonly [key: string]: unknown;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/** Synchronously instantiate an already-compiled WebAssembly module. */
export function initSync(
  module: { module: SyncInitInput } | SyncInitInput,
): InitOutput;

/** Asynchronously fetch and initialize the `quick-3d` WASM module. */
export default function __wbg_init(
  module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>,
): Promise<InitOutput>;
