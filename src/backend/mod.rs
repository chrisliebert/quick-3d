// Copyright (C) 2016-2026 Chris Liebert
// Internal rendering backend abstraction preparing `Renderer` for native Apple Metal (GH #23).

use glam::Mat4;

use crate::camera::Camera;
use crate::common::{BoundingSphere, Mesh};
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::{
    MeshRenderInfo, OverlayBatch, RenderStats, RendererError, ResolvedMaterial, TextureColorSpace,
};
#[cfg(target_arch = "wasm32")]
use crate::renderer_wasm::{
    MeshRenderInfo, OverlayBatch, RenderStats, RendererError, ResolvedMaterial, TextureColorSpace,
};
use crate::scene::Scene;
use crate::scenegraph::{CullBvh, SceneGraph};
use crate::shader::Shader;

#[cfg(target_os = "macos")]
pub(crate) mod metal;
#[cfg(target_os = "macos")]
pub(crate) use metal::shaders as metal_shaders;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod vulkan;
#[cfg(feature = "webgpu")]
pub(crate) mod webgpu;

/// Portable summary of GPU backend capabilities and limits queried at startup.
///
/// Reused by WebGPU, WebGL2 downlevel fallbacks (`B-169`), FFI/WASM queries
/// (`B-170`), and parity tests (`B-171`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BackendCapabilities {
    /// Compute shader dispatch is available.
    pub compute: bool,
    /// Storage buffers (SSBOs) are supported in shaders.
    pub storage_buffers: bool,
    /// Shader `f16` extension (`shader-f16`) is supported.
    pub float16: bool,
    /// Filtering linear sampling on `Rgba32Float`/`R32Float` textures is supported.
    pub float32_filterable: bool,
    /// Hardware multi-draw indirect is supported (not emulated).
    pub multi_draw_indirect: bool,
    /// `draw_indirect_count` / `multi_draw_indexed_indirect_count` is supported.
    pub draw_indirect_count: bool,
    /// Maximum anisotropic filtering level (`1.0` disables anisotropy).
    pub max_anisotropy: f32,
    /// Maximum MSAA sample count supported for core color/depth attachments (`1`, `2`, or `4`).
    pub max_sample_count: u32,
    /// Maximum byte size of a single storage buffer binding.
    pub max_storage_buffer_binding_size: u64,
    /// Maximum storage buffers accessible in a single shader stage.
    pub max_storage_buffers_per_shader_stage: u32,
    /// Maximum 2D texture width/height dimension.
    pub max_texture_dimension_2d: u32,
    /// Hardware ray tracing (inline ray query / RT pipelines) is supported.
    pub ray_tracing_supported: bool,
}

impl Default for BackendCapabilities {
    fn default() -> Self {
        Self {
            compute: false,
            storage_buffers: false,
            float16: false,
            float32_filterable: false,
            multi_draw_indirect: false,
            draw_indirect_count: false,
            max_anisotropy: 1.0,
            max_sample_count: 1,
            max_storage_buffer_binding_size: 0,
            max_storage_buffers_per_shader_stage: 0,
            max_texture_dimension_2d: 2048,
            ray_tracing_supported: false,
        }
    }
}

impl BackendCapabilities {
    /// Conservative capability profile matching WebGL2 downlevel adapters (`B-169`).
    #[inline]
    #[must_use]
    pub const fn downlevel_webgl2() -> Self {
        Self {
            compute: false,
            storage_buffers: false,
            float16: false,
            float32_filterable: false,
            multi_draw_indirect: false,
            draw_indirect_count: false,
            max_anisotropy: 1.0,
            max_sample_count: 1,
            max_storage_buffer_binding_size: 0,
            max_storage_buffers_per_shader_stage: 0,
            max_texture_dimension_2d: 2048,
            ray_tracing_supported: false,
        }
    }

    /// Returns `true` when running on a downlevel adapter lacking compute or storage buffers.
    #[inline]
    #[must_use]
    pub const fn is_downlevel(&self) -> bool {
        !self.compute || !self.storage_buffers
    }

    /// Returns `true` when general compute passes with storage buffers can be dispatched.
    #[inline]
    #[must_use]
    pub const fn supports_compute_pass(&self) -> bool {
        self.compute && self.storage_buffers
    }

    /// Returns `true` when the backend supports compute-driven Forward3D light culling.
    #[inline]
    #[must_use]
    pub const fn supports_forward_plus(&self) -> bool {
        self.compute && self.storage_buffers && self.max_storage_buffers_per_shader_stage >= 4
    }

    /// Returns `true` when compute-driven HDR bloom passes are supported.
    #[inline]
    #[must_use]
    pub const fn supports_bloom(&self) -> bool {
        self.compute
    }

    /// Returns `true` when compute-driven half-res SSAO passes are supported.
    #[inline]
    #[must_use]
    pub const fn supports_ssao(&self) -> bool {
        self.compute
    }

    /// Returns `true` when compute-driven FXAA post-processing is supported.
    #[inline]
    #[must_use]
    pub const fn supports_fxaa(&self) -> bool {
        self.compute
    }

    /// Returns `true` when Hi-Z occlusion culling and GPU frustum culling are supported.
    #[inline]
    #[must_use]
    pub const fn supports_hiz(&self) -> bool {
        self.compute && self.storage_buffers
    }

    /// Returns `true` when GPU compute particle simulation is supported.
    #[inline]
    #[must_use]
    pub const fn supports_gpu_particles(&self) -> bool {
        self.compute && self.storage_buffers
    }

    /// Human-readable summary of active vs degraded backend capabilities (`B-169`).
    #[must_use]
    pub fn active_feature_report(&self) -> String {
        let mode = if self.is_downlevel() {
            "downlevel (forward fallback)"
        } else {
            "full compute"
        };
        format!(
            "mode={mode}; compute={}; storage_buffers={} (max_stage={}, max_bytes={}); forward_plus={}; bloom={}; ssao={}; fxaa={}; hiz={}; gpu_particles={}; f16={}; f32_filterable={}; mdi={}; draw_indirect_count={}; max_aniso={:.1}; max_msaa={}x; max_tex2d={}; rt={}",
            self.compute,
            self.storage_buffers,
            self.max_storage_buffers_per_shader_stage,
            self.max_storage_buffer_binding_size,
            self.supports_forward_plus(),
            self.supports_bloom(),
            self.supports_ssao(),
            self.supports_fxaa(),
            self.supports_hiz(),
            self.supports_gpu_particles(),
            self.float16,
            self.float32_filterable,
            self.multi_draw_indirect,
            self.draw_indirect_count,
            self.max_anisotropy,
            self.max_sample_count,
            self.max_texture_dimension_2d,
            self.ray_tracing_supported,
        )
    }

    /// Clamps a requested MSAA sample count to a valid power-of-two within `max_sample_count`.
    #[inline]
    #[must_use]
    pub const fn clamp_msaa_samples(&self, requested: u32) -> u32 {
        let cap = if self.max_sample_count >= 4 {
            4
        } else if self.max_sample_count >= 2 {
            2
        } else {
            1
        };
        if requested >= 4 && cap >= 4 {
            4
        } else if requested >= 2 && cap >= 2 {
            2
        } else {
            1
        }
    }
}

/// Supported rendering backend families.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum BackendKind {
    Vulkan,
    #[cfg(target_os = "macos")]
    Metal,
    #[cfg(not(target_os = "macos"))]
    #[allow(dead_code)]
    Metal,
    #[allow(dead_code)]
    WebGpu,
}

impl BackendKind {
    #[inline]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            BackendKind::Vulkan => "vulkan",
            BackendKind::Metal => "metal",
            BackendKind::WebGpu => "webgpu",
        }
    }
}

/// Internal GPU backend interface decoupled from `Renderer`'s public API
/// (`Scene`, `SceneGraph`, `CullBvh`, `Camera`, `Shader`, `MeshId`, `TextureId`).
///
/// Milestone roadmap for native macOS Metal (`GH #23`):
/// 1. Implement `RendererBackend` in `src/backend/metal/{mod,pipeline,shaders}.rs` behind `#[cfg(target_os = "macos")]`.
/// 2. Add `CAMetalLayer` / `MetalCanvasHandle` surface creation and resize handling.
/// 3. Compile SPIR-V shaders to MSL via `naga` (or build-time shader step).
/// 4. Verify `RenderStats`, shadows, skybox, PBR, transparency, instancing, and overlays on Apple Silicon CI.
pub(crate) trait RendererBackend {
    fn kind(&self) -> BackendKind;

    /// Query runtime backend capabilities and limits.
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::default()
    }

    /// Returns `true` if the underlying GPU device has been lost.
    fn is_device_lost(&self) -> bool {
        false
    }

    /// Return and clear the most recent uncaptured backend error message, if any.
    fn take_last_error(&self) -> Option<String> {
        None
    }

    /// Register a callback invoked when the GPU device is lost.
    #[cfg(not(target_arch = "wasm32"))]
    fn set_device_lost_callback(&mut self, _callback: Box<dyn FnMut(String) + Send>) {}
    /// Register a callback invoked when the GPU device is lost (wasm32 non-`Send` variant).
    #[cfg(target_arch = "wasm32")]
    fn set_device_lost_callback(&mut self, _callback: Box<dyn FnMut(String)>) {}

    /// Register a callback invoked on uncaptured GPU validation or out-of-memory errors.
    #[cfg(not(target_arch = "wasm32"))]
    fn set_uncaptured_error_callback(&mut self, _callback: Box<dyn FnMut(String) + Send>) {}
    /// Register a callback invoked on uncaptured GPU validation or out-of-memory errors (wasm32 non-`Send` variant).
    #[cfg(target_arch = "wasm32")]
    fn set_uncaptured_error_callback(&mut self, _callback: Box<dyn FnMut(String)>) {}

    fn extent(&self) -> (u32, u32);
    fn resize(&mut self, width: u32, height: u32) -> Result<bool, RendererError>;

    fn scene_bounds(&self) -> BoundingSphere;
    fn set_scene_bounds(&mut self, bounds: BoundingSphere);
    fn mark_shadow_dirty(&mut self);

    fn set_skybox_enabled(&mut self, enabled: bool);
    fn is_skybox_enabled(&self) -> bool;
    fn set_shadows_enabled(&mut self, enabled: bool);
    fn is_shadows_enabled(&self) -> bool;
    fn set_local_lights_enabled(&mut self, enabled: bool);
    fn is_local_lights_enabled(&self) -> bool;
    fn set_forward_plus_enabled(&mut self, _enabled: bool) {}
    fn is_forward_plus_enabled(&self) -> bool {
        false
    }
    fn set_local_light_shadows_enabled(&mut self, _enabled: bool) {}
    fn is_local_light_shadows_enabled(&self) -> bool {
        false
    }
    fn set_shadow_cascades(&mut self, cascades: u32) {
        let _ = cascades;
    }
    fn shadow_cascade_count(&self) -> u32 {
        1
    }
    fn set_tonemapping_enabled(&mut self, _enabled: bool) {}
    /// Returns whether tonemapping is currently enabled.
    fn is_tonemapping_enabled(&self) -> bool {
        true
    }
    /// Select the HDR-to-LDR tonemapping curve.
    #[cfg(not(target_arch = "wasm32"))]
    fn set_tonemap_mode(&mut self, _mode: crate::renderer::TonemapMode) {}
    /// Returns the active tonemapping curve.
    #[cfg(not(target_arch = "wasm32"))]
    fn tonemap_mode(&self) -> crate::renderer::TonemapMode {
        crate::renderer::TonemapMode::Aces
    }
    /// Set the linear exposure multiplier applied before tonemapping.
    fn set_exposure(&mut self, _exposure: f32) {}
    /// Returns the active linear exposure multiplier.
    fn exposure(&self) -> f32 {
        1.0
    }
    /// Configure the HDR bloom pass at runtime.
    #[cfg(not(target_arch = "wasm32"))]
    fn set_bloom_config(&mut self, _config: crate::renderer::BloomConfig) {}
    /// Returns the active bloom configuration.
    #[cfg(not(target_arch = "wasm32"))]
    fn bloom_config(&self) -> crate::renderer::BloomConfig {
        crate::renderer::BloomConfig::default()
    }
    /// Configure the half-res SSAO pass at runtime.
    #[cfg(not(target_arch = "wasm32"))]
    fn set_ssao_config(&mut self, _config: crate::renderer::SsaoConfig) {}
    /// Returns the active SSAO configuration.
    #[cfg(not(target_arch = "wasm32"))]
    fn ssao_config(&self) -> crate::renderer::SsaoConfig {
        crate::renderer::SsaoConfig::default()
    }
    /// Configure linear-HDR distance and height exponential fog (B-134).
    #[cfg(not(target_arch = "wasm32"))]
    fn set_fog_config(&mut self, _config: crate::renderer::FogConfig) {}
    /// Returns the active fog configuration (B-134).
    #[cfg(not(target_arch = "wasm32"))]
    fn fog_config(&self) -> crate::renderer::FogConfig {
        crate::renderer::FogConfig::default()
    }
    /// Configure the FXAA post-processing anti-aliasing pass (B-136).
    #[cfg(not(target_arch = "wasm32"))]
    fn set_fxaa_config(&mut self, _config: crate::renderer::FxaaConfig) {}
    /// Returns the active FXAA configuration (B-136).
    #[cfg(not(target_arch = "wasm32"))]
    fn fxaa_config(&self) -> crate::renderer::FxaaConfig {
        crate::renderer::FxaaConfig::default()
    }
    /// Configure 3D LUT color grading (B-144).
    #[cfg(not(target_arch = "wasm32"))]
    fn set_lut_config(&mut self, _config: crate::renderer::LutConfig) {}
    /// Returns the active 3D LUT color grading configuration (B-144).
    #[cfg(not(target_arch = "wasm32"))]
    fn lut_config(&self) -> crate::renderer::LutConfig {
        crate::renderer::LutConfig::default()
    }
    /// Upload custom cubic 3D LUT RGBA float data (B-144).
    #[cfg(not(target_arch = "wasm32"))]
    fn set_lut_data(&mut self, _size: u32, _data: &[[f32; 4]]) -> Result<(), RendererError> {
        Ok(())
    }
    /// Configure Depth of Field bokeh blur (B-144).
    #[cfg(not(target_arch = "wasm32"))]
    fn set_dof_config(&mut self, _config: crate::renderer::DepthOfFieldConfig) {}
    /// Returns the active Depth of Field configuration (B-144).
    #[cfg(not(target_arch = "wasm32"))]
    fn dof_config(&self) -> crate::renderer::DepthOfFieldConfig {
        crate::renderer::DepthOfFieldConfig::default()
    }
    /// Configure camera motion blur (B-144).
    #[cfg(not(target_arch = "wasm32"))]
    fn set_motion_blur_config(&mut self, _config: crate::renderer::MotionBlurConfig) {}
    /// Returns the active motion blur configuration (B-144).
    #[cfg(not(target_arch = "wasm32"))]
    fn motion_blur_config(&self) -> crate::renderer::MotionBlurConfig {
        crate::renderer::MotionBlurConfig::default()
    }
    /// Configure shared texture sampler anisotropy and mip LOD bias.
    #[cfg(not(target_arch = "wasm32"))]
    fn set_sampler_config(
        &mut self,
        _config: crate::renderer::SamplerConfig,
    ) -> Result<(), RendererError> {
        Ok(())
    }
    /// Returns the active texture sampler filtering configuration.
    #[cfg(not(target_arch = "wasm32"))]
    fn sampler_config(&self) -> crate::renderer::SamplerConfig {
        crate::renderer::SamplerConfig::default()
    }
    /// Weighted blended order-independent transparency (B-097).
    fn set_oit_enabled(&mut self, _enabled: bool) {}
    fn is_oit_enabled(&self) -> bool {
        false
    }
    /// Returns `(cached_entries, hits, misses)` for the shader permutation cache (B-098).
    fn shader_permutation_cache_stats(&self) -> (usize, u64, u64) {
        (0, 0, 0)
    }
    /// Ordered compositor pass chain (B-091).
    #[cfg(not(target_arch = "wasm32"))]
    fn set_post_chain(&mut self, _chain: &[crate::renderer::PassNode]) {}
    #[cfg(not(target_arch = "wasm32"))]
    fn post_chain(&self) -> Vec<crate::renderer::PassNode> {
        crate::renderer::default_post_chain()
    }
    fn set_auto_instancing_enabled(&mut self, _enabled: bool) {}
    fn is_auto_instancing_enabled(&self) -> bool {
        true
    }
    fn set_gpu_culling_enabled(&mut self, _enabled: bool) {}
    fn is_gpu_culling_enabled(&self) -> bool {
        false
    }
    fn draw_indirect_count_supported(&self) -> bool {
        false
    }
    fn set_hiz_culling_enabled(&mut self, _enabled: bool) {}
    fn is_hiz_culling_enabled(&self) -> bool {
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn add_reflection_probe(
        &mut self,
        _position: glam::Vec3,
        _radius: f32,
    ) -> Result<crate::renderer::ReflectionProbeId, RendererError> {
        Err(RendererError::VulkanError(
            "reflection probes are not supported on this backend".to_string(),
        ))
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn remove_reflection_probe(&mut self, _id: crate::renderer::ReflectionProbeId) -> bool {
        false
    }
    /// Set the proxy AABB bounds `[aabb_min, aabb_max]` for parallax-corrected cubemaps (B-137).
    #[cfg(not(target_arch = "wasm32"))]
    fn set_reflection_probe_bounds(
        &mut self,
        _id: crate::renderer::ReflectionProbeId,
        _aabb_min: glam::Vec3,
        _aabb_max: glam::Vec3,
    ) -> bool {
        false
    }
    /// Get the proxy AABB bounds `[aabb_min, aabb_max]` of a reflection probe (B-137).
    #[cfg(not(target_arch = "wasm32"))]
    fn reflection_probe_bounds(
        &self,
        _id: crate::renderer::ReflectionProbeId,
    ) -> Option<(glam::Vec3, glam::Vec3)> {
        None
    }
    fn bake_reflection_probes(
        &mut self,
        _shader: &Shader,
        _camera: &Camera,
        _scene_graph: &mut SceneGraph,
        _mesh_infos: &[MeshRenderInfo],
    ) -> Result<(), RendererError> {
        Ok(())
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn add_light(&mut self, light: crate::renderer::Light) -> Option<usize>;
    fn remove_light(&mut self, id: usize) -> bool;
    fn set_light_transform(
        &mut self,
        id: usize,
        position: glam::Vec3,
        direction: glam::Vec3,
    ) -> bool;
    fn light_count(&self) -> usize;
    #[cfg(not(target_arch = "wasm32"))]
    fn add_decal(&mut self, _desc: crate::renderer::DecalDesc) -> Option<crate::renderer::DecalId> {
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn remove_decal(&mut self, _id: crate::renderer::DecalId) -> bool {
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn set_decal_transform(&mut self, _id: crate::renderer::DecalId, _transform: Mat4) -> bool {
        false
    }
    fn decal_count(&self) -> usize {
        0
    }
    fn set_decals_enabled(&mut self, _enabled: bool) {}
    /// Returns whether clustered decal evaluation is enabled.
    fn is_decals_enabled(&self) -> bool {
        false
    }
    /// Configure the SH L2 Global Illumination probe volume (B-157).
    fn set_gi_grid_config(&mut self, _config: crate::gi::GiProbeGridConfig) {}
    /// Returns the active SH L2 Global Illumination probe volume configuration (B-157).
    fn gi_grid_config(&self) -> crate::gi::GiProbeGridConfig {
        crate::gi::GiProbeGridConfig::default()
    }
    /// Bake/update SH L2 Global Illumination probes from the current lighting (B-157).
    fn bake_gi_probes(&mut self) -> Result<(), RendererError> {
        Ok(())
    }
    /// Enable or disable indirect diffuse GI sampling (B-157).
    fn set_gi_enabled(&mut self, _enabled: bool) {}
    /// Returns whether indirect diffuse GI sampling is enabled (B-157).
    fn is_gi_enabled(&self) -> bool {
        false
    }
    /// Set indirect diffuse GI intensity multiplier (B-157).
    fn set_gi_intensity(&mut self, _intensity: f32) {}
    /// Returns the total number of probes in the active GI probe volume (B-157).
    fn gi_probe_count(&self) -> usize {
        0
    }
    /// Add a GPU particle emitter (B-152).
    fn add_particle_emitter(
        &mut self,
        _config: crate::particles::ParticleEmitterConfig,
    ) -> Option<crate::particles::ParticleEmitterId> {
        None
    }
    /// Remove a GPU particle emitter (B-152).
    fn remove_particle_emitter(&mut self, _id: crate::particles::ParticleEmitterId) -> bool {
        false
    }
    /// Update a live GPU particle emitter's configuration (B-152).
    fn set_particle_emitter_config(
        &mut self,
        _id: crate::particles::ParticleEmitterId,
        _config: crate::particles::ParticleEmitterConfig,
    ) -> bool {
        false
    }
    /// Number of live GPU particle emitters (B-152).
    fn particle_emitter_count(&self) -> usize {
        0
    }
    /// Enable or disable global GPU particle simulation and rendering (B-152).
    fn set_particles_enabled(&mut self, _enabled: bool) {}
    /// Returns whether GPU particle simulation and rendering are enabled (B-152).
    fn is_particles_enabled(&self) -> bool {
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn add_directional_light(&mut self, _light: crate::renderer::DirectionalLight) -> Option<usize> {
        None
    }
    fn remove_directional_light(&mut self, _id: usize) -> bool {
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn set_directional_light(
        &mut self,
        _id: usize,
        _light: crate::renderer::DirectionalLight,
    ) -> bool {
        false
    }
    fn directional_light_count(&self) -> usize {
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn directional_lights(&self) -> Vec<(usize, crate::renderer::DirectionalLight)> {
        vec![(0, crate::renderer::DirectionalLight::default_sun())]
    }
    fn set_reflections_enabled(&mut self, enabled: bool);
    fn is_reflections_enabled(&self) -> bool;
    fn set_ray_tracing_enabled(&mut self, enabled: bool);
    fn is_ray_tracing_enabled(&self) -> bool;
    fn is_ray_tracing_supported(&self) -> bool;
    fn set_skybox_cubemap(&mut self, size: u32, packed_rgba: &[u8]) -> Result<(), RendererError>;
    fn use_procedural_skybox(&mut self);

    fn set_overlay_batch(&mut self, batch: OverlayBatch);
    fn clear_overlay(&mut self);
    fn set_selected_mesh_indices(&mut self, indices: Vec<usize>);

    #[allow(clippy::too_many_arguments)]
    fn upload_texture_slot(
        &mut self,
        slot_idx: usize,
        reused: bool,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<(), RendererError>;
    fn remove_texture_slot(&mut self, slot_idx: usize);

    fn upsert_material_slot(
        &mut self,
        slot_idx: usize,
        is_new_slot: bool,
        material: &ResolvedMaterial,
    ) -> Result<(), RendererError>;
    fn remove_material_slot(&mut self, slot_idx: usize);

    fn upsert_mesh_slot(
        &mut self,
        slot_idx: usize,
        is_new_slot: bool,
        mesh: &Mesh,
        transform: Mat4,
        normal_cols: [[f32; 4]; 3],
    ) -> Result<u32, RendererError>;
    fn update_mesh_transform(
        &mut self,
        slot_idx: usize,
        transform: Mat4,
        normal_cols: [[f32; 4]; 3],
    );
    fn remove_mesh_slot(&mut self, slot_idx: usize);

    fn set_mesh_instances(
        &mut self,
        slot_idx: usize,
        transforms: &[Mat4],
    ) -> Result<(), RendererError>;
    fn mesh_instance_count(&self, slot_idx: usize) -> usize;

    /// Upload or replace per-mesh 4-bone skeletal skinning influences
    /// (optional parity hook for Vulkan and Metal; `B-064` / `B-096`).
    fn set_mesh_skin_influences(
        &mut self,
        _slot_idx: usize,
        _influences: &[crate::common::VertexSkinInfluence],
    ) -> Result<(), RendererError> {
        Ok(())
    }

    /// Upload the per-skin joint matrix palette
    /// (`inverse(mesh_world) * joint_world * inverse_bind_matrix`) for the
    /// current frame (optional parity hook for Vulkan and Metal; `B-064` / `B-096`).
    fn set_skin_palette(
        &mut self,
        _skin_index: usize,
        _matrices: &[Mat4],
    ) -> Result<(), RendererError> {
        Ok(())
    }

    /// Associate a mesh slot with a skin palette index (defaults to `0`; `B-096`).
    fn set_mesh_skin_index(&mut self, _slot_idx: usize, _skin_index: usize) {}

    /// Upload or replace morph targets (blend shapes) for a mesh slot (`B-158`).
    /// Passing an empty slice clears morph targets and reverts to the fast path.
    fn set_mesh_morph_targets(
        &mut self,
        _slot_idx: usize,
        _targets: &[crate::common::MorphTarget],
    ) -> Result<(), RendererError> {
        Ok(())
    }

    /// Set runtime morph target weights for a mesh slot (`B-158`).
    fn set_morph_weights(
        &mut self,
        _slot_idx: usize,
        _weights: &[f32],
    ) -> Result<(), RendererError> {
        Ok(())
    }

    /// Active adapter/device name reported by the GPU driver (e.g. for `*.meta.json`).
    fn adapter_name(&self) -> String {
        self.kind().as_str().to_string()
    }

    /// Snapshot of multi-frame pass readiness (shadows, SSR history, motion blur, Hi-Z).
    fn readiness_state(&self) -> crate::capture::RenderReadiness {
        crate::capture::RenderReadiness::default()
    }

    /// Override frame delta time (seconds) for deterministic captures (`None` uses wall clock).
    fn set_fixed_dt(&mut self, _dt: Option<f32>) {}

    /// Reset temporal/history buffers (particles, SSR history, motion-blur prev matrix, shadows, Hi-Z)
    /// so repeated canonical captures produce order-independent results.
    fn reset_temporal_state(&mut self) {}

    /// Render a single frame and read back tightly packed RGBA8 pixels into a `CapturedImage`.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    fn render_and_readback(
        &mut self,
        _width: u32,
        _height: u32,
        _shader: &Shader,
        _camera: &Camera,
        _scene: &Scene,
        _scene_graph: &mut SceneGraph,
        _cull_bvh: &mut CullBvh,
        _mesh_infos: &[MeshRenderInfo],
        _format: crate::capture::ReadbackFormat,
    ) -> Result<(crate::capture::CapturedImage, RenderStats), RendererError> {
        Err(RendererError::VulkanError(format!(
            "headless image readback is not implemented for backend '{}'",
            self.kind().as_str()
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_frame(
        &mut self,
        width: u32,
        height: u32,
        shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<RenderStats, RendererError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubBackend {
        extent: (u32, u32),
        skybox: bool,
        shadows: bool,
        reflections: bool,
        local_lights: bool,
        local_light_shadows: bool,
        lights: crate::renderer::LightTable,
        bounds: BoundingSphere,
        instances: usize,
        overlays: usize,
        selected: Vec<usize>,
    }

    impl RendererBackend for StubBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Metal
        }
        fn extent(&self) -> (u32, u32) {
            self.extent
        }
        fn resize(&mut self, width: u32, height: u32) -> Result<bool, RendererError> {
            if width == 0 || height == 0 {
                return Ok(false);
            }
            self.extent = (width, height);
            Ok(true)
        }
        fn scene_bounds(&self) -> BoundingSphere {
            self.bounds
        }
        fn set_scene_bounds(&mut self, bounds: BoundingSphere) {
            self.bounds = bounds;
        }
        fn mark_shadow_dirty(&mut self) {}
        fn set_skybox_enabled(&mut self, enabled: bool) {
            self.skybox = enabled;
        }
        fn is_skybox_enabled(&self) -> bool {
            self.skybox
        }
        fn set_shadows_enabled(&mut self, enabled: bool) {
            self.shadows = enabled;
        }
        fn is_shadows_enabled(&self) -> bool {
            self.shadows
        }

        fn set_forward_plus_enabled(&mut self, _enabled: bool) {}
        fn is_forward_plus_enabled(&self) -> bool {
            true
        }
        fn set_local_light_shadows_enabled(&mut self, enabled: bool) {
            self.local_light_shadows = enabled;
        }
        fn is_local_light_shadows_enabled(&self) -> bool {
            self.local_light_shadows
        }
        fn set_local_lights_enabled(&mut self, enabled: bool) {
            self.local_lights = enabled;
        }
        fn is_local_lights_enabled(&self) -> bool {
            self.local_lights
        }
        fn add_light(&mut self, light: crate::renderer::Light) -> Option<usize> {
            self.lights.add(light)
        }
        fn remove_light(&mut self, id: usize) -> bool {
            self.lights.remove(id)
        }
        fn set_light_transform(
            &mut self,
            id: usize,
            position: glam::Vec3,
            direction: glam::Vec3,
        ) -> bool {
            self.lights.set_transform(id, position, direction)
        }
        fn light_count(&self) -> usize {
            self.lights.len()
        }
        fn set_reflections_enabled(&mut self, enabled: bool) {
            self.reflections = enabled;
        }
        fn is_reflections_enabled(&self) -> bool {
            self.reflections
        }
        fn set_ray_tracing_enabled(&mut self, _enabled: bool) {}
        fn is_ray_tracing_enabled(&self) -> bool {
            false
        }
        fn is_ray_tracing_supported(&self) -> bool {
            false
        }
        fn set_skybox_cubemap(&mut self, _size: u32, _packed: &[u8]) -> Result<(), RendererError> {
            Ok(())
        }
        fn use_procedural_skybox(&mut self) {
            self.skybox = true;
        }
        fn set_overlay_batch(&mut self, batch: OverlayBatch) {
            self.overlays = batch.total_vertices();
        }
        fn clear_overlay(&mut self) {
            self.overlays = 0;
        }
        fn set_selected_mesh_indices(&mut self, indices: Vec<usize>) {
            self.selected = indices;
        }
        fn upload_texture_slot(
            &mut self,
            _slot_idx: usize,
            _reused: bool,
            _rgba: &[u8],
            _width: u32,
            _height: u32,
            _color_space: TextureColorSpace,
        ) -> Result<(), RendererError> {
            Ok(())
        }
        fn remove_texture_slot(&mut self, _slot_idx: usize) {}
        fn upsert_material_slot(
            &mut self,
            _slot_idx: usize,
            _is_new_slot: bool,
            _material: &ResolvedMaterial,
        ) -> Result<(), RendererError> {
            Ok(())
        }
        fn remove_material_slot(&mut self, _slot_idx: usize) {}
        fn upsert_mesh_slot(
            &mut self,
            _slot_idx: usize,
            _is_new_slot: bool,
            mesh: &Mesh,
            _transform: Mat4,
            _normal_cols: [[f32; 4]; 3],
        ) -> Result<u32, RendererError> {
            Ok(mesh.indices.len() as u32)
        }
        fn update_mesh_transform(
            &mut self,
            _slot_idx: usize,
            _transform: Mat4,
            _normal_cols: [[f32; 4]; 3],
        ) {
        }
        fn remove_mesh_slot(&mut self, _slot_idx: usize) {}
        fn set_mesh_instances(
            &mut self,
            _slot_idx: usize,
            transforms: &[Mat4],
        ) -> Result<(), RendererError> {
            self.instances = transforms.len().max(1);
            Ok(())
        }
        fn mesh_instance_count(&self, _slot_idx: usize) -> usize {
            self.instances
        }
        fn render_frame(
            &mut self,
            _width: u32,
            _height: u32,
            _shader: &Shader,
            _camera: &Camera,
            _scene: &Scene,
            _scene_graph: &mut SceneGraph,
            _cull_bvh: &mut CullBvh,
            mesh_infos: &[MeshRenderInfo],
        ) -> Result<RenderStats, RendererError> {
            Ok(RenderStats {
                total_objects: mesh_infos.len(),
                ..Default::default()
            })
        }
    }

    #[test]
    fn test_renderer_backend_trait_object_contract() {
        let mut backend: Box<dyn RendererBackend> = Box::new(StubBackend {
            extent: (800, 600),
            skybox: true,
            shadows: true,
            reflections: true,
            local_lights: true,
            local_light_shadows: true,
            lights: crate::renderer::LightTable::with_capacity(crate::renderer::MAX_LIGHTS),
            bounds: BoundingSphere {
                center: glam::Vec3::ZERO,
                radius: 1.0,
            },
            instances: 1,
            overlays: 0,
            selected: Vec::new(),
        });
        assert_eq!(backend.kind().as_str(), "metal");
        assert!(!backend.resize(0, 600).unwrap());
        assert!(backend.resize(1280, 720).unwrap());
        assert_eq!(backend.extent(), (1280, 720));
        backend.set_skybox_enabled(false);
        assert!(!backend.is_skybox_enabled());
        backend.use_procedural_skybox();
        assert!(backend.is_skybox_enabled());
        assert!(backend.is_shadows_enabled());
        backend.set_shadows_enabled(false);
        assert!(!backend.is_shadows_enabled());
        backend.set_shadows_enabled(true);
        assert!(backend.is_shadows_enabled());
        assert!(backend.is_reflections_enabled());
        backend.set_reflections_enabled(false);
        assert!(!backend.is_reflections_enabled());

        // Local lights default on and round-trip through the backend contract.
        assert!(backend.is_local_lights_enabled());
        backend.set_local_lights_enabled(false);
        assert!(!backend.is_local_lights_enabled());
        backend.set_local_lights_enabled(true);
        assert!(backend.is_local_lights_enabled());
        // Local-light shadows default on and round-trip through the backend contract.
        assert!(backend.is_local_light_shadows_enabled());
        backend.set_local_light_shadows_enabled(false);
        assert!(!backend.is_local_light_shadows_enabled());
        backend.set_local_light_shadows_enabled(true);
        assert!(backend.is_local_light_shadows_enabled());
        assert_eq!(backend.light_count(), 0);
        let id = backend
            .add_light(crate::renderer::Light::default())
            .unwrap();
        assert_eq!(backend.light_count(), 1);
        assert!(backend.set_light_transform(id, glam::Vec3::X, glam::Vec3::Y));
        assert!(backend.remove_light(id));
        assert_eq!(backend.light_count(), 0);
        backend.set_mesh_instances(0, &[Mat4::IDENTITY; 4]).unwrap();
        assert_eq!(backend.mesh_instance_count(0), 4);
    }

    #[test]
    fn test_downlevel_webgl2_capabilities_and_feature_report() {
        let dl = BackendCapabilities::downlevel_webgl2();
        assert!(dl.is_downlevel());
        assert!(!dl.supports_compute_pass());
        assert!(!dl.supports_forward_plus());
        assert!(!dl.supports_bloom());
        assert!(!dl.supports_ssao());
        assert!(!dl.supports_fxaa());
        assert!(!dl.supports_hiz());
        assert!(!dl.supports_gpu_particles());
        assert!(!dl.ray_tracing_supported);
        assert_eq!(dl.max_sample_count, 1);
        assert_eq!(dl.clamp_msaa_samples(4), 1);
        assert_eq!(dl.max_anisotropy, 1.0);
        let dl_report = dl.active_feature_report();
        assert!(dl_report.contains("downlevel"));
        assert!(dl_report.contains("compute=false"));
        assert!(dl_report.contains("forward_plus=false"));
        assert!(dl_report.contains("rt=false"));

        let full = BackendCapabilities {
            compute: true,
            storage_buffers: true,
            float16: true,
            float32_filterable: true,
            multi_draw_indirect: true,
            draw_indirect_count: true,
            max_anisotropy: 16.0,
            max_sample_count: 4,
            max_storage_buffer_binding_size: 128 * 1024 * 1024,
            max_storage_buffers_per_shader_stage: 8,
            max_texture_dimension_2d: 8192,
            ray_tracing_supported: false,
        };
        assert!(!full.is_downlevel());
        assert!(full.supports_compute_pass());
        assert!(full.supports_forward_plus());
        assert!(full.supports_bloom());
        assert!(full.supports_ssao());
        assert!(full.supports_fxaa());
        assert!(full.supports_hiz());
        assert!(full.supports_gpu_particles());
        assert_eq!(full.clamp_msaa_samples(8), 4);
        assert_eq!(full.clamp_msaa_samples(2), 2);
        let full_report = full.active_feature_report();
        assert!(full_report.contains("full compute"));
        assert!(full_report.contains("forward_plus=true"));
        assert!(full_report.contains("gpu_particles=true"));
        assert!(full_report.contains("rt=false"));
    }
}
