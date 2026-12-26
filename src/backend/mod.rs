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
pub(crate) mod metal_shaders;

/// Supported rendering backend families.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum BackendKind {
    Vulkan,
    #[cfg(target_os = "macos")]
    Metal,
    #[cfg(not(target_os = "macos"))]
    #[allow(dead_code)]
    Metal,
}

impl BackendKind {
    #[inline]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            BackendKind::Vulkan => "vulkan",
            BackendKind::Metal => "metal",
        }
    }
}

/// Internal GPU backend interface decoupled from `Renderer`'s public API
/// (`Scene`, `SceneGraph`, `CullBvh`, `Camera`, `Shader`, `MeshId`, `TextureId`).
///
/// Milestone roadmap for native macOS Metal (`GH #23`):
/// 1. Implement `RendererBackend` in `src/backend/metal.rs` behind `#[cfg(target_os = "macos")]`.
/// 2. Add `CAMetalLayer` / `MetalCanvasHandle` surface creation and resize handling.
/// 3. Compile SPIR-V shaders to MSL via `naga` (or build-time shader step).
/// 4. Verify `RenderStats`, shadows, skybox, PBR, transparency, instancing, and overlays on Apple Silicon CI.
pub(crate) trait RendererBackend {
    fn kind(&self) -> BackendKind;

    fn extent(&self) -> (u32, u32);
    fn resize(&mut self, width: u32, height: u32) -> Result<bool, RendererError>;

    fn scene_bounds(&self) -> BoundingSphere;
    fn set_scene_bounds(&mut self, bounds: BoundingSphere);
    fn mark_shadow_dirty(&mut self);

    fn set_skybox_enabled(&mut self, enabled: bool);
    fn is_skybox_enabled(&self) -> bool;
    fn set_shadows_enabled(&mut self, enabled: bool);
    fn is_shadows_enabled(&self) -> bool;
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
            bounds: BoundingSphere {
                center: glam::Vec3::ZERO,
                radius: 1.0,
            },
            instances: 1,
            overlays: 0,
            selected: Vec::new(),
        });
        assert_eq!(backend.kind().as_str(), "metal");
        assert_eq!(backend.resize(0, 600).unwrap(), false);
        assert_eq!(backend.resize(1280, 720).unwrap(), true);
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
        backend.set_mesh_instances(0, &[Mat4::IDENTITY; 4]).unwrap();
        assert_eq!(backend.mesh_instance_count(0), 4);
    }
}
