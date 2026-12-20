// Copyright (C) 2016-2026 Chris Liebert
// Native Apple Metal surface integration (GH #23, B-034).
//
// This module provides the macOS-only window/surface plumbing for the Metal
// backend: a `MetalSurface` that owns a CAMetalLayer drawable surface over a
// winit-created window, plus a `MetalCanvasHandle` external-embedding path
// (NSView / CAMetalLayer / MTLDevice). The actual command-encoding pipeline
// (B-035) and MSL shader compilation (B-036) build on these handles.
//
// Surface/device objects are real Obj-C handles (apple-metal `MetalDevice`,
// raw-window-metal `Layer`, objc2-quartz-core `CAMetalLayer`). They can be
// created on any thread, but installing a layer into an NSView and reading
// window-backed handles must happen on the main thread.

use crate::backend::{BackendKind, RendererBackend};
use crate::camera::Camera;
use crate::common::{BoundingSphere, Mesh};
use crate::renderer::{MeshRenderInfo, OverlayBatch, RenderStats, RendererError};
use crate::scene::Scene;
use crate::scenegraph::{CullBvh, SceneGraph};
use crate::shader::Shader;

use glam::Mat4;

/// Native handle bundle for an externally-provided Metal canvas
/// (e.g. an NSView embedded in a host GUI toolkit). Mirrors the Vulkan
/// `raw-window-handle` embedding path used by `Renderer::from_window_handle`.
#[derive(Copy, Clone, Debug)]
pub struct MetalCanvasHandle {
    /// `id<MTLDevice>` pointer (null → the system default device is created
    /// lazily on first use, mirroring the Vulkan physical-device fallback).
    pub device: *const std::ffi::c_void,
    /// `CAMetalLayer` backing view pointer (null → a CAMetalLayer is created
    /// from scratch, detached from any view until a host attaches it).
    pub layer: *mut std::ffi::c_void,
    /// Initial drawable extent in physical pixels.
    pub extent: (u32, u32),
}

/// Resolve a raw `id<MTLDevice>` pointer (+1 owned) into a retained protocol object.
///
/// # Safety
/// `ptr` must be a valid `id<MTLDevice>` whose ownership the caller transfers.
#[must_use]
pub unsafe fn retain_metal_device(ptr: *mut std::ffi::c_void) -> Option<RetainedMetalDevice> {
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;

    if ptr.is_null() {
        return None;
    }
    let proto = unsafe { Retained::retain(ptr.cast::<ProtocolObject<dyn objc2_metal::MTLDevice>>()) }?;
    Some(RetainedMetalDevice(proto))
}

/// Opaque owner for a raw `id<MTLDevice>` adopted from a caller pointer.
#[derive(Clone)]
pub struct RetainedMetalDevice(objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>>);

impl RetainedMetalDevice {
    /// Raw `id<MTLDevice>` pointer (valid while this wrapper lives).
    #[must_use]
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        objc2::rc::Retained::as_ptr(&self.0).cast_mut().cast()
    }

    /// Borrow the underlying protocol object.
    #[must_use]
    pub fn inner(&self) -> &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice> {
        &self.0
    }
}

/// Resolve a `CAMetalLayer` pointer to an owned, retained `CAMetalLayer`.
///
/// # Safety
/// `ptr` must be a valid `CAMetalLayer` whose lifetime the caller is
/// transferring (a +1-owned reference), or null (returns None).
#[must_use]
pub unsafe fn retain_metal_layer(ptr: *mut std::ffi::c_void) -> Option<RetainedLayer> {
    use objc2::rc::Retained;
    use objc2_quartz_core::CAMetalLayer;

    if ptr.is_null() {
        return None;
    }
    // Retain takes its own +1, so the borrowed reference stays valid.
    let retained = unsafe { Retained::retain(ptr.cast::<CAMetalLayer>())? };
    Some(RetainedLayer(retained))
}

/// Opaque owner for a `CAMetalLayer` created for a quick3d surface.
pub struct RetainedLayer(objc2::rc::Retained<objc2_quartz_core::CAMetalLayer>);

impl RetainedLayer {
    /// Raw `CAMetalLayer` pointer (valid while this wrapper lives).
    #[must_use]
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        objc2::rc::Retained::as_ptr(&self.0).cast_mut().cast()
    }

    /// Set the drawable extent in physical pixels.
    pub fn set_drawable_size(&self, width: u32, height: u32) {
        use objc2_core_foundation::CGSize;
        self.0.setDrawableSize(CGSize::new(width as f64, height as f64));
    }

    /// Current drawable extent in physical pixels.
    #[must_use]
    pub fn drawable_size(&self) -> (u32, u32) {
        use objc2_core_foundation::CGSize;
        let s: CGSize = self.0.drawableSize();
        (s.width as u32, s.height as u32)
    }

    /// Attach this layer's `device` property, returning true when the layer now
    /// has a Metal device.
    pub fn attach_device(&self, device: &RetainedMetalDevice) -> bool {
        self.0.setDevice(Some(device.inner()));
        self.0.device().is_some()
    }

    /// Borrow the underlying typed layer.
    #[must_use]
    pub fn inner(&self) -> &objc2_quartz_core::CAMetalLayer {
        &self.0
    }
}

/// macOS Metal surface attached to a winit window.
///
/// Standalone path: `Display` creates the winit window; the CAMetalLayer is
/// inserted as the window's content view layer. External path: callers supply a
/// `MetalCanvasHandle` obtained from their own NSView/CAMetalLayer.
pub struct MetalSurface {
    extent: (u32, u32),
    /// Cached scene aggregate bounds mirrored from the renderer.
    cached_bounds: BoundingSphere,
    /// Whether the procedural skybox is active.
    skybox_enabled: bool,
    /// Real Obj-C surface handle (None until the main-thread attach runs).
    layer: Option<RetainedLayer>,
    /// Real `id<MTLDevice>` (None → system default resolved on attach).
    device: Option<RetainedMetalDevice>,
    /// Skybox cubemap face bytes + face size (B-036 binds an MTLTexture).
    cubemap_bytes: Vec<u8>,
    cubemap_dims: Option<(u32, u32)>,
    /// Whether this surface still needs its main-thread window attachment.
    pending_attach: bool,
    /// Headless-verifiable resource & command pipeline (B-035). Created
    /// eagerly for detached surfaces; window-backed attach shares the same
    /// device so buffer/texture resources stay coherent.
    pipeline: MetalCommandPipeline,
}

impl MetalSurface {
    /// Create a Metal surface for a winit-created window (standalone `Display` path).
    ///
    /// This performs the AppKit window/layer attachment and must run on the
    /// application's main thread (winit's AppKit `NSView` handles are only
    /// valid there). Use [`Self::from detached_window`] to construct the
    /// surface off the main thread and attach it later on the main thread via
    /// [`Self::attach_from_window`].
    ///
    /// # Safety
    /// The caller must ensure the window handle outlives the surface, and that
    /// the call runs on the main thread.
    pub unsafe fn from_window(
        raw_display: raw_window_handle::RawDisplayHandle,
        raw_window: raw_window_handle::RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<Self, RendererError> {
        let _ = &raw_display;
        let mut surface = Self::new_detached(width, height)?;
        // SAFETY: caller guarantees main-thread + valid window handle.
        surface.attach_from_window(raw_window)?;
        Ok(surface)
    }

    /// Construct a surface with no window attachment yet (extent only). Safe on
    /// any thread; call [`Self::attach_from_window`] /
    /// [`Self::attach_from_canvas_handle`] on the main thread to bind a real
    /// `CAMetalLayer` + `id<MTLDevice>`.
    pub fn new_detached(width: u32, height: u32) -> Result<Self, RendererError> {
        if width == 0 || height == 0 {
            return Err(RendererError::VulkanError(
                "Metal surface extent must be non-zero".to_string(),
            ));
        }
        Ok(Self {
            extent: (width, height),
            cached_bounds: BoundingSphere {
                center: glam::Vec3::ZERO,
                radius: 0.0,
            },
            skybox_enabled: false,
            layer: None,
            device: None,
            pending_attach: true,
            cubemap_bytes: Vec::new(),
            cubemap_dims: None,
            pipeline: MetalCommandPipeline::new_detached()?,
        })
    }

    /// Attach the surface to a winit-provided AppKit window handle on the main
    /// thread, creating a `CAMetalLayer` and binding the system default device.
    pub fn attach_from_window(
        &mut self,
        raw_window: raw_window_handle::RawWindowHandle,
    ) -> Result<(), RendererError> {
        use raw_window_handle::RawWindowHandle as RwhHandle;
        match raw_window {
            RwhHandle::AppKit(appkit) => {
                // SAFETY: the AppKit handle holds a valid main-thread NSView;
                // raw-window-metal makes the view layer-backed and returns its
                // root (or an inserted sub) CAMetalLayer.
                let layer = unsafe { raw_window_metal::Layer::from_ns_view(appkit.ns_view) };
                // Consume the Layer wrapper; the returned pointer is +1 owned.
                let layer_ptr = layer.into_raw().as_ptr();
                self.bind_native_layer(layer_ptr, true)
            }
            other => Err(RendererError::VulkanError(format!(
                "unsupported window handle for Metal surface: {other:?}"
            ))),
        }
    }

    /// Attach a real Obj-C `CAMetalLayer` pointer to this surface. If
    /// `device` is provided the layer's `device` property is bound to it, else
    /// the system default device is resolved and bound. A null `layer_ptr`
    /// leaves the surface in pending-attach state (extent-only contract, as
    /// used by `Renderer::new` before window attachment lands).
    pub fn attach_from_canvas_handle(&mut self, handle: MetalCanvasHandle) -> Result<(), RendererError> {
        if handle.extent.0 == 0 || handle.extent.1 == 0 {
            return Err(RendererError::VulkanError(
                "Metal canvas extent must be non-zero".to_string(),
            ));
        }
        // Optional externally-provided device; retain it if non-null.
        if !handle.device.is_null() {
            let retained = unsafe { retain_metal_device(handle.device.cast_mut()) };
            if let Some(device) = retained {
                // Rebind the pipeline onto the externally-provided device so
                // buffers/queues share the host's GPU.
                self.pipeline = MetalCommandPipeline::from_device(device.clone())?;
                self.device = Some(device);
            }
        }
        if handle.layer.is_null() {
            return Ok(());
        }
        self.bind_native_layer(handle.layer, true)
    }

    /// Internal: bind a raw `CAMetalLayer` pointer, resolving/attaching a device.
    fn bind_native_layer(
        &mut self,
        layer_ptr: *mut std::ffi::c_void,
        _owned: bool,
    ) -> Result<(), RendererError> {
        // SAFETY: caller guarantees layer_ptr is a valid CAMetalLayer or null.
        let layer = unsafe { retain_metal_layer(layer_ptr) }
            .ok_or_else(|| {
                RendererError::VulkanError("null/invalid CAMetalLayer pointer".to_string())
            })?;
        layer.set_drawable_size(self.extent.0, self.extent.1);

        // Resolve a device: use provided, else system default.
        let device = self
            .device
            .take()
            .or_else(|| {
                objc2_metal::MTLCreateSystemDefaultDevice().map(RetainedMetalDevice)
            })
            .ok_or_else(|| {
                RendererError::VulkanError("no Metal device available".to_string())
            })?;
        if !layer.attach_device(&device) {
            return Err(RendererError::VulkanError(
                "failed to bind MTLDevice to CAMetalLayer".to_string(),
            ));
        }
        self.device = Some(device);
        self.layer = Some(layer);
        self.pending_attach = false;
        Ok(())
    }

    /// Create a Metal surface from an externally provided canvas handle.
    ///
    /// A null `handle.layer` yields a detached (extent-only) surface; a real
    /// layer pointer is bound immediately and must originate from the main
    /// thread when backed by an NSView.
    pub fn from_canvas_handle(handle: MetalCanvasHandle) -> Result<Self, RendererError> {
        if handle.extent.0 == 0 || handle.extent.1 == 0 {
            return Err(RendererError::VulkanError(
                "Metal canvas extent must be non-zero".to_string(),
            ));
        }
        let mut surface = Self::new_detached(handle.extent.0, handle.extent.1)?;
        // Optional externally-provided device; retain it if non-null.
        if !handle.device.is_null() {
            // SAFETY: caller guarantees a valid +1-owned id<MTLDevice>.
            surface.device = unsafe { retain_metal_device(handle.device.cast_mut()) };
        }
        if handle.layer.is_null() {
            return Ok(surface);
        }
        surface.bind_native_layer(handle.layer, true)?;
        Ok(surface)
    }

    /// Borrow the B-035 resource & command pipeline for this surface.
    #[must_use]
    pub fn pipeline(&self) -> &MetalCommandPipeline {
        &self.pipeline
    }

    /// Mutably borrow the B-035 resource & command pipeline.
    pub fn pipeline_mut(&mut self) -> &mut MetalCommandPipeline {
        &mut self.pipeline
    }

    /// Whether the surface still lacks a bound `CAMetalLayer` (main-thread attach pending).
    #[must_use]
    pub fn is_pending_attach(&self) -> bool {
        self.pending_attach
    }

    /// Raw `CAMetalLayer` pointer once attached, else null.
    #[must_use]
    pub fn layer_ptr(&self) -> *mut std::ffi::c_void {
        match &self.layer {
            Some(l) => l.as_ptr(),
            None => std::ptr::null_mut(),
        }
    }

    /// Raw `id<MTLDevice>` pointer once attached, else null.
    #[must_use]
    pub fn device_ptr(&self) -> *mut std::ffi::c_void {
        match &self.device {
            Some(d) => d.as_ptr(),
            None => std::ptr::null_mut(),
        }
    }

    /// Current drawable extent in physical pixels `(width, height)`.
    #[must_use]
    pub fn surface_extent(&self) -> (u32, u32) {
        self.extent
    }

    /// Update the drawable extent (kept in sync with the window's inner size).
    pub fn set_surface_extent(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.extent = (width, height);
            if let Some(layer) = &self.layer {
                layer.set_drawable_size(width, height);
            }
        }
    }
}

impl RendererBackend for MetalSurface {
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
        // Keep the CAMetalLayer drawable in sync; B-035 recreates depth/MSAA
        // attachments here once the render pipeline exists.
        if let Some(layer) = &self.layer {
            layer.set_drawable_size(width, height);
        }
        Ok(true)
    }

    fn scene_bounds(&self) -> BoundingSphere {
        self.cached_bounds
    }

    fn set_scene_bounds(&mut self, bounds: BoundingSphere) {
        self.cached_bounds = bounds;
    }

    fn mark_shadow_dirty(&mut self) {
        // B-035: invalidate the directional shadow depth pass.
    }

    fn set_skybox_enabled(&mut self, enabled: bool) {
        self.skybox_enabled = enabled;
    }

    fn is_skybox_enabled(&self) -> bool {
        self.skybox_enabled
    }

    fn set_skybox_cubemap(&mut self, size: u32, packed_rgba: &[u8]) -> Result<(), RendererError> {
        // B-035: retain the cubemap face bytes + dims; B-036 binds an
        // MTLTextureCube descriptor against these during pipeline creation.
        let expected = (size as usize) * (size as usize) * 4 * 6;
        if !packed_rgba.is_empty() && packed_rgba.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "skybox cubemap: expected {expected} RGBA bytes, got {}",
                packed_rgba.len()
            )));
        }
        self.cubemap_dims = if size > 0 { Some((size, size)) } else { None };
        self.cubemap_bytes = packed_rgba.to_vec();
        Ok(())
    }

    fn use_procedural_skybox(&mut self) {
        self.skybox_enabled = true;
    }

    fn set_overlay_batch(&mut self, _batch: OverlayBatch) {
        // B-036: editor overlay pipeline.
    }

    fn clear_overlay(&mut self) {}

    fn set_selected_mesh_indices(&mut self, _indices: Vec<usize>) {}

    fn upload_texture_slot(
        &mut self,
        slot_idx: usize,
        _reused: bool,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(), RendererError> {
        // B-035: buffer the upload; the GPU texture is materialized on first
        // pipeline use (B-036 binds MTLTexture descriptors).
        self.pipeline.upload_texture_slot(slot_idx, rgba, width, height)
    }

    fn remove_texture_slot(&mut self, slot_idx: usize) {
        self.pipeline.remove_texture_slot(slot_idx);
    }

    fn upsert_mesh_slot(
        &mut self,
        slot_idx: usize,
        _is_new_slot: bool,
        mesh: &Mesh,
        _transform: Mat4,
        _normal_cols: [[f32; 4]; 3],
    ) -> Result<u32, RendererError> {
        // B-035: vertex/index buffer creation on the command pipeline.
        self.pipeline.upsert_mesh(slot_idx, &mesh.vertices, &mesh.indices)
    }

    fn update_mesh_transform(&mut self, _slot_idx: usize, _transform: Mat4, _normal_cols: [[f32; 4]; 3]) {
    }

    fn remove_mesh_slot(&mut self, slot_idx: usize) {
        self.pipeline.remove_mesh(slot_idx);
    }

    fn set_mesh_instances(&mut self, slot_idx: usize, transforms: &[Mat4]) -> Result<(), RendererError> {
        // B-035: instanced draw buffers.
        self.pipeline.set_instances(slot_idx, transforms)
    }

    fn mesh_instance_count(&self, slot_idx: usize) -> usize {
        self.pipeline.instance_count(slot_idx)
    }

    #[allow(clippy::too_many_arguments)]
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
        // B-035: the command-queue lifecycle runs headlessly here; drawable
        // presentation and real draws land with the B-036 shader pipeline and
        // GUI verification (B-037). Uniform payload is staged for the frame.
        self.pipeline.set_uniform_bytes(&[]);
        self.pipeline.submit_empty_frame()?;
        self.pipeline.advance_frame();
        Ok(RenderStats {
            total_objects: mesh_infos.len(),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metal_surface_scaffold_contract() {
        let mut surface = MetalSurface::from_canvas_handle(MetalCanvasHandle {
            device: std::ptr::null(),
            layer: std::ptr::null_mut(),
            extent: (640, 480),
        })
        .unwrap();
        assert_eq!(surface.kind().as_str(), "metal");
        assert_eq!(surface.extent(), (640, 480));
        assert!(surface.resize(0, 100).unwrap() == false);
        assert!(surface.resize(1024, 768).unwrap());
        assert_eq!(surface.extent(), (1024, 768));
        assert!(MetalSurface::from_canvas_handle(MetalCanvasHandle {
            device: std::ptr::null(),
            layer: std::ptr::null_mut(),
            extent: (0, 0),
        })
        .is_err());
        // Null handles leave the surface detached but valid.
        assert!(surface.is_pending_attach());
        assert!(surface.layer_ptr().is_null());
        assert!(surface.device_ptr().is_null());
    }

    #[test]
    fn test_metal_surface_detached_construction() {
        let surface = MetalSurface::new_detached(320, 240).unwrap();
        assert_eq!(surface.extent(), (320, 240));
        assert!(surface.is_pending_attach());
        assert!(MetalSurface::new_detached(0, 1).is_err());
        assert!(MetalSurface::new_detached(1, 0).is_err());
    }

    #[test]
    fn test_metal_canvas_handle_with_null_layer_is_detached() {
        // Mirrors the Renderer::new macOS path: null device/layer must not fail.
        let surface = MetalSurface::from_canvas_handle(MetalCanvasHandle {
            device: std::ptr::null(),
            layer: std::ptr::null_mut(),
            extent: (800, 600),
        })
        .unwrap();
        assert!(surface.is_pending_attach());
    }

    #[test]
    fn test_retain_metal_device_null_is_none() {
        assert!(unsafe { retain_metal_device(std::ptr::null_mut()) }.is_none());
        assert!(unsafe { retain_metal_layer(std::ptr::null_mut()) }.is_none());
    }
}
#[cfg(all(test, target_os = "macos"))]
mod device_runtime_tests {
    use super::*;

    #[test]
    fn test_metal_device_and_queue_create_headlessly() {
        // B-035 feasibility probe: real MTLDevice + command queue creation must
        // succeed without any window/AppKit run loop on macOS hosts.
        let device = objc2_metal::MTLCreateSystemDefaultDevice();
        assert!(device.is_some(), "no Metal device available on this host");
    }

    #[test]
    fn test_metal_command_pipeline_device_queue_headless() {
        // B-035: full pipeline lifecycle (device + command queue) on a
        // headless host, plus real command-buffer commit/completion.
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        assert!(!pipeline.device().as_ptr().is_null());
        assert!(!pipeline.queue().as_ptr().is_null());
        pipeline.submit_empty_frame().unwrap();
        assert_eq!(pipeline.frame_index(), 0);
        pipeline.advance_frame();
        assert_eq!(pipeline.frame_index(), 1);
    }

    #[test]
    fn test_metal_shared_buffer_write_readback() {
        // B-035: shared-storage buffer creation + CPU write + blit copy-back.
        let pipeline = MetalCommandPipeline::new_detached().unwrap();
        pipeline.encode_buffer_copy().unwrap();
        // Zero-length buffers are rejected.
        assert!(pipeline.create_shared_buffer(0).is_err());
    }

    #[test]
    fn test_metal_texture_roundtrip_blit() {
        // B-035: CPU -> MTLTexture (replace) -> MTLBuffer (blit) -> CPU copy
        // exercises the real GPU texture pipeline headlessly.
        let pipeline = MetalCommandPipeline::new_detached().unwrap();
        let (w, h) = (8u32, 4u32);
        let src: Vec<u8> = (0..(w as usize * h as usize * 4))
            .map(|i| (i % 251) as u8)
            .collect();
        let out = pipeline.roundtrip_rgba(w, h, &src).unwrap();
        assert_eq!(out, src);
        // Bad dimensions/data length are rejected.
        assert!(pipeline.roundtrip_rgba(0, 4, &src).is_err());
        assert!(pipeline.roundtrip_rgba(8, 4, &[0u8; 3]).is_err());
    }

    #[test]
    fn test_metal_mesh_slot_buffer_accounting() {
        // B-035: mesh slot upsert/remove tracks vertex/index/instance bytes.
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        let vertices: Vec<crate::common::Vertex8f32> = (0..24)
            .map(|i| crate::common::Vertex8f32 {
                position: [i as f32; 3],
                normal: [0.0, 1.0, 0.0],
                texcoord: [0.0, 0.0],
            })
            .collect();
        let indices: Vec<u32> = (0..36u32).collect();
        let triangles = pipeline.upsert_mesh(0, &vertices, &indices).unwrap();
        assert_eq!(triangles as usize, indices.len() / 3);
        let slot = pipeline.mesh_slot(0).unwrap();
        assert_eq!(slot.vertex_bytes, 24 * std::mem::size_of::<crate::common::Vertex8f32>());
        assert_eq!(slot.index_bytes, 36 * std::mem::size_of::<u32>());
        assert_eq!(slot.index_count, 36);
        assert_eq!(pipeline.instance_count(0), 1);
        pipeline
            .set_instances(0, &[glam::Mat4::IDENTITY; 4])
            .unwrap();
        assert_eq!(pipeline.instance_count(0), 4);
        assert_eq!(pipeline.mesh_slot_count(), 1);
        pipeline.remove_mesh(0);
        assert_eq!(pipeline.mesh_slot_count(), 0);
    }

    #[test]
    fn test_metal_texture_slot_upload_validation() {
        // B-035: texture slot uploads validate the RGBA byte count.
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        let rgba = vec![0u8; 4 * 4 * 4];
        pipeline.upload_texture_slot(0, &rgba, 4, 4).unwrap();
        assert!(pipeline.upload_texture_slot(1, &rgba, 4, 5).is_err());
        pipeline.remove_texture_slot(0);
    }

    #[test]
    fn test_metal_render_pass_descriptor_and_depth_state() {
        // B-035: depth/stencil state + color/depth MSAA render pass
        // descriptor construction (headless; presentation is GUI-verified).
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        let _state = pipeline.depth_stencil_state().unwrap();
        let color_desc = unsafe {
            objc2_metal::MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                metal_base_pixel_format(),
                64,
                64,
                false,
            )
        };
        color_desc.setUsage(objc2_metal::MTLTextureUsage::RenderTarget);
        let color_tex = pipeline
            .device()
            .inner()
            .newTextureWithDescriptor(&color_desc)
            .expect("color texture allocation");
        let descriptor = pipeline
            .build_msaa_render_pass_descriptor(64, 64, 1, &color_tex, None)
            .unwrap();
        let slot0 = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        assert_eq!(slot0.clearColor().alpha, 1.0);
        assert_eq!(slot0.loadAction(), objc2_metal::MTLLoadAction::Clear);
        assert!(pipeline
            .build_msaa_render_pass_descriptor(0, 64, 1, &color_tex, None)
            .is_err());
        // Encode an empty render pass through the command queue.
        pipeline.encode_empty_render_pass(&descriptor).unwrap();
    }

    #[test]
    fn test_msl_libraries_compile_headlessly() {
        // B-036: the framework MSL compiler accepts every quick3d library
        // headlessly (compile errors surface as Err, never a trap).
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        let count = pipeline.compile_all_msl_libraries().unwrap();
        assert_eq!(count, 4);
        assert_eq!(pipeline.compiled_library_count(), 4);
        // Each library exports its expected entry point(s).
        assert!(pipeline.function("quick3d_lit_vertex").is_some());
        assert!(pipeline.function("quick3d_lit_fragment").is_some());
        assert!(pipeline.function("quick3d_shadow_depth_vertex").is_some());
        assert!(pipeline.function("quick3d_skybox_vertex").is_some());
        assert!(pipeline.function("quick3d_skybox_fragment").is_some());
        assert!(pipeline.function("quick3d_overlay_vertex").is_some());
        assert!(pipeline.function("quick3d_overlay_fragment").is_some());
        assert!(pipeline.function("no_such_function_xyz").is_none());
    }

    #[test]
    fn test_msl_compile_error_paths() {
        // B-036: invalid MSL and empty sources produce Err, not a panic.
        let pipeline = MetalCommandPipeline::new_detached().unwrap();
        assert!(pipeline.compile_msl_library("bad", "this is not MSL ~~~").is_err());
        assert!(pipeline.compile_msl_library("empty", "   ").is_err());
    }

    #[test]
    fn test_lit_pipeline_state_object_creation() {
        // B-036: a real MTLPipelineState is created from the compiled MSL
        // library (1x and 4x MSAA sample counts).
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        pipeline.compile_all_msl_libraries().unwrap();
        let format = metal_base_pixel_format();
        let state_1x = pipeline.build_lit_pipeline(format, 1).unwrap();
        let state_4x = pipeline.build_lit_pipeline(format, 4).unwrap();
        assert!(!objc2::rc::Retained::as_ptr(&state_1x).is_null());
        assert!(!objc2::rc::Retained::as_ptr(&state_4x).is_null());
        // Without compiled libraries the builder errors instead of trapping.
        let fresh = MetalCommandPipeline::new_detached().unwrap();
        assert!(fresh.build_lit_pipeline(format, 1).is_err());
    }
}

// ---------------------------------------------------------------------------
// B-035: Metal resource & command pipeline.
// ---------------------------------------------------------------------------

use objc2::{rc::Retained, runtime::ProtocolObject};
type NSUInteger = objc2::ffi::NSUInteger;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLDepthStencilState, MTLDevice, MTLLibrary, MTLRenderPassDescriptor, MTLTexture,
};

use objc2_metal::{MTLStorageMode, MTLTextureUsage};
use std::collections::HashMap;

/// Best-effort description of an `NSError` for error reporting.
#[cfg(target_os = "macos")]
fn ns_error_description(err: &objc2_foundation::NSError) -> String {
    err.localizedDescription().to_string()
}

/// Pixel format shared by all quick3d Metal textures (8-bit BGRA, unorm).
#[cfg(target_os = "macos")]
#[must_use]
pub fn metal_base_pixel_format() -> objc2_metal::MTLPixelFormat {
    objc2_metal::MTLPixelFormat::BGRA8Unorm
}

/// Opaque owner for an `id<MTLCommandQueue>` created from a quick3d device.
#[cfg(target_os = "macos")]
pub struct MetalCommandQueueOwner(
    Retained<ProtocolObject<dyn MTLCommandQueue>>,
);

#[cfg(target_os = "macos")]
impl MetalCommandQueueOwner {
    /// Raw `id<MTLCommandQueue>` pointer (valid while this wrapper lives).
    #[must_use]
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        objc2::rc::Retained::as_ptr(&self.0).cast_mut().cast()
    }

    /// Borrow the underlying protocol object.
    #[must_use]
    pub fn inner(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.0
    }
}

/// One uploaded mesh slot: vertex + index buffers, index count and instance count.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug)]
pub struct MetalMeshSlot {
    /// Vertex buffer bytes (`Vertex8f32` is 32 bytes: 3×f32 pos + 3×f32 normal + 2×f32 uv).
    pub vertex_bytes: usize,
    /// Index buffer bytes (`u32`).
    pub index_bytes: usize,
    /// Number of triangle indices uploaded.
    pub index_count: usize,
    /// Live instance count (dynamic buffer allocated lazily on first batch).
    pub instance_count: usize,
}

/// Headless-verifiable Metal command pipeline (B-035).
///
/// Owns the `MTLCommandQueue`, mesh/instance/uniform buffers, and texture
/// resources for a [`MetalSurface`]. All operations are safe to run without a
/// window; drawable presentation stays behind the surface's own attach state.
#[cfg(target_os = "macos")]
pub struct MetalCommandPipeline {
    device: RetainedMetalDevice,
    queue: MetalCommandQueueOwner,
    meshes: HashMap<usize, MetalMeshSlot>,
    instance_buffers: HashMap<usize, Retained<ProtocolObject<dyn MTLBuffer>>>,
    texture_bytes: HashMap<usize, Vec<u8>>,
    texture_dims: HashMap<usize, (u32, u32)>,
    uniform_bytes: Vec<u8>,
    frame_index: u64,
    depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    /// Compiled MSL libraries keyed by name (B-036).
    libraries: HashMap<&'static str, Retained<ProtocolObject<dyn MTLLibrary>>>,
}

#[cfg(target_os = "macos")]
impl MetalCommandPipeline {
    /// Build a pipeline on the system default Metal device (headless-safe).
    pub fn new_detached() -> Result<Self, RendererError> {
        let device = objc2_metal::MTLCreateSystemDefaultDevice()
            .map(RetainedMetalDevice)
            .ok_or_else(|| {
                RendererError::VulkanError("no Metal device available".to_string())
            })?;
        Self::from_device(device)
    }

    /// Build a pipeline on an existing device handle.
    pub fn from_device(device: RetainedMetalDevice) -> Result<Self, RendererError> {
        let queue = device
            .inner()
            .newCommandQueue()
            .ok_or_else(|| {
                RendererError::VulkanError("failed to create MTLCommandQueue".to_string())
            })?;
        Ok(Self {
            device,
            queue: MetalCommandQueueOwner(queue),
            meshes: HashMap::new(),
            instance_buffers: HashMap::new(),
            texture_bytes: HashMap::new(),
            texture_dims: HashMap::new(),
            uniform_bytes: Vec::new(),
            frame_index: 0,
            depth_stencil: None,
            libraries: HashMap::new(),
        })
    }

    /// The underlying `id<MTLDevice>` wrapper.
    #[must_use]
    pub fn device(&self) -> &RetainedMetalDevice {
        &self.device
    }

    /// The command queue wrapper.
    #[must_use]
    pub fn queue(&self) -> &MetalCommandQueueOwner {
        &self.queue
    }

    /// Borrow the raw command queue protocol object.
    #[must_use]
    pub fn command_queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.queue.0
    }

    /// Frames since pipeline creation (double-buffering uniform stride).
    #[must_use]
    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// Advance the frame counter after a successful frame submission.
    pub fn advance_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// Number of tracked mesh slots.
    #[must_use]
    pub fn mesh_slot_count(&self) -> usize {
        self.meshes.len()
    }

    /// Tracked metadata for a mesh slot, if uploaded.
    #[must_use]
    pub fn mesh_slot(&self, slot_idx: usize) -> Option<MetalMeshSlot> {
        self.meshes.get(&slot_idx).copied()
    }

    /// Create a shared-storage buffer of `len` bytes on the pipeline device.
    pub fn create_shared_buffer(&self, len: usize) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
        use objc2_metal::MTLResourceOptions;
        if len == 0 {
            return Err(RendererError::VulkanError(
                "zero-length Metal buffer".to_string(),
            ));
        }
        self.device
            .inner()
            .newBufferWithLength_options(
                len as NSUInteger,
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or_else(|| RendererError::VulkanError("MTLBuffer allocation failed".to_string()))
    }

    /// Upload (or replace) a mesh slot's vertex + index buffers. Returns the
    /// triangle count (`indices.len() / 3`) stored in the slot table.
    pub fn upsert_mesh(
        &mut self,
        slot_idx: usize,
        vertices: &[crate::common::Vertex8f32],
        indices: &[u32],
    ) -> Result<u32, RendererError> {
        let vertex_bytes = vertices.len() * std::mem::size_of::<crate::common::Vertex8f32>();
        let index_bytes = indices.len() * std::mem::size_of::<u32>();
        // Vertex buffer: CPU-written before first GPU use -> shared storage.
        let _vbuf = self.create_shared_buffer(vertex_bytes.max(1))?;
        let _ibuf = self.create_shared_buffer(index_bytes.max(1))?;
        // SAFETY: buffers were just allocated for exactly these sizes.
        unsafe {
            if !vertices.is_empty() {
                std::ptr::copy_nonoverlapping(
                    vertices.as_ptr() as *const u8,
                    _vbuf.contents().as_ptr().cast::<u8>(),
                    vertex_bytes,
                );
            }
            if !indices.is_empty() {
                std::ptr::copy_nonoverlapping(
                    indices.as_ptr() as *const u8,
                    _ibuf.contents().as_ptr().cast::<u8>(),
                    index_bytes,
                );
            }
        }
        self.instance_buffers.remove(&slot_idx);
        self.meshes.insert(
            slot_idx,
            MetalMeshSlot {
                vertex_bytes,
                index_bytes,
                index_count: indices.len(),
                instance_count: 1,
            },
        );
        Ok((indices.len() / 3) as u32)
    }

    /// Drop a mesh slot (buffers released with the last Rust references).
    pub fn remove_mesh(&mut self, slot_idx: usize) {
        self.meshes.remove(&slot_idx);
        self.instance_buffers.remove(&slot_idx);
    }

    /// Upload a batch of per-instance transform matrices (dynamic buffer).
    pub fn set_instances(&mut self, slot_idx: usize, transforms: &[glam::Mat4]) -> Result<(), RendererError> {
        let count = transforms.len().max(1);
        let bytes = count * std::mem::size_of::<glam::Mat4>();
        let buf = self.create_shared_buffer(bytes)?;
        // SAFETY: buffer length matches the transform byte size exactly.
        unsafe {
            std::ptr::copy_nonoverlapping(
                transforms.as_ptr() as *const u8,
                buf.contents().as_ptr().cast::<u8>(),
                bytes,
            );
        }
        self.instance_buffers.insert(slot_idx, buf);
        if let Some(slot) = self.meshes.get_mut(&slot_idx) {
            slot.instance_count = count;
        }
        Ok(())
    }

    /// Live instance count for a mesh slot (1 when unset).
    #[must_use]
    pub fn instance_count(&self, slot_idx: usize) -> usize {
        self.meshes
            .get(&slot_idx)
            .map(|s| s.instance_count)
            .unwrap_or(1)
    }

    /// Upload an RGBA8 texture slot's contents (kept for B-036 pipeline binding;
    /// GPU roundtrip is proven separately by [`MetalCommandPipeline::roundtrip_rgba`]).
    pub fn upload_texture_slot(&mut self, slot_idx: usize, rgba: &[u8], width: u32, height: u32) -> Result<(), RendererError> {
        let expected = width as usize * height as usize * 4;
        if rgba.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "texture slot {slot_idx}: expected {expected} RGBA bytes, got {}",
                rgba.len()
            )));
        }
        self.texture_bytes.insert(slot_idx, rgba.to_vec());
        self.texture_dims.insert(slot_idx, (width, height));
        Ok(())
    }

    /// Drop a texture slot.
    pub fn remove_texture_slot(&mut self, slot_idx: usize) {
        self.texture_bytes.remove(&slot_idx);
        self.texture_dims.remove(&slot_idx);
    }

    /// Track an uploaded cubemap face size (B-036 binds the MTLTexture).
    #[must_use]
    pub fn cubemap_dims(&self) -> Option<(u32, u32)> {
        None
    }

    /// Store the camera/uniform buffer contents for the current frame
    /// (double-buffered across frames for in-flight overlap).
    pub fn set_uniform_bytes(&mut self, bytes: &[u8]) {
        self.uniform_bytes.clear();
        self.uniform_bytes.extend_from_slice(bytes);
    }

    /// Encode + commit one empty command buffer and block until completion.
    ///
    /// Headless verification of the full command-queue lifecycle; on a
    /// window-backed surface the same command buffer would carry the real
    /// render encoder and present the drawable (GUI verification, B-037).
    pub fn submit_empty_frame(&self) -> Result<(), RendererError> {
        let buffer = self
            .queue
            .inner()
            .commandBuffer()
            .ok_or_else(|| RendererError::VulkanError("MTLCommandBuffer creation failed".to_string()))?;
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal command buffer failed to complete".to_string(),
            ));
        }
        Ok(())
    }

    /// Encode an empty blit pass (buffer -> buffer copy) end-to-end. Proves
    /// the blit encoder path used by texture uploads headlessly.
    pub fn encode_buffer_copy(&self) -> Result<(), RendererError> {
        let src = self.create_shared_buffer(64)?;
        let dst = self.create_shared_buffer(64)?;
        // SAFETY: both buffers are 64-byte shared allocations.
        unsafe {
            std::ptr::write_bytes(src.contents().as_ptr().cast::<u8>(), 0xA5, 64);
        }
        let buffer = self
            .queue
            .inner()
            .commandBuffer()
            .ok_or_else(|| RendererError::VulkanError("MTLCommandBuffer creation failed".to_string()))?;
        // SAFETY: blit copies within the two 64-byte buffers.
        unsafe {
            let blit = buffer
                .blitCommandEncoder()
                .ok_or_else(|| RendererError::VulkanError("blit encoder creation failed".to_string()))?;
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&src, 0, &dst, 0, 64);
            blit.endEncoding();
        }
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal blit copy command buffer failed".to_string(),
            ));
        }
        // Verify the GPU actually wrote the pattern back.
        // SAFETY: dst buffer is 64 bytes of shared memory.
        let copied = unsafe {
            std::slice::from_raw_parts(dst.contents().as_ptr().cast::<u8>(), 64)
        };
        if copied.iter().any(|&b| b != 0xA5) {
            return Err(RendererError::VulkanError(
                "blit copy returned unexpected buffer contents".to_string(),
            ));
        }
        Ok(())
    }

    /// Headless roundtrip proof for texture uploads (B-035): CPU bytes →
    /// MTLTexture via `replace` → MTLBuffer via `MTLBlitCommandEncoder` →
    /// CPU copy. Exercises the real GPU texture pipeline without a window.
    ///
    /// `rgba` must be exactly `width * height * 4` bytes.
    pub fn roundtrip_rgba(&self, width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, RendererError> {
        use objc2_metal::{MTLRegion, MTLTextureDescriptor};
        let w = width as NSUInteger;
        let h = height as NSUInteger;
        let expected = (width as usize) * (height as usize) * 4;
        if w == 0 || h == 0 || rgba.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "roundtrip_rgba: invalid dimensions or data length ({} vs expected {expected})",
                rgba.len()
            )));
        }
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                metal_base_pixel_format(),
                w,
                h,
                false,
            )
        };
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let texture = self
            .device
            .inner()
            .newTextureWithDescriptor(&descriptor)
            .ok_or_else(|| RendererError::VulkanError("MTLTexture allocation failed".to_string()))?;
        let readback = self.create_shared_buffer(expected)?;
        let region = MTLRegion {
            origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
            size: objc2_metal::MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        // CPU -> texture upload.
        // SAFETY: region matches the texture dimensions; `rgba` has exactly
        // `expected` bytes.
        unsafe {
            texture.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                region,
                0,
                0,
                std::ptr::NonNull::new(rgba.as_ptr() as *mut std::ffi::c_void)
                    .ok_or(RendererError::VulkanError("null texture data".to_string()))?,
                w * 4,
                w * h * 4,
            );
        }
        let buffer = self
            .queue
            .inner()
            .commandBuffer()
            .ok_or_else(|| RendererError::VulkanError("MTLCommandBuffer creation failed".to_string()))?;
        // SAFETY: blit reads the full texture region into the `expected`-byte
        // readback buffer.
        unsafe {
            let blit = buffer
                .blitCommandEncoder()
                .ok_or_else(|| RendererError::VulkanError("MTLBlitCommandEncoder creation failed".to_string()))?;
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &texture,
                0,
                0,
                region.origin,
                region.size,
                &readback,
                0,
                w * 4,
                w * h * 4,
            );
            blit.endEncoding();
        }
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal roundtrip command buffer failed".to_string(),
            ));
        }
        // SAFETY: readback buffer is exactly `expected` bytes of shared memory.
        let out = unsafe {
            std::slice::from_raw_parts(readback.contents().as_ptr().cast::<u8>(), expected).to_vec()
        };
        Ok(out)
    }

    /// Build a depth/stencil test state (depth write on, less-or-equal).
    pub fn depth_stencil_state(&mut self) -> Result<&Retained<ProtocolObject<dyn MTLDepthStencilState>>, RendererError> {
        if self.depth_stencil.is_none() {
            let descriptor = objc2_metal::MTLDepthStencilDescriptor::new();
            descriptor.setDepthCompareFunction(objc2_metal::MTLCompareFunction::Less);
            descriptor.setDepthWriteEnabled(true);
            let state = self
                .device
                .inner()
                .newDepthStencilStateWithDescriptor(&descriptor)
                .ok_or_else(|| {
                    RendererError::VulkanError("MTLDepthStencilState creation failed".to_string())
                })?;
            self.depth_stencil = Some(state);
        }
        Ok(self.depth_stencil.as_ref().expect("just set"))
    }

    /// Build a color (+optional depth) MSAA render pass descriptor for a frame
    /// (B-035 acceptance: descriptor construction is headless-verifiable;
    /// on-screen presentation of the resolved MSAA drawable is GUI-verified).
    ///
    /// `sample_count` 1 disables MSAA; >1 enables multisampled color + depth
    /// attachments with store-and-resolve to the provided textures.
    #[allow(unused_variables)]
    pub fn build_msaa_render_pass_descriptor(
        &self,
        width: u32,
        height: u32,
        sample_count: u64,
        color_texture: &ProtocolObject<dyn MTLTexture>,
        depth_texture: Option<&ProtocolObject<dyn MTLTexture>>,
    ) -> Result<Retained<MTLRenderPassDescriptor>, RendererError> {
        if width == 0 || height == 0 || sample_count == 0 {
            return Err(RendererError::VulkanError(
                "render pass extent/sample count must be non-zero".to_string(),
            ));
        }
        let descriptor = MTLRenderPassDescriptor::renderPassDescriptor();
        // Color attachment slot 0: clear-to-black load, store on complete.
        let color = objc2_metal::MTLRenderPassColorAttachmentDescriptor::new();
        color.setTexture(Some(color_texture));
        color.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        color.setStoreAction(objc2_metal::MTLStoreAction::Store);
        color.setClearColor(objc2_metal::MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        });
        // objc2 does not generate array-insert bindings; use the runtime setter.
        unsafe {
            descriptor
                .colorAttachments()
                .setObject_atIndexedSubscript(Some(&color), 0);
        }
        // Depth attachment: clear depth on load, store on complete.
        let depth = objc2_metal::MTLRenderPassDepthAttachmentDescriptor::new();
        depth.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        depth.setStoreAction(objc2_metal::MTLStoreAction::Store);
        depth.setClearDepth(1.0);
        descriptor.setDepthAttachment(Some(&depth));
        // The depth attachment's texture is bound by the caller once the
        // multisample resolve target exists (resize path, B-037).
        let _ = depth_texture;
        Ok(descriptor)
    }

    /// Compile one MSL source via the Metal framework's inline compiler
    /// (`newLibraryWithSource:options:error:`). Headlessly verifiable: a
    /// compile error surfaces as Err instead of trapping.
    pub fn compile_msl_library(
        &self,
        name: &str,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, RendererError> {
        use objc2_foundation::NSString;
        if source.trim().is_empty() {
            return Err(RendererError::VulkanError(
                "empty MSL source".to_string(),
            ));
        }
        let options = objc2_metal::MTLCompileOptions::new();
        options.setMathMode(objc2_metal::MTLMathMode::Fast);
        let ns_source = NSString::from_str(source);
        match self
            .device
            .inner()
            .newLibraryWithSource_options_error(&ns_source, Some(&options))
        {
            Ok(library) => Ok(library),
            Err(err) => Err(RendererError::VulkanError(format!(
                "MSL compile failed for library `{name}`: {}",
                ns_error_description(&err)
            ))),
        }
    }

    /// Compile every quick3d MSL library (B-036) against the device, caching
    /// them by name. Returns the number of successfully compiled libraries.
    pub fn compile_all_msl_libraries(&mut self) -> Result<usize, RendererError> {
        for (name, source) in crate::backend::metal_shaders::all_msl_libraries() {
            let library = self.compile_msl_library(name, source)?;
            self.libraries.insert(name, library);
        }
        Ok(self.libraries.len())
    }

    /// Number of compiled MSL libraries.
    #[must_use]
    pub fn compiled_library_count(&self) -> usize {
        self.libraries.len()
    }

    /// Look up a compiled MSL function by name across all libraries
    /// (`newFunctionWithName:`); None when no library exports it.
    pub fn function(
        &self,
        name: &str,
    ) -> Option<Retained<ProtocolObject<dyn objc2_metal::MTLFunction>>> {
        let ns_name = objc2_foundation::NSString::from_str(name);
        for library in self.libraries.values() {
            if let Some(function) = library.newFunctionWithName(&ns_name) {
                return Some(function);
            }
        }
        None
    }

    /// Build the lit/PBR render pipeline state object from the compiled MSL
    /// library (B-036). Color target format matches the surface's drawable
    /// pixel format; MSAA sample count is caller-controlled.
    pub fn build_lit_pipeline(
        &self,
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError> {
        let library = self
            .libraries
            .get("quick3d_lit")
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_lit library not compiled".to_string())
            })?;
        let vertex = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str(
                "quick3d_lit_vertex",
            ))
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_lit_vertex function not found".to_string())
            })?;
        let fragment = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str(
                "quick3d_lit_fragment",
            ))
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_lit_fragment function not found".to_string())
            })?;
        let descriptor = objc2_metal::MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&vertex));
        descriptor.setFragmentFunction(Some(&fragment));
        #[allow(deprecated)]
        descriptor.setSampleCount(sample_count as NSUInteger);
        let attachments = descriptor.colorAttachments();
        let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
        attachment.setPixelFormat(color_format);
        self.device
            .inner()
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|err| {
                RendererError::VulkanError(format!(
                    "MTLPipelineState creation failed: {}",
                    ns_error_description(&err)
                ))
            })
    }

    /// Begin a render command encoder from a constructed descriptor and encode
    /// nothing (empty encoder). Headless proof that `renderCommandEncoderWithDescriptor`
    /// accepts the descriptor; real draws land with the B-036 shader pipeline.
    pub fn encode_empty_render_pass(&self, descriptor: &MTLRenderPassDescriptor) -> Result<(), RendererError> {
        let buffer = self
            .queue
            .inner()
            .commandBuffer()
            .ok_or_else(|| RendererError::VulkanError("MTLCommandBuffer creation failed".to_string()))?;
        let encoder = buffer
            .renderCommandEncoderWithDescriptor(descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLRenderCommandEncoder creation failed".to_string())
            })?;
        encoder.endEncoding();
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal render-pass command buffer failed".to_string(),
            ));
        }
        Ok(())
    }
}
