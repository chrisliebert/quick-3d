// Copyright (c) 2016-2026 Chris Liebert
// This software is available under the "MIT License" see LICENSE
//
// B-060: Headless macOS Metal visual-correctness & Vulkan-parity suite.
//
// Drives the real Apple Metal device, MSL compiler, PSOs, Depth32Float
// attachment, RGBA8Unorm texture sampler, 32-byte Vertex8f32 stride,
// winding/cull mode, instancing, and draw ordering via `quick3d::MetalSurface`
// and offscreen `MTLTexture` + `MTLBlitCommandEncoder` readback (no window /
// `Display` / `NSView` is ever created, keeping `cargo test` headless).

#![cfg(target_os = "macos")]

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCullMode, MTLDevice, MTLIndexType, MTLLoadAction, MTLOrigin,
    MTLPixelFormat, MTLPrimitiveType, MTLRegion, MTLRenderCommandEncoder,
    MTLRenderPassColorAttachmentDescriptor, MTLRenderPassDescriptor, MTLResourceOptions,
    MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerState, MTLSize,
    MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage, MTLWinding,
};
use quick3d::camera::Camera;
use quick3d::common::{generate_pbr_vertices, Vertex8f32, VertexPbr};
use quick3d::renderer::{
    compute_normal_matrix_cols_public, OverlayBatch, OverlayVertex, Renderer, TextureColorSpace,
};
use quick3d::scene::Scene;
use quick3d::scenegraph::SceneGraph;
use quick3d::MetalSurface;

type NSUInteger = objc2::ffi::NSUInteger;

const W: u32 = 64;
const H: u32 = 64;
const CLEAR_RGBA: [f64; 4] = [10.0 / 255.0, 20.0 / 255.0, 40.0 / 255.0, 1.0];
const CLEAR_BYTES: [u8; 4] = [10, 20, 40, 255];

/// Mirrors `MetalFrameUniforms` in `src/backend/metal/mod.rs` and `FrameUniforms` in
/// `src/backend/metal/shaders.rs` (`quick3d_lit`, 448 bytes).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FrameUniformsPayload {
    projection: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    light_space_matrix: [[f32; 4]; 4],
    light_pos: [f32; 4],
    camera_pos: [f32; 4],
    camera_space_matrix: [[f32; 4]; 4],
    reflection_params: [f32; 4],
    viewport: [f32; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_params: [f32; 4],
    probe_position: [f32; 4],
    probe_box_min: [f32; 4],
    probe_box_max: [f32; 4],
}

/// Mirrors `DrawBlock` in `src/backend/metal/shaders.rs` (`quick3d_lit`).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DrawBlockPayload {
    model: [[f32; 4]; 4],
    normal_cols: [[f32; 4]; 4],
    diffuse: [f32; 4],
}

/// Mirrors `MetalMaterialUniforms` in `src/backend/metal/mod.rs` and
/// `MaterialUniforms` in `src/backend/metal/shaders.rs` (`quick3d_lit`, 144 bytes).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MaterialUniformsPayload {
    pbr_params: [f32; 4],
    uv_transform: [f32; 4],
    map_flags: [f32; 4],
    parallax_params: [f32; 4],
    emissive_params: [f32; 4],
    ao_params: [f32; 4],
    clearcoat_params: [f32; 4],
    sheen_params: [f32; 4],
    transmission_params: [f32; 4],
}

impl Default for MaterialUniformsPayload {
    fn default() -> Self {
        Self {
            pbr_params: [0.0, 0.85, 1.0, -1.0],
            uv_transform: [1.0, 1.0, 0.0, 0.0],
            map_flags: [0.0, 0.0, 0.0, 0.0],
            parallax_params: [0.0, quick3d::common::DEFAULT_PARALLAX_SCALE, 0.0, 0.0],
            emissive_params: [0.0, 0.0, 0.0, 0.0],
            ao_params: [0.0, 1.0, 0.0, 0.0],
            clearcoat_params: [0.0, 0.0, 0.0, 0.0],
            sheen_params: [0.0, 0.0, 0.0, 0.0],
            transmission_params: [0.0, quick3d::common::DEFAULT_IOR, 0.0, 0.0],
        }
    }
}

impl FrameUniformsPayload {
    fn from_camera(camera: &Camera, light_pos: Vec3) -> Self {
        let view_mat = Mat4::from_cols_array_2d(&camera.modelview_matrix);
        let cam_world = if view_mat.determinant().abs() > 1e-12 {
            let p = view_mat.inverse().w_axis;
            [p.x, p.y, p.z, 1.0]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        };
        // Metal NDC is +Y up (unlike Vulkan's -Y) and Z in [0, 1].
        let camera_space_matrix = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5, 1.0],
        ];
        let view_proj = Mat4::from_cols_array_2d(&camera_space_matrix)
            * Mat4::from_cols_array_2d(&camera.projection_matrix)
            * view_mat;
        let inv_view_proj = if view_proj.determinant().abs() > 1e-12 {
            view_proj.inverse().to_cols_array_2d()
        } else {
            Mat4::IDENTITY.to_cols_array_2d()
        };
        Self {
            projection: camera.projection_matrix,
            view: camera.modelview_matrix,
            light_space_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            light_pos: [light_pos.x, light_pos.y, light_pos.z, 1.0],
            camera_pos: cam_world,
            camera_space_matrix,
            reflection_params: [1.0, 1.0, 0.0, 0.0],
            viewport: [W as f32, H as f32, 1.0 / W as f32, 1.0 / H as f32],
            inv_view_proj,
            light_params: [0.0; 4],
            probe_position: [0.0; 4],
            probe_box_min: [0.0; 4],
            probe_box_max: [0.0; 4],
        }
    }
}

impl DrawBlockPayload {
    fn new(model: Mat4, diffuse: [f32; 4]) -> Self {
        let cols = compute_normal_matrix_cols_public(model);
        let mut normal_cols = [[0.0f32; 4]; 4];
        for c in 0..3 {
            normal_cols[c] = cols[c];
        }
        normal_cols[3][3] = 1.0;
        Self {
            model: model.to_cols_array_2d(),
            normal_cols,
            diffuse,
        }
    }
}

struct DrawSpec<'a> {
    vertices: &'a [Vertex8f32],
    indices: &'a [u32],
    instances: &'a [Mat4],
    model: Mat4,
    diffuse: [f32; 4],
    texture: Option<&'a ProtocolObject<dyn MTLTexture>>,
}

struct OffscreenMetalHarness {
    surface: MetalSurface,
    width: u32,
    height: u32,
    color_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    depth_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    shadow_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    shadow_array_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    default_white_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    default_normal_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    default_cubemap_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    default_local_shadow_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
    shadow_sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
}

impl OffscreenMetalHarness {
    fn new(width: u32, height: u32) -> Self {
        let mut surface = MetalSurface::new_detached(width, height).expect("new_detached");
        {
            let pipe = surface.pipeline_mut();
            let count = pipe.compile_all_msl_libraries().expect("compile MSL");
            assert_eq!(count, 6);
            let _ = pipe.depth_stencil_state().expect("depth stencil state");
        }
        let device = surface.pipeline().device().inner();

        let color_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::BGRA8Unorm,
                width as NSUInteger,
                height as NSUInteger,
                false,
            )
        };
        color_desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        color_desc.setStorageMode(MTLStorageMode::Shared);
        let color_tex = device
            .newTextureWithDescriptor(&color_desc)
            .expect("color_tex");

        let depth_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::Depth32Float,
                width as NSUInteger,
                height as NSUInteger,
                false,
            )
        };
        depth_desc.setUsage(MTLTextureUsage::RenderTarget);
        depth_desc.setStorageMode(MTLStorageMode::Private);
        let depth_tex = device
            .newTextureWithDescriptor(&depth_desc)
            .expect("depth_tex");

        let shadow_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::Depth32Float,
                16,
                16,
                false,
            )
        };
        shadow_desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        shadow_desc.setStorageMode(MTLStorageMode::Private);
        let shadow_tex = device
            .newTextureWithDescriptor(&shadow_desc)
            .expect("shadow_tex");

        let shadow_arr_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::Depth32Float,
                16,
                16,
                false,
            )
        };
        shadow_arr_desc.setTextureType(objc2_metal::MTLTextureType::Type2DArray);
        unsafe {
            shadow_arr_desc.setArrayLength(3);
        }
        shadow_arr_desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        shadow_arr_desc.setStorageMode(MTLStorageMode::Private);
        let shadow_array_tex = device
            .newTextureWithDescriptor(&shadow_arr_desc)
            .expect("shadow_array_tex");

        let sampler_desc = MTLSamplerDescriptor::new();
        sampler_desc.setMinFilter(MTLSamplerMinMagFilter::Linear);
        sampler_desc.setMagFilter(MTLSamplerMinMagFilter::Linear);
        sampler_desc.setSAddressMode(MTLSamplerAddressMode::Repeat);
        sampler_desc.setTAddressMode(MTLSamplerAddressMode::Repeat);
        let sampler = device
            .newSamplerStateWithDescriptor(&sampler_desc)
            .expect("sampler");

        let shadow_sampler_desc = MTLSamplerDescriptor::new();
        shadow_sampler_desc.setMinFilter(MTLSamplerMinMagFilter::Nearest);
        shadow_sampler_desc.setMagFilter(MTLSamplerMinMagFilter::Nearest);
        shadow_sampler_desc.setSAddressMode(MTLSamplerAddressMode::ClampToBorderColor);
        shadow_sampler_desc.setTAddressMode(MTLSamplerAddressMode::ClampToBorderColor);
        shadow_sampler_desc.setBorderColor(objc2_metal::MTLSamplerBorderColor::OpaqueWhite);
        let shadow_sampler = device
            .newSamplerStateWithDescriptor(&shadow_sampler_desc)
            .expect("shadow_sampler");

        let default_white_tex = Self::make_rgba8_texture(device, 1, 1, &[255, 255, 255, 255]);
        let default_normal_tex = Self::make_rgba8_texture(device, 1, 1, &[128, 128, 255, 255]);
        let cube_desc = unsafe {
            MTLTextureDescriptor::textureCubeDescriptorWithPixelFormat_size_mipmapped(
                MTLPixelFormat::RGBA8Unorm_sRGB,
                1,
                false,
            )
        };
        cube_desc.setUsage(MTLTextureUsage::ShaderRead);
        cube_desc.setStorageMode(MTLStorageMode::Shared);
        let default_cubemap_tex = device
            .newTextureWithDescriptor(&cube_desc)
            .expect("default_cubemap_tex");
        let ls_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::Depth32Float,
                1,
                1,
                false,
            )
        };
        ls_desc.setTextureType(objc2_metal::MTLTextureType::Type2DArray);
        unsafe {
            ls_desc.setArrayLength(1);
        }
        ls_desc.setUsage(MTLTextureUsage::ShaderRead);
        ls_desc.setStorageMode(MTLStorageMode::Private);
        let default_local_shadow_tex = device
            .newTextureWithDescriptor(&ls_desc)
            .expect("default_local_shadow_tex");

        Self {
            surface,
            width,
            height,
            color_tex,
            depth_tex,
            shadow_tex,
            shadow_array_tex,
            default_white_tex,
            default_normal_tex,
            default_cubemap_tex,
            default_local_shadow_tex,
            sampler,
            shadow_sampler,
        }
    }

    fn make_rgba8_texture(
        device: &ProtocolObject<dyn MTLDevice>,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Retained<ProtocolObject<dyn MTLTexture>> {
        assert_eq!(rgba.len(), (width * height * 4) as usize);
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RGBA8Unorm,
                width as NSUInteger,
                height as NSUInteger,
                false,
            )
        };
        desc.setUsage(MTLTextureUsage::ShaderRead);
        desc.setStorageMode(MTLStorageMode::Shared);
        let tex = device.newTextureWithDescriptor(&desc).expect("rgba8 tex");
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: width as NSUInteger,
                height: height as NSUInteger,
                depth: 1,
            },
        };
        unsafe {
            tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                region,
                0,
                0,
                std::ptr::NonNull::new(rgba.as_ptr() as *mut std::ffi::c_void).unwrap(),
                (width * 4) as NSUInteger,
                (width * height * 4) as NSUInteger,
            );
        }
        tex
    }

    fn upload_shared_bytes(&self, bytes: &[u8]) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        let len = bytes.len().max(1);
        let buf = self
            .surface
            .pipeline()
            .device()
            .inner()
            .newBufferWithLength_options(len as NSUInteger, MTLResourceOptions::StorageModeShared)
            .expect("shared buffer");
        if !bytes.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buf.contents().as_ptr().cast::<u8>(),
                    bytes.len(),
                );
            }
        }
        buf
    }

    /// Render `draws` using `quick3d_lit` and a `Depth32Float` attachment, then
    /// blit the color target back to CPU memory as RGBA8 `[r, g, b, a]` rows.
    fn render_and_readback(
        &mut self,
        uniforms: &FrameUniformsPayload,
        draws: &[DrawSpec<'_>],
        winding: MTLWinding,
        cull_mode: MTLCullMode,
    ) -> Vec<u8> {
        assert_eq!(std::mem::size_of::<FrameUniformsPayload>(), 448);
        let frame_ubo = self.upload_shared_bytes(bytemuck::bytes_of(uniforms));
        let dummy_light_list = self.upload_shared_bytes(&[0u8; 16]);
        let dummy_lights = self.upload_shared_bytes(&[0u8; 64]);
        let dummy_dir_lights = self.upload_shared_bytes(&[0u8; 144]);
        let dummy_gi_u = self.upload_shared_bytes(&[0u8; 64]);
        let dummy_gi_p = self.upload_shared_bytes(&[0u8; 144]);
        let dummy_decal_p = self.upload_shared_bytes(&[0u8; 16]);
        let dummy_decals = self.upload_shared_bytes(&[0u8; 192]);
        let dummy_local_shadows = self.upload_shared_bytes(&[0u8; 16 + 16 * 480]);
        let dummy_cascades = self.upload_shared_bytes(&[0u8; 208]);

        let mut prepared = Vec::with_capacity(draws.len());
        for d in draws {
            let owned_indices: Vec<u32> = if d.indices.is_empty() && !d.vertices.is_empty() {
                (0..d.vertices.len() as u32).collect()
            } else {
                Vec::new()
            };
            let idx_slice: &[u32] = if d.indices.is_empty() {
                &owned_indices
            } else {
                d.indices
            };
            let pbr_verts = generate_pbr_vertices(d.vertices, idx_slice);
            let vbuf = self.upload_shared_bytes(bytemuck::cast_slice(&pbr_verts));
            let ibuf = self.upload_shared_bytes(bytemuck::cast_slice(idx_slice));
            let inst_slice: &[Mat4] = if d.instances.is_empty() {
                &[Mat4::IDENTITY]
            } else {
                d.instances
            };
            let inst_buf = self.upload_shared_bytes(bytemuck::cast_slice(inst_slice));
            let block = DrawBlockPayload::new(d.model, d.diffuse);
            let block_buf = self.upload_shared_bytes(bytemuck::bytes_of(&block));
            let mat_u = MaterialUniformsPayload::default();
            let mat_buf = self.upload_shared_bytes(bytemuck::bytes_of(&mat_u));
            prepared.push((
                vbuf,
                ibuf,
                idx_slice.len(),
                inst_buf,
                inst_slice.len(),
                block_buf,
                mat_buf,
                d.texture,
            ));
        }

        let pipe = self.surface.pipeline_mut();
        let pso = pipe
            .build_lit_pipeline(MTLPixelFormat::BGRA8Unorm, 1)
            .expect("build_lit_pipeline");
        let depth_state = pipe
            .depth_stencil_state()
            .expect("depth_stencil_state")
            .clone();

        let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
        let color_att = MTLRenderPassColorAttachmentDescriptor::new();
        color_att.setTexture(Some(&self.color_tex));
        color_att.setLoadAction(MTLLoadAction::Clear);
        color_att.setStoreAction(MTLStoreAction::Store);
        color_att.setClearColor(objc2_metal::MTLClearColor {
            red: CLEAR_RGBA[0],
            green: CLEAR_RGBA[1],
            blue: CLEAR_RGBA[2],
            alpha: CLEAR_RGBA[3],
        });
        unsafe {
            rpd.colorAttachments()
                .setObject_atIndexedSubscript(Some(&color_att), 0);
        }
        let depth_att = rpd.depthAttachment();
        depth_att.setTexture(Some(&self.depth_tex));
        depth_att.setLoadAction(MTLLoadAction::Clear);
        depth_att.setStoreAction(MTLStoreAction::DontCare);
        depth_att.setClearDepth(1.0);

        let cmd = pipe.command_queue().commandBuffer().expect("commandBuffer");
        let encoder = cmd
            .renderCommandEncoderWithDescriptor(&rpd)
            .expect("renderCommandEncoder");
        unsafe {
            encoder.setFrontFacingWinding(winding);
            encoder.setCullMode(cull_mode);
            encoder.setDepthStencilState(Some(&depth_state));
            encoder.setRenderPipelineState(&pso);
            encoder.setVertexBuffer_offset_atIndex(Some(&frame_ubo), 0, 3);
            encoder.setFragmentBuffer_offset_atIndex(Some(&frame_ubo), 0, 3);
            encoder.setFragmentSamplerState_atIndex(Some(&self.sampler), 0);
            encoder.setFragmentSamplerState_atIndex(Some(&self.shadow_sampler), 1);
            encoder.setFragmentSamplerState_atIndex(Some(&self.sampler), 2);
            encoder.setFragmentBuffer_offset_atIndex(Some(&dummy_light_list), 0, 6);
            encoder.setFragmentBuffer_offset_atIndex(Some(&dummy_lights), 0, 7);
            encoder.setFragmentBuffer_offset_atIndex(Some(&dummy_dir_lights), 0, 8);
            encoder.setFragmentBuffer_offset_atIndex(Some(&dummy_gi_u), 0, 9);
            encoder.setFragmentBuffer_offset_atIndex(Some(&dummy_gi_p), 0, 10);
            encoder.setFragmentBuffer_offset_atIndex(Some(&dummy_decal_p), 0, 11);
            encoder.setFragmentBuffer_offset_atIndex(Some(&dummy_decals), 0, 12);
            encoder.setFragmentBuffer_offset_atIndex(Some(&dummy_local_shadows), 0, 13);
            encoder.setFragmentBuffer_offset_atIndex(Some(&dummy_cascades), 0, 14);
            encoder.setFragmentTexture_atIndex(Some(&self.default_local_shadow_tex), 11);
            encoder.setFragmentTexture_atIndex(Some(&self.shadow_array_tex), 1);
            encoder.setFragmentTexture_atIndex(Some(&self.default_cubemap_tex), 5);
            encoder.setFragmentTexture_atIndex(Some(&self.default_white_tex), 6);
            encoder.setFragmentTexture_atIndex(Some(&self.shadow_tex), 7);
            for (vbuf, ibuf, index_count, inst_buf, inst_count, block_buf, mat_buf, tex_opt) in
                &prepared
            {
                if *index_count == 0 {
                    continue;
                }
                let tex = tex_opt.unwrap_or(&self.default_white_tex);
                encoder.setVertexBuffer_offset_atIndex(Some(vbuf), 0, 0);
                encoder.setVertexBuffer_offset_atIndex(Some(inst_buf), 0, 1);
                encoder.setVertexBuffer_offset_atIndex(Some(block_buf), 0, 4);
                encoder.setFragmentBuffer_offset_atIndex(Some(block_buf), 0, 4);
                encoder.setFragmentBuffer_offset_atIndex(Some(mat_buf), 0, 5);
                encoder.setFragmentTexture_atIndex(Some(tex), 0);
                encoder.setFragmentTexture_atIndex(Some(&self.default_normal_tex), 2);
                encoder.setFragmentTexture_atIndex(Some(&self.default_white_tex), 3);
                encoder.setFragmentTexture_atIndex(Some(&self.default_white_tex), 4);
                encoder.setFragmentTexture_atIndex(Some(&self.default_white_tex), 8);
                encoder.setFragmentTexture_atIndex(Some(&self.default_white_tex), 9);
                encoder.setFragmentTexture_atIndex(Some(&self.default_normal_tex), 10);
                encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount(
                    MTLPrimitiveType::Triangle,
                    *index_count as NSUInteger,
                    MTLIndexType::UInt32,
                    ibuf,
                    0,
                    *inst_count as NSUInteger,
                );
            }
            encoder.endEncoding();
        }

        let byte_count = (self.width * self.height * 4) as usize;
        let readback = pipe
            .create_shared_buffer(byte_count)
            .expect("readback buffer");
        unsafe {
            let blit = cmd.blitCommandEncoder().expect("blit encoder");
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &self.color_tex,
                0,
                0,
                MTLOrigin { x: 0, y: 0, z: 0 },
                MTLSize {
                    width: self.width as NSUInteger,
                    height: self.height as NSUInteger,
                    depth: 1,
                },
                &readback,
                0,
                (self.width * 4) as NSUInteger,
                byte_count as NSUInteger,
            );
            blit.endEncoding();
        }

        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        let bgra = unsafe {
            std::slice::from_raw_parts(readback.contents().as_ptr().cast::<u8>(), byte_count)
        };
        let mut rgba = Vec::with_capacity(byte_count);
        for px in bgra.chunks_exact(4) {
            rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
        }
        rgba
    }
}

fn pixel(rgba: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * w + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

fn quad_xy(min_x: f32, max_x: f32, min_y: f32, max_y: f32, z: f32) -> ([Vertex8f32; 4], [u32; 6]) {
    let n = [0.0, 0.0, 1.0];
    let verts = [
        Vertex8f32 {
            position: [min_x, min_y, z],
            normal: n,
            texcoord: [0.0, 0.0],
        },
        Vertex8f32 {
            position: [max_x, min_y, z],
            normal: n,
            texcoord: [1.0, 0.0],
        },
        Vertex8f32 {
            position: [max_x, max_y, z],
            normal: n,
            texcoord: [1.0, 1.0],
        },
        Vertex8f32 {
            position: [min_x, max_y, z],
            normal: n,
            texcoord: [0.0, 1.0],
        },
    ];
    (verts, [0, 1, 2, 0, 2, 3])
}

#[test]
fn depth_attachment_occludes_far_mesh_in_both_draw_orders() {
    let mut harness = OffscreenMetalHarness::new(W, H);
    let camera = Camera::look_at(W as f32, H as f32, Vec3::ZERO, Vec3::new(0.0, 0.0, -5.0));
    let uniforms = FrameUniformsPayload::from_camera(&camera, Vec3::new(0.0, 5.0, 20.0));

    let (near_v, near_i) = quad_xy(-0.6, 0.6, -0.2, 0.9, -3.0);
    let (far_v, far_i) = quad_xy(-1.8, 1.8, -1.8, 1.8, -6.0);

    let near_draw = DrawSpec {
        vertices: &near_v,
        indices: &near_i,
        instances: &[],
        model: Mat4::IDENTITY,
        diffuse: [1.0, 0.0, 0.0, 0.0],
        texture: None,
    };
    let far_draw = DrawSpec {
        vertices: &far_v,
        indices: &far_i,
        instances: &[],
        model: Mat4::IDENTITY,
        diffuse: [0.0, 1.0, 0.0, 0.0],
        texture: None,
    };

    // Draw near-then-far AND far-then-near: Depth32Float + Less compare must
    // yield identical occlusion regardless of submission order.
    let near_first = harness.render_and_readback(
        &uniforms,
        &[DrawSpec { ..near_draw }, DrawSpec { ..far_draw }],
        MTLWinding::CounterClockwise,
        MTLCullMode::None,
    );
    let far_first = harness.render_and_readback(
        &uniforms,
        &[DrawSpec { ..far_draw }, DrawSpec { ..near_draw }],
        MTLWinding::CounterClockwise,
        MTLCullMode::None,
    );

    assert_eq!(
        near_first, far_first,
        "depth attachment must make opaque occlusion invariant to draw order"
    );
    assert_eq!(pixel(&near_first, W, 1, 1), CLEAR_BYTES);

    // Center-upper pixel hits the near red quad (occluding the wider green quad).
    let overlap = pixel(&near_first, W, 32, 26);
    assert!(
        overlap[0] > 140 && overlap[1] < 20 && overlap[2] < 20,
        "expected near red quad in overlap, got {overlap:?}"
    );
    // Lower pixel hits only the far green quad.
    let lower = pixel(&near_first, W, 32, 50);
    assert!(
        lower[1] > 140 && lower[0] < 20 && lower[2] < 20,
        "expected far green quad below near quad, got {lower:?}"
    );
}

#[test]
fn y_up_clip_orientation_and_z_depth_bounds_match_vulkan_projection() {
    let mut harness = OffscreenMetalHarness::new(W, H);
    let camera = Camera::look_at(W as f32, H as f32, Vec3::ZERO, Vec3::new(0.0, 0.0, -5.0));
    let uniforms = FrameUniformsPayload::from_camera(&camera, Vec3::new(0.0, 5.0, 20.0));

    let (top_v, top_i) = quad_xy(-0.8, 0.8, 0.4, 1.3, -4.0);
    let (bot_v, bot_i) = quad_xy(-0.8, 0.8, -1.3, -0.4, -4.0);
    let (behind_v, behind_i) = quad_xy(-1.5, 1.5, -1.5, 1.5, 2.0);

    let px = harness.render_and_readback(
        &uniforms,
        &[
            DrawSpec {
                vertices: &top_v,
                indices: &top_i,
                instances: &[],
                model: Mat4::IDENTITY,
                diffuse: [0.0, 1.0, 0.0, 0.0],
                texture: None,
            },
            DrawSpec {
                vertices: &bot_v,
                indices: &bot_i,
                instances: &[],
                model: Mat4::IDENTITY,
                diffuse: [1.0, 0.0, 0.0, 0.0],
                texture: None,
            },
            DrawSpec {
                vertices: &behind_v,
                indices: &behind_i,
                instances: &[],
                model: Mat4::IDENTITY,
                diffuse: [1.0, 1.0, 1.0, 0.0],
                texture: None,
            },
        ],
        MTLWinding::CounterClockwise,
        MTLCullMode::None,
    );

    // +Y world quad renders in top half (row 14); -Y world quad renders in bottom half (row 49).
    let top_px = pixel(&px, W, 32, 14);
    assert!(
        top_px[1] > 140 && top_px[0] < 20 && top_px[2] < 20,
        "+Y quad should render in top half, got {top_px:?}"
    );
    let bot_px = pixel(&px, W, 32, 49);
    assert!(
        bot_px[0] > 140 && bot_px[1] < 20 && bot_px[2] < 20,
        "-Y quad should render in bottom half, got {bot_px:?}"
    );
    // Center gap between [-0.4, 0.4] stays clear (behind-camera z=+2 quad is clipped).
    assert_eq!(
        pixel(&px, W, 32, 32),
        CLEAR_BYTES,
        "behind-camera quad must be clipped by Metal [0,1] Z bounds"
    );
}

#[test]
fn texture_sampling_uv_flip_and_diffuse_fallback_match_vulkan() {
    let mut harness = OffscreenMetalHarness::new(W, H);
    let camera = Camera::look_at(W as f32, H as f32, Vec3::ZERO, Vec3::new(0.0, 0.0, -4.0));
    let uniforms = FrameUniformsPayload::from_camera(&camera, Vec3::new(0.0, 0.0, 50.0));

    // 2x2 RGBA8 texture: row 0 = [Red, Green], row 1 = [Blue, Yellow].
    let quadrant_rgba: Vec<u8> = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255,
    ]
    .to_vec();

    // Verify public MetalCommandPipeline texture roundtrip & slot validation.
    {
        let pipe = harness.surface.pipeline_mut();
        let readback = pipe
            .roundtrip_rgba(2, 2, &quadrant_rgba)
            .expect("roundtrip_rgba");
        assert_eq!(readback, quadrant_rgba);
        pipe.upload_texture_slot(1, &quadrant_rgba, 2, 2)
            .expect("upload_texture_slot");
        assert!(pipe.upload_texture_slot(2, &[0u8; 3], 2, 2).is_err());
        pipe.remove_texture_slot(1);
    }

    let device = harness.surface.pipeline().device().inner();
    let tex = OffscreenMetalHarness::make_rgba8_texture(device, 2, 2, &quadrant_rgba);
    let (verts, indices) = quad_xy(-1.5, 1.5, -1.5, 1.5, -4.0);

    // 1) hasCustomTexture = 1.0: sample quadrant texture with Vulkan-matching (u, 1 - v) flip.
    let textured = harness.render_and_readback(
        &uniforms,
        &[DrawSpec {
            vertices: &verts,
            indices: &indices,
            instances: &[],
            model: Mat4::IDENTITY,
            diffuse: [1.0, 1.0, 1.0, 1.0],
            texture: Some(&tex),
        }],
        MTLWinding::CounterClockwise,
        MTLCullMode::None,
    );
    let tl = pixel(&textured, W, 17, 17);
    let tr = pixel(&textured, W, 46, 17);
    let bl = pixel(&textured, W, 17, 46);
    let br = pixel(&textured, W, 46, 46);
    assert!(
        tl[0] > 180 && tl[1] < 20 && tl[2] < 20,
        "top-left expected red, got {tl:?}"
    );
    assert!(
        tr[1] > 180 && tr[0] < 20 && tr[2] < 20,
        "top-right expected green, got {tr:?}"
    );
    assert!(
        bl[2] > 180 && bl[0] < 20 && bl[1] < 20,
        "bottom-left expected blue, got {bl:?}"
    );
    assert!(
        br[0] > 180 && br[1] > 180 && br[2] < 20,
        "bottom-right expected yellow, got {br:?}"
    );

    // 2) hasCustomTexture = 0.0: bound texture must be ignored in favor of draw.diffuse.rgb.
    let flat_cyan = harness.render_and_readback(
        &uniforms,
        &[DrawSpec {
            vertices: &verts,
            indices: &indices,
            instances: &[],
            model: Mat4::IDENTITY,
            diffuse: [0.0, 0.9, 0.9, 0.0],
            texture: Some(&tex),
        }],
        MTLWinding::CounterClockwise,
        MTLCullMode::None,
    );
    let center = pixel(&flat_cyan, W, 32, 32);
    assert!(
        center[0] < 20 && center[1] > 160 && center[2] > 160,
        "hasCustomTexture=0 must render diffuse.rgb cyan, got {center:?}"
    );

    // 3) Zero diffuse + no texture falls back to neutral (0.75, 0.75, 0.75) like vulkan.frag.
    let fallback_gray = harness.render_and_readback(
        &uniforms,
        &[DrawSpec {
            vertices: &verts,
            indices: &indices,
            instances: &[],
            model: Mat4::IDENTITY,
            diffuse: [0.0, 0.0, 0.0, 0.0],
            texture: None,
        }],
        MTLWinding::CounterClockwise,
        MTLCullMode::None,
    );
    let gray = pixel(&fallback_gray, W, 32, 32);
    assert!(
        gray[0] > 140 && gray[1] > 140 && gray[2] > 140 && gray[0].abs_diff(gray[2]) < 20,
        "expected neutral gray fallback, got {gray:?}"
    );
}

#[test]
fn vertex_stride_32_and_non_indexed_mesh_upload_render_cleanly() {
    assert_eq!(std::mem::size_of::<Vertex8f32>(), 32);
    assert_eq!(std::mem::align_of::<Vertex8f32>(), 4);

    let mut harness = OffscreenMetalHarness::new(W, H);
    let camera = Camera::look_at(W as f32, H as f32, Vec3::ZERO, Vec3::new(0.0, 0.0, -4.0));
    let uniforms = FrameUniformsPayload::from_camera(&camera, Vec3::new(0.0, 0.0, 50.0));

    // Non-indexed diamond (2 triangles = 6 sequential Vertex8f32 entries).
    let n = [0.0, 0.0, 1.0];
    let verts = [
        Vertex8f32 {
            position: [-0.8, 0.0, -4.0],
            normal: n,
            texcoord: [0.0, 0.5],
        },
        Vertex8f32 {
            position: [0.8, 0.0, -4.0],
            normal: n,
            texcoord: [1.0, 0.5],
        },
        Vertex8f32 {
            position: [0.0, 0.8, -4.0],
            normal: n,
            texcoord: [0.5, 1.0],
        },
        Vertex8f32 {
            position: [-0.8, 0.0, -4.0],
            normal: n,
            texcoord: [0.0, 0.5],
        },
        Vertex8f32 {
            position: [0.0, -0.8, -4.0],
            normal: n,
            texcoord: [0.5, 0.0],
        },
        Vertex8f32 {
            position: [0.8, 0.0, -4.0],
            normal: n,
            texcoord: [1.0, 0.5],
        },
    ];

    {
        let pipe = harness.surface.pipeline_mut();
        let tris = pipe
            .upsert_mesh(0, &verts, &[])
            .expect("non-indexed upsert");
        assert_eq!(tris, 2);
        let slot = pipe.mesh_slot(0).expect("mesh_slot");
        assert_eq!(slot.vertex_bytes, 6 * std::mem::size_of::<VertexPbr>());
        assert_eq!(slot.index_count, 6);
    }

    let px = harness.render_and_readback(
        &uniforms,
        &[DrawSpec {
            vertices: &verts,
            indices: &[],
            instances: &[],
            model: Mat4::IDENTITY,
            diffuse: [0.9, 0.5, 0.1, 0.0],
            texture: None,
        }],
        MTLWinding::CounterClockwise,
        MTLCullMode::None,
    );

    let center = pixel(&px, W, 32, 32);
    assert!(
        center[0] > 150 && center[1] > 70 && center[2] < 40,
        "non-indexed diamond center should be orange, got {center:?}"
    );
    assert_eq!(pixel(&px, W, 2, 2), CLEAR_BYTES);
    assert_eq!(pixel(&px, W, 61, 61), CLEAR_BYTES);
}

#[test]
fn winding_and_cull_mode_match_vulkan_no_cull_with_ccw_front_face() {
    let mut harness = OffscreenMetalHarness::new(W, H);
    let camera = Camera::look_at(W as f32, H as f32, Vec3::ZERO, Vec3::new(0.0, 0.0, -4.0));
    let uniforms = FrameUniformsPayload::from_camera(&camera, Vec3::new(0.0, 0.0, 50.0));

    let n = [0.0, 0.0, 1.0];
    // Left triangle: CCW in camera view.
    let ccw_verts = [
        Vertex8f32 {
            position: [-1.4, -0.5, -4.0],
            normal: n,
            texcoord: [0.0, 0.0],
        },
        Vertex8f32 {
            position: [-0.3, -0.5, -4.0],
            normal: n,
            texcoord: [1.0, 0.0],
        },
        Vertex8f32 {
            position: [-0.85, 0.6, -4.0],
            normal: n,
            texcoord: [0.5, 1.0],
        },
    ];
    // Right triangle: CW (reversed) in camera view.
    let cw_verts = [
        Vertex8f32 {
            position: [0.3, -0.5, -4.0],
            normal: n,
            texcoord: [0.0, 0.0],
        },
        Vertex8f32 {
            position: [0.85, 0.6, -4.0],
            normal: n,
            texcoord: [0.5, 1.0],
        },
        Vertex8f32 {
            position: [1.4, -0.5, -4.0],
            normal: n,
            texcoord: [1.0, 0.0],
        },
    ];

    let draws = [
        DrawSpec {
            vertices: &ccw_verts,
            indices: &[0, 1, 2],
            instances: &[],
            model: Mat4::IDENTITY,
            diffuse: [0.0, 1.0, 0.0, 0.0],
            texture: None,
        },
        DrawSpec {
            vertices: &cw_verts,
            indices: &[0, 1, 2],
            instances: &[],
            model: Mat4::IDENTITY,
            diffuse: [1.0, 0.0, 0.0, 0.0],
            texture: None,
        },
    ];

    // Both VulkanState and MetalCommandPipeline set FrontFace=CCW, CullMode=None.
    // Both CCW and CW triangles must rasterize.
    let no_cull = harness.render_and_readback(
        &uniforms,
        &draws,
        MTLWinding::CounterClockwise,
        MTLCullMode::None,
    );
    let left_no_cull = pixel(&no_cull, W, 16, 36);
    let right_no_cull = pixel(&no_cull, W, 48, 36);
    assert!(
        left_no_cull[1] > 140 && left_no_cull[0] < 20,
        "CCW left triangle should render with CullMode::None, got {left_no_cull:?}"
    );
    assert!(
        right_no_cull[0] > 140 && right_no_cull[1] < 20,
        "CW right triangle should render with CullMode::None (Vulkan parity), got {right_no_cull:?}"
    );

    // With CullMode::Back + Winding::CounterClockwise, CW is culled while CCW stays visible,
    // proving CCW front-face matches right-handed Camera + Y-up Metal NDC.
    let back_cull = harness.render_and_readback(
        &uniforms,
        &draws,
        MTLWinding::CounterClockwise,
        MTLCullMode::Back,
    );
    let left_back = pixel(&back_cull, W, 16, 36);
    let right_back = pixel(&back_cull, W, 48, 36);
    assert!(
        left_back[1] > 140 && left_back[0] < 20,
        "CCW left triangle should survive CullMode::Back, got {left_back:?}"
    );
    assert_eq!(
        right_back, CLEAR_BYTES,
        "CW right triangle should be culled by CullMode::Back with CCW front-face"
    );
}

#[test]
fn instancing_and_surface_extent_resize_behave_consistently() {
    let mut harness = OffscreenMetalHarness::new(W, H);
    harness.surface.set_surface_extent(128, 96);
    assert_eq!(harness.surface.surface_extent(), (128, 96));
    harness.surface.set_surface_extent(0, 96);
    assert_eq!(harness.surface.surface_extent(), (128, 96));

    let camera = Camera::look_at(W as f32, H as f32, Vec3::ZERO, Vec3::new(0.0, 0.0, -5.0));
    let uniforms = FrameUniformsPayload::from_camera(&camera, Vec3::new(0.0, 0.0, 50.0));
    let (verts, indices) = quad_xy(-0.4, 0.4, -0.4, 0.4, -5.0);
    let instances = [
        Mat4::from_translation(Vec3::new(-1.2, 0.0, 0.0)),
        Mat4::from_translation(Vec3::new(1.2, 0.0, 0.0)),
    ];

    {
        let pipe = harness.surface.pipeline_mut();
        pipe.upsert_mesh(0, &verts, &indices).unwrap();
        pipe.set_instances(0, &instances).unwrap();
        assert_eq!(pipe.instance_count(0), 2);
        pipe.set_instances(0, &[]).unwrap();
        assert_eq!(pipe.instance_count(0), 1);
    }

    let px = harness.render_and_readback(
        &uniforms,
        &[DrawSpec {
            vertices: &verts,
            indices: &indices,
            instances: &instances,
            model: Mat4::IDENTITY,
            diffuse: [0.2, 0.8, 1.0, 0.0],
            texture: None,
        }],
        MTLWinding::CounterClockwise,
        MTLCullMode::None,
    );

    let left = pixel(&px, W, 16, 32);
    let center = pixel(&px, W, 32, 32);
    let right = pixel(&px, W, 48, 32);
    assert!(
        left[2] > 150 && left[1] > 120,
        "left instance missing: {left:?}"
    );
    assert_eq!(
        center, CLEAR_BYTES,
        "origin gap between instances should stay clear"
    );
    assert!(
        right[2] > 150 && right[1] > 120,
        "right instance missing: {right:?}"
    );
}

#[test]
fn test_bin_gz_scene_uploads_and_renders_offscreen_under_debug_layer() {
    let scene = Scene::from_compressed_binary_file("test.bin.gz".to_string())
        .expect("load tracked test.bin.gz");
    assert!(!scene.meshes.is_empty());

    let graph = SceneGraph::from_scene(&scene);
    let bounds = graph.compute_scene_bounds();
    let eye = bounds.center + Vec3::new(0.0, bounds.radius * 0.16, bounds.radius * 1.05);
    let target = bounds.center + Vec3::new(0.0, -bounds.radius * 0.03, 0.0);
    let camera = Camera::look_at(W as f32, H as f32, eye, target);
    let uniforms = FrameUniformsPayload::from_camera(&camera, Vec3::new(30.0, 60.0, 20.0));

    let mut harness = OffscreenMetalHarness::new(W, H);
    {
        let pipe = harness.surface.pipeline_mut();
        for (i, mesh) in scene.meshes.iter().enumerate() {
            pipe.upsert_mesh(i, &mesh.vertices, &mesh.indices)
                .expect("upsert scene mesh");
        }
        assert_eq!(pipe.mesh_slot_count(), scene.meshes.len());
    }

    let draws: Vec<DrawSpec<'_>> = scene
        .meshes
        .iter()
        .map(|m| {
            let diffuse = scene
                .materials
                .get(m.material_index)
                .map(|mat| [mat.diffuse[0], mat.diffuse[1], mat.diffuse[2], 0.0])
                .unwrap_or([0.8, 0.8, 0.8, 0.0]);
            DrawSpec {
                vertices: &m.vertices,
                indices: &m.indices,
                instances: &[],
                model: *m.matrix.borrow(),
                diffuse,
                texture: None,
            }
        })
        .collect();

    let px = harness.render_and_readback(
        &uniforms,
        &draws,
        MTLWinding::CounterClockwise,
        MTLCullMode::None,
    );

    let non_clear_pixels = px
        .chunks_exact(4)
        .filter(|c| [c[0], c[1], c[2], c[3]] != CLEAR_BYTES)
        .count();
    assert!(
        non_clear_pixels > 50,
        "expected test.bin.gz to rasterize >50 pixels on Metal, got {non_clear_pixels}"
    );
}

#[test]
fn pbr_shadow_overlay_pipelines_and_canvas_constructor_parity() {
    assert_eq!(std::mem::size_of::<VertexPbr>(), 48);
    assert_eq!(std::mem::size_of::<MaterialUniformsPayload>(), 144);
    assert_eq!(std::mem::size_of::<OverlayVertex>(), 28);

    let mut harness = OffscreenMetalHarness::new(W, H);
    let pipe = harness.surface.pipeline_mut();

    // Directional shadow depth PSO compiles against Depth32Float.
    let _shadow_pso = pipe.build_shadow_pipeline().expect("build_shadow_pipeline");
    // Editor overlay PSO compiles against interleaved OverlayVertex (28B).
    let _overlay_pso = pipe
        .build_overlay_pipeline(MTLPixelFormat::BGRA8Unorm, true)
        .expect("build_overlay_pipeline");

    // Non-color PBR maps upload with linear pixel format without error.
    let neutral_normal = [128u8, 128, 255, 255];
    pipe.upload_texture_slot_with_color_space(10, &neutral_normal, 1, 1, TextureColorSpace::Linear)
        .expect("linear normal upload");
    pipe.upload_texture_slot_with_color_space(
        11,
        &[255u8, 128, 64, 255],
        1,
        1,
        TextureColorSpace::Srgb,
    )
    .expect("srgb albedo upload");

    // Verify OverlayBatch wires cleanly onto MetalSurface.
    let mut batch = OverlayBatch::new();
    batch.add_grid(2, 1.0, [0.5, 0.5, 0.5, 1.0]);
    batch.add_axis_gizmo(Vec3::ZERO, 1.0);
    assert!(!batch.is_empty());

    // Verify direct Renderer::from_metal_canvas_handle rejects zero-extent cleanly.
    let empty_scene = Scene {
        materials: Vec::new(),
        meshes: Vec::new(),
        images: Vec::new(),
    };
    let bad = Renderer::from_metal_canvas_handle(
        quick3d::MetalCanvasHandle {
            device: std::ptr::null(),
            layer: std::ptr::null_mut(),
            extent: (0, 0),
        },
        empty_scene,
    );
    assert!(bad.is_err());
}

#[test]
fn metal_headless_capture_api_and_shadow_double_sided_parity() {
    use quick3d::capture::{CaptureOptions, HeadlessAdapter, HeadlessConfig, ReadbackFormat, SettlePolicy};
    use quick3d::common::{Material, Mesh};
    use quick3d::shader::Shader;
    use std::cell::RefCell;

    let (w, h) = (160u32, 120u32);
    // Floor + thin single-sided canopy quad whose front normal faces DOWN (so a
    // backface-culling shadow pass would drop its shadow — GH #55).
    let floor_verts = vec![
        Vertex8f32 { position: [-4.0, 0.0, 4.0], normal: [0.0, 1.0, 0.0], texcoord: [0.0, 0.0] },
        Vertex8f32 { position: [4.0, 0.0, 4.0], normal: [0.0, 1.0, 0.0], texcoord: [1.0, 0.0] },
        Vertex8f32 { position: [4.0, 0.0, -4.0], normal: [0.0, 1.0, 0.0], texcoord: [1.0, 1.0] },
        Vertex8f32 { position: [-4.0, 0.0, -4.0], normal: [0.0, 1.0, 0.0], texcoord: [0.0, 1.0] },
    ];
    let canopy_verts = vec![
        Vertex8f32 { position: [-1.2, 1.8, 1.2], normal: [0.0, -1.0, 0.0], texcoord: [0.0, 0.0] },
        Vertex8f32 { position: [-1.2, 1.8, -1.2], normal: [0.0, -1.0, 0.0], texcoord: [0.0, 1.0] },
        Vertex8f32 { position: [1.2, 1.8, -1.2], normal: [0.0, -1.0, 0.0], texcoord: [1.0, 1.0] },
        Vertex8f32 { position: [1.2, 1.8, 1.2], normal: [0.0, -1.0, 0.0], texcoord: [1.0, 0.0] },
    ];
    let scene = Scene {
        materials: vec![Material::new("Sand", [0.85, 0.78, 0.62], "")],
        meshes: vec![
            Mesh {
                name: "Floor".to_owned(),
                vertices: floor_verts,
                indices: vec![0, 1, 2, 0, 2, 3],
                lods: Vec::new(),
                material_index: 0,
                radius: 6.0,
                center: [0.0, 0.0, 0.0],
                matrix: RefCell::new(Mat4::IDENTITY),
            },
            Mesh {
                name: "Canopy".to_owned(),
                vertices: canopy_verts,
                indices: vec![0, 1, 2, 0, 2, 3],
                lods: Vec::new(),
                material_index: 0,
                radius: 2.0,
                center: [0.0, 1.8, 0.0],
                matrix: RefCell::new(Mat4::IDENTITY),
            },
        ],
        images: Vec::new(),
    };
    let cfg = HeadlessConfig {
        adapter: HeadlessAdapter::Auto,
        msaa_samples: 1,
        validation: false,
        readback_format: ReadbackFormat::Rgba8Srgb,
        fixed_dt: Some(1.0 / 60.0),
    };
    let renderer = Renderer::new_headless_with_config(w, h, scene, cfg).expect("metal headless");
    assert_eq!(renderer.backend_name(), "metal");
    let shader = Shader::default_vulkan().expect("shader");
    let cam = Camera::look_at(w as f32, h as f32, Vec3::new(0.0, 1.2, 6.2), Vec3::new(0.0, 0.4, 0.0));
    let opts = CaptureOptions {
        settle: SettlePolicy::deterministic(2, 1.0 / 60.0),
        readback_format: ReadbackFormat::Rgba8Srgb,
    };

    renderer.set_shadows_enabled(true);
    let (with_shadow, stats_on, _) = renderer.capture_frame(&shader, &cam, &opts).expect("shadow on");
    assert!(stats_on.hdr_target);

    renderer.set_shadows_enabled(false);
    let (no_shadow, _, _) = renderer.capture_frame(&shader, &cam, &opts).expect("shadow off");

    let diff_px = with_shadow
        .rgba
        .chunks_exact(4)
        .zip(no_shadow.rgba.chunks_exact(4))
        .filter(|(a, b)| a[0].abs_diff(b[0]).max(a[1].abs_diff(b[1])).max(a[2].abs_diff(b[2])) > 12)
        .count();
    assert!(
        diff_px > 200,
        "thin single-sided canopy must cast a shadow on Metal (GH #55); diff_px={diff_px}"
    );
}
