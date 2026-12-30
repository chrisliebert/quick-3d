// Copyright (C) 2016-2026 Chris Liebert
// Metal HDR render targets, SSR scene history, weighted-blended OIT targets,
// 5-mip bloom + 16-sample view-space SSAO compute post-processing chain
// (fog, exposure/tonemap, DoF, motion blur, 3D LUT, FXAA), particle billboards,
// and linear-to-target fullscreen blit + persistent headless readback (GH #48 Phase 5).

#![cfg(target_os = "macos")]

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLCommandBuffer,
    MTLCommandEncoder, MTLCompareFunction, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice, MTLLibrary, MTLLoadAction,
    MTLOrigin, MTLPixelFormat, MTLPrimitiveType, MTLRegion, MTLRenderCommandEncoder,
    MTLRenderPassColorAttachmentDescriptor, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLResourceOptions, MTLSize, MTLStorageMode, MTLStoreAction,
    MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};

use crate::camera::Camera;
use crate::capture::ReadbackFormat;
use crate::particles::GpuParticle;
use crate::renderer::{
    bloom_mip_chain, gaussian_kernel_5_weights, ssao_hemisphere_kernel, BloomConfig,
    DepthOfFieldConfig, FogConfig, FxaaConfig, LutConfig, MotionBlurConfig, RendererError,
    SsaoConfig, TonemapMode, BLOOM_MIP_LEVELS, SSAO_KERNEL_SIZE,
};

use super::{ns_error_description, NSUInteger, RetainedMetalDevice};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BloomParamsGpu {
    params: [f32; 4], // x = threshold, y = knee, z = applyThreshold, w = blurDirX
    weights0: [f32; 4],
    weights1: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SsaoUniformsGpu {
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    params: [f32; 4],
    kernel: [[f32; 4]; SSAO_KERNEL_SIZE],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FogUniformsGpu {
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir_and_active: [f32; 4],
    color_and_density: [f32; 4],
    height_and_start: [f32; 4],
    height_base_and_aerial: [f32; 4],
    horizon_color: [f32; 4],
    sun_color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PostCompositeParamsGpu {
    // x = bloomIntensity, y = activeBloomMips, z = ssaoActive, w = tonemapActive
    params: [f32; 4],
    // x = exposure, y = tonemapMode, z = fogActive, w = oitActive
    tonemap_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DofParamsGpu {
    params0: [f32; 4],
    params1: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MotionBlurUniformsGpu {
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LutParamsGpu {
    params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FxaaParamsGpu {
    params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ParticleViewUniformsGpu {
    view_proj: [[f32; 4]; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
}

pub(super) struct MetalPostInputs<'a> {
    pub width: u32,
    pub height: u32,
    pub camera: &'a Camera,
    pub camera_pos: [f32; 4],
    pub sun_dir: Vec3,
    pub proj_clip: Mat4,
    pub inv_proj_clip: Mat4,
    pub view_proj: Mat4,
    pub inv_view_proj: Mat4,
    pub tonemapping_enabled: bool,
    pub tonemap_mode: TonemapMode,
    pub exposure: f32,
    pub bloom_config: BloomConfig,
    pub ssao_config: SsaoConfig,
    pub fog_config: FogConfig,
    pub fxaa_config: FxaaConfig,
    pub lut_config: LutConfig,
    pub dof_config: DepthOfFieldConfig,
    pub motion_blur_config: MotionBlurConfig,
    pub bloom_enabled: bool,
    pub ssao_enabled: bool,
    pub oit_active: bool,
    pub dof_enabled: bool,
    pub motion_blur_enabled: bool,
    pub lut_enabled: bool,
    pub fxaa_enabled: bool,
}

/// Owns Metal HDR intermediate targets, SSR history textures, OIT buffers,
/// 5-mip bloom, view-space SSAO, compute post pipelines, particle billboard
/// pipelines, fullscreen blit PSOs, and persistent headless readback staging.
pub(super) struct MetalPostPipeline {
    extent: (u32, u32),
    sample_count: u64,

    // HDR lit targets
    hdr_msaa_color: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    hdr_color: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    hdr_msaa_depth: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    resolved_depth: Option<Retained<ProtocolObject<dyn MTLTexture>>>,

    // Previous-frame scene history for SSR (written before overlays).
    history_color: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    history_depth: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    pub reflections_history_valid: bool,

    // Weighted-blended OIT accumulation + revealage targets
    oit_accum: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    oit_reveal: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    oit_pso: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    oit_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,

    // Post-processing targets
    post_out: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    post_scratch: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    ssao_tex: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    bloom_mips: Vec<Retained<ProtocolObject<dyn MTLTexture>>>,
    bloom_temp: Vec<Retained<ProtocolObject<dyn MTLTexture>>>,

    // Optional 3D color-grading LUT
    lut_tex: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    lut_size: u32,

    // Temporal state for camera motion blur
    prev_view_proj: Mat4,
    pub prev_view_proj_valid: bool,

    // Compute pipelines
    ssao_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    bloom_down_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    bloom_blur_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    composite_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    dof_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    motion_blur_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    lut_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    fxaa_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,

    // Particle billboard pipelines (alpha & additive into HDR)
    particle_alpha_pso: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    particle_add_pso: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    particle_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    particle_buf: Option<(usize, Retained<ProtocolObject<dyn MTLBuffer>>)>,

    // Fullscreen blit PSOs keyed by MTLPixelFormat raw value
    blit_psos: std::collections::HashMap<usize, Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,

    // Persistent headless offscreen color target + shared readback buffer
    offscreen_target: Option<(u32, u32, MTLPixelFormat, Retained<ProtocolObject<dyn MTLTexture>>)>,
    readback_buffer: Option<(usize, Retained<ProtocolObject<dyn MTLBuffer>>)>,
}

impl MetalPostPipeline {
    pub fn new() -> Self {
        Self {
            extent: (0, 0),
            sample_count: 1,
            hdr_msaa_color: None,
            hdr_color: None,
            hdr_msaa_depth: None,
            resolved_depth: None,
            history_color: None,
            history_depth: None,
            reflections_history_valid: false,
            oit_accum: None,
            oit_reveal: None,
            oit_pso: None,
            oit_depth_stencil: None,
            post_out: None,
            post_scratch: None,
            ssao_tex: None,
            bloom_mips: Vec::new(),
            bloom_temp: Vec::new(),
            lut_tex: None,
            lut_size: 0,
            prev_view_proj: Mat4::IDENTITY,
            prev_view_proj_valid: false,
            ssao_pso: None,
            bloom_down_pso: None,
            bloom_blur_pso: None,
            composite_pso: None,
            dof_pso: None,
            motion_blur_pso: None,
            lut_pso: None,
            fxaa_pso: None,
            particle_alpha_pso: None,
            particle_add_pso: None,
            particle_depth_stencil: None,
            particle_buf: None,
            blit_psos: std::collections::HashMap::new(),
            offscreen_target: None,
            readback_buffer: None,
        }
    }

    pub fn reset_pipelines(&mut self) {
        self.ssao_pso = None;
        self.bloom_down_pso = None;
        self.bloom_blur_pso = None;
        self.composite_pso = None;
        self.dof_pso = None;
        self.motion_blur_pso = None;
        self.lut_pso = None;
        self.fxaa_pso = None;
        self.oit_pso = None;
        self.particle_alpha_pso = None;
        self.particle_add_pso = None;
        self.blit_psos.clear();
    }

    pub fn reset_temporal_state(&mut self) {
        self.reflections_history_valid = false;
        self.prev_view_proj_valid = false;
        self.prev_view_proj = Mat4::IDENTITY;
    }

    pub fn hdr_color_texture(&self) -> Option<&Retained<ProtocolObject<dyn MTLTexture>>> {
        self.hdr_color.as_ref()
    }

    pub fn resolved_depth_texture(&self) -> Option<&Retained<ProtocolObject<dyn MTLTexture>>> {
        self.resolved_depth.as_ref()
    }

    fn make_2d_texture(
        device: &RetainedMetalDevice,
        format: MTLPixelFormat,
        width: u32,
        height: u32,
        sample_count: u64,
        usage: MTLTextureUsage,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format,
                width.max(1) as NSUInteger,
                height.max(1) as NSUInteger,
                false,
            )
        };
        if sample_count > 1 {
            desc.setTextureType(MTLTextureType::Type2DMultisample);
            unsafe {
                desc.setSampleCount(sample_count as NSUInteger);
            }
        }
        desc.setUsage(usage);
        desc.setStorageMode(MTLStorageMode::Private);
        device
            .inner()
            .newTextureWithDescriptor(&desc)
            .ok_or_else(|| RendererError::VulkanError("Metal post texture allocation failed".to_string()))
    }

    pub fn ensure_targets(
        &mut self,
        device: &RetainedMetalDevice,
        width: u32,
        height: u32,
        sample_count: u64,
    ) -> Result<(), RendererError> {
        if width == 0 || height == 0 {
            return Err(RendererError::VulkanError(
                "Metal post target extent must be non-zero".to_string(),
            ));
        }
        if self.extent == (width, height)
            && self.sample_count == sample_count
            && self.hdr_color.is_some()
        {
            return Ok(());
        }
        let rw_usage = MTLTextureUsage::RenderTarget
            | MTLTextureUsage::ShaderRead
            | MTLTextureUsage::ShaderWrite;
        let depth_rw_usage = MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead;
        let half_w = (width / 2).max(1);
        let half_h = (height / 2).max(1);

        self.hdr_msaa_color = if sample_count > 1 {
            Some(Self::make_2d_texture(
                device,
                MTLPixelFormat::RGBA16Float,
                width,
                height,
                sample_count,
                MTLTextureUsage::RenderTarget,
            )?)
        } else {
            None
        };
        self.hdr_msaa_depth = if sample_count > 1 {
            Some(Self::make_2d_texture(
                device,
                MTLPixelFormat::Depth32Float,
                width,
                height,
                sample_count,
                MTLTextureUsage::RenderTarget,
            )?)
        } else {
            None
        };
        self.hdr_color = Some(Self::make_2d_texture(
            device,
            MTLPixelFormat::RGBA16Float,
            width,
            height,
            1,
            rw_usage,
        )?);
        self.resolved_depth = Some(Self::make_2d_texture(
            device,
            MTLPixelFormat::Depth32Float,
            width,
            height,
            1,
            depth_rw_usage,
        )?);
        self.history_color = Some(Self::make_2d_texture(
            device,
            MTLPixelFormat::RGBA16Float,
            width,
            height,
            1,
            MTLTextureUsage::ShaderRead,
        )?);
        self.history_depth = Some(Self::make_2d_texture(
            device,
            MTLPixelFormat::Depth32Float,
            width,
            height,
            1,
            MTLTextureUsage::ShaderRead,
        )?);
        self.oit_accum = Some(Self::make_2d_texture(
            device,
            MTLPixelFormat::RGBA16Float,
            width,
            height,
            1,
            MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
        )?);
        self.oit_reveal = Some(Self::make_2d_texture(
            device,
            MTLPixelFormat::R16Float,
            width,
            height,
            1,
            MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
        )?);
        self.post_out = Some(Self::make_2d_texture(
            device,
            MTLPixelFormat::RGBA16Float,
            width,
            height,
            1,
            rw_usage,
        )?);
        self.post_scratch = Some(Self::make_2d_texture(
            device,
            MTLPixelFormat::RGBA16Float,
            width,
            height,
            1,
            rw_usage,
        )?);
        self.ssao_tex = Some(Self::make_2d_texture(
            device,
            MTLPixelFormat::RGBA16Float,
            half_w,
            half_h,
            1,
            MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
        )?);

        self.bloom_mips.clear();
        self.bloom_temp.clear();
        for (mw, mh) in bloom_mip_chain(width, height, BLOOM_MIP_LEVELS) {
            self.bloom_mips.push(Self::make_2d_texture(
                device,
                MTLPixelFormat::RGBA16Float,
                mw,
                mh,
                1,
                MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
            )?);
            self.bloom_temp.push(Self::make_2d_texture(
                device,
                MTLPixelFormat::RGBA16Float,
                mw,
                mh,
                1,
                MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
            )?);
        }

        self.extent = (width, height);
        self.sample_count = sample_count;
        self.reflections_history_valid = false;
        self.prev_view_proj_valid = false;
        Ok(())
    }

    pub fn upload_lut_data(
        &mut self,
        device: &RetainedMetalDevice,
        size: u32,
        data: &[[f32; 4]],
    ) -> Result<(), RendererError> {
        let s = size as usize;
        let expected = s
            .checked_mul(s)
            .and_then(|v| v.checked_mul(s))
            .ok_or_else(|| RendererError::VulkanError("3D LUT dimensions overflow".to_string()))?;
        if size < 2 || data.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "3D LUT expects {expected} RGBA texels for size {size}^3, got {}",
                data.len()
            )));
        }
        let desc = MTLTextureDescriptor::new();
        desc.setTextureType(MTLTextureType::Type3D);
        desc.setPixelFormat(MTLPixelFormat::RGBA32Float);
        unsafe {
            desc.setWidth(size as NSUInteger);
            desc.setHeight(size as NSUInteger);
            desc.setDepth(size as NSUInteger);
            desc.setMipmapLevelCount(1);
        }
        desc.setUsage(MTLTextureUsage::ShaderRead);
        desc.setStorageMode(MTLStorageMode::Shared);
        let tex = device
            .inner()
            .newTextureWithDescriptor(&desc)
            .ok_or_else(|| RendererError::VulkanError("3D LUT MTLTexture allocation failed".to_string()))?;
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: size as NSUInteger,
                height: size as NSUInteger,
                depth: size as NSUInteger,
            },
        };
        let bytes_per_row = (size as usize) * 16;
        let bytes_per_image = bytes_per_row * (size as usize);
        unsafe {
            tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                region,
                0,
                0,
                std::ptr::NonNull::new(data.as_ptr() as *mut std::ffi::c_void)
                    .ok_or_else(|| RendererError::VulkanError("null 3D LUT data".to_string()))?,
                bytes_per_row as NSUInteger,
                bytes_per_image as NSUInteger,
            );
        }
        self.lut_tex = Some(tex);
        self.lut_size = size;
        Ok(())
    }

    pub fn build_lit_hdr_descriptor(&self) -> Result<Retained<MTLRenderPassDescriptor>, RendererError> {
        let hdr_color = self
            .hdr_color
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("HDR color target missing".to_string()))?;
        let resolved_depth = self
            .resolved_depth
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("resolved depth target missing".to_string()))?;
        let descriptor = MTLRenderPassDescriptor::renderPassDescriptor();
        let color = MTLRenderPassColorAttachmentDescriptor::new();
        if let Some(ref msaa_color) = self.hdr_msaa_color {
            color.setTexture(Some(msaa_color));
            color.setResolveTexture(Some(hdr_color));
            color.setStoreAction(MTLStoreAction::MultisampleResolve);
        } else {
            color.setTexture(Some(hdr_color));
            color.setStoreAction(MTLStoreAction::Store);
        }
        color.setLoadAction(MTLLoadAction::Clear);
        color.setClearColor(objc2_metal::MTLClearColor {
            red: 0.38,
            green: 0.68,
            blue: 0.92,
            alpha: 1.0,
        });
        unsafe {
            descriptor
                .colorAttachments()
                .setObject_atIndexedSubscript(Some(&color), 0);
        }

        let depth = descriptor.depthAttachment();
        if let Some(ref msaa_depth) = self.hdr_msaa_depth {
            depth.setTexture(Some(msaa_depth));
            depth.setResolveTexture(Some(resolved_depth));
            depth.setDepthResolveFilter(objc2_metal::MTLMultisampleDepthResolveFilter::Sample0);
            depth.setStoreAction(MTLStoreAction::MultisampleResolve);
        } else {
            depth.setTexture(Some(resolved_depth));
            depth.setStoreAction(MTLStoreAction::Store);
        }
        depth.setLoadAction(MTLLoadAction::Clear);
        depth.setClearDepth(1.0);
        Ok(descriptor)
    }

    pub fn build_oit_descriptor(&self) -> Result<Retained<MTLRenderPassDescriptor>, RendererError> {
        let accum = self
            .oit_accum
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("OIT accum target missing".to_string()))?;
        let reveal = self
            .oit_reveal
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("OIT reveal target missing".to_string()))?;
        let resolved_depth = self
            .resolved_depth
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("resolved depth target missing".to_string()))?;
        let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
        let c0 = MTLRenderPassColorAttachmentDescriptor::new();
        c0.setTexture(Some(accum));
        c0.setLoadAction(MTLLoadAction::Clear);
        c0.setStoreAction(MTLStoreAction::Store);
        c0.setClearColor(objc2_metal::MTLClearColor { red: 0.0, green: 0.0, blue: 0.0, alpha: 0.0 });
        let c1 = MTLRenderPassColorAttachmentDescriptor::new();
        c1.setTexture(Some(reveal));
        c1.setLoadAction(MTLLoadAction::Clear);
        c1.setStoreAction(MTLStoreAction::Store);
        c1.setClearColor(objc2_metal::MTLClearColor { red: 1.0, green: 0.0, blue: 0.0, alpha: 0.0 });
        unsafe {
            rpd.colorAttachments().setObject_atIndexedSubscript(Some(&c0), 0);
            rpd.colorAttachments().setObject_atIndexedSubscript(Some(&c1), 1);
        }
        let depth = rpd.depthAttachment();
        depth.setTexture(Some(resolved_depth));
        depth.setLoadAction(MTLLoadAction::Load);
        depth.setStoreAction(MTLStoreAction::Store);
        Ok(rpd)
    }

    pub fn ensure_oit_pipeline(
        &mut self,
        device: &RetainedMetalDevice,
        oit_lib: &ProtocolObject<dyn MTLLibrary>,
    ) -> Result<
        (
            Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn MTLDepthStencilState>>,
        ),
        RendererError,
    > {
        if self.oit_pso.is_none() {
            let v = oit_lib
                .newFunctionWithName(&NSString::from_str("quick3d_oit_vertex"))
                .ok_or_else(|| RendererError::VulkanError("quick3d_oit_vertex missing".to_string()))?;
            let f = oit_lib
                .newFunctionWithName(&NSString::from_str("quick3d_oit_fragment"))
                .ok_or_else(|| RendererError::VulkanError("quick3d_oit_fragment missing".to_string()))?;
            let desc = MTLRenderPipelineDescriptor::new();
            desc.setVertexFunction(Some(&v));
            desc.setFragmentFunction(Some(&f));
            let c0 = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
            c0.setPixelFormat(MTLPixelFormat::RGBA16Float);
            c0.setBlendingEnabled(true);
            c0.setRgbBlendOperation(MTLBlendOperation::Add);
            c0.setAlphaBlendOperation(MTLBlendOperation::Add);
            c0.setSourceRGBBlendFactor(MTLBlendFactor::One);
            c0.setDestinationRGBBlendFactor(MTLBlendFactor::One);
            c0.setSourceAlphaBlendFactor(MTLBlendFactor::One);
            c0.setDestinationAlphaBlendFactor(MTLBlendFactor::One);
            let c1 = unsafe { desc.colorAttachments().objectAtIndexedSubscript(1) };
            c1.setPixelFormat(MTLPixelFormat::R16Float);
            c1.setBlendingEnabled(true);
            c1.setRgbBlendOperation(MTLBlendOperation::Add);
            c1.setAlphaBlendOperation(MTLBlendOperation::Add);
            c1.setSourceRGBBlendFactor(MTLBlendFactor::Zero);
            c1.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceColor);
            c1.setSourceAlphaBlendFactor(MTLBlendFactor::Zero);
            c1.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
            desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
            let pso = device
                .inner()
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .map_err(|err| {
                    RendererError::VulkanError(format!(
                        "OIT MTLPipelineState failed: {}",
                        ns_error_description(&err)
                    ))
                })?;
            self.oit_pso = Some(pso);
        }
        if self.oit_depth_stencil.is_none() {
            let ds_desc = MTLDepthStencilDescriptor::new();
            ds_desc.setDepthCompareFunction(MTLCompareFunction::Less);
            ds_desc.setDepthWriteEnabled(false);
            let ds = device
                .inner()
                .newDepthStencilStateWithDescriptor(&ds_desc)
                .ok_or_else(|| RendererError::VulkanError("OIT depth stencil failed".to_string()))?;
            self.oit_depth_stencil = Some(ds);
        }
        Ok((
            self.oit_pso.as_ref().unwrap().clone(),
            self.oit_depth_stencil.as_ref().unwrap().clone(),
        ))
    }

    pub fn ensure_particle_pipelines(
        &mut self,
        device: &RetainedMetalDevice,
        post_lib: &ProtocolObject<dyn MTLLibrary>,
    ) -> Result<
        (
            Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn MTLDepthStencilState>>,
        ),
        RendererError,
    > {
        let build_pso = |additive: bool| -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, RendererError> {
            let v = post_lib
                .newFunctionWithName(&NSString::from_str("quick3d_particle_vertex"))
                .ok_or_else(|| RendererError::VulkanError("quick3d_particle_vertex missing".to_string()))?;
            let f = post_lib
                .newFunctionWithName(&NSString::from_str("quick3d_particle_fragment"))
                .ok_or_else(|| RendererError::VulkanError("quick3d_particle_fragment missing".to_string()))?;
            let desc = MTLRenderPipelineDescriptor::new();
            desc.setVertexFunction(Some(&v));
            desc.setFragmentFunction(Some(&f));
            let c0 = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
            c0.setPixelFormat(MTLPixelFormat::RGBA16Float);
            c0.setBlendingEnabled(true);
            c0.setRgbBlendOperation(MTLBlendOperation::Add);
            c0.setAlphaBlendOperation(MTLBlendOperation::Add);
            c0.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
            c0.setDestinationRGBBlendFactor(if additive {
                MTLBlendFactor::One
            } else {
                MTLBlendFactor::OneMinusSourceAlpha
            });
            c0.setSourceAlphaBlendFactor(MTLBlendFactor::One);
            c0.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
            desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
            device
                .inner()
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .map_err(|err| {
                    RendererError::VulkanError(format!(
                        "particle MTLPipelineState failed: {}",
                        ns_error_description(&err)
                    ))
                })
        };
        if self.particle_alpha_pso.is_none() {
            self.particle_alpha_pso = Some(build_pso(false)?);
        }
        if self.particle_add_pso.is_none() {
            self.particle_add_pso = Some(build_pso(true)?);
        }
        if self.particle_depth_stencil.is_none() {
            let ds_desc = MTLDepthStencilDescriptor::new();
            ds_desc.setDepthCompareFunction(MTLCompareFunction::Less);
            ds_desc.setDepthWriteEnabled(false);
            let ds = device
                .inner()
                .newDepthStencilStateWithDescriptor(&ds_desc)
                .ok_or_else(|| RendererError::VulkanError("particle depth stencil failed".to_string()))?;
            self.particle_depth_stencil = Some(ds);
        }
        Ok((
            self.particle_alpha_pso.as_ref().unwrap().clone(),
            self.particle_add_pso.as_ref().unwrap().clone(),
            self.particle_depth_stencil.as_ref().unwrap().clone(),
        ))
    }

    pub fn encode_particles_pass(
        &mut self,
        device: &RetainedMetalDevice,
        post_lib: &ProtocolObject<dyn MTLLibrary>,
        cmd: &ProtocolObject<dyn MTLCommandBuffer>,
        camera: &Camera,
        view_proj: Mat4,
        particles: &[GpuParticle],
        additive_flags: &[bool],
    ) -> Result<(), RendererError> {
        if particles.is_empty() {
            return Ok(());
        }
        let (alpha_pso, add_pso, ds) = self.ensure_particle_pipelines(device, post_lib)?;
        let hdr_color = self.hdr_color.as_ref().unwrap().clone();
        let descriptor = self.build_overlay_descriptor(&hdr_color)?;
        let needed_bytes = particles.len() * std::mem::size_of::<GpuParticle>();
        let needs_alloc = match &self.particle_buf {
            Some((cap, _)) => *cap < needed_bytes,
            None => true,
        };
        if needs_alloc {
            let cap = needed_bytes.next_power_of_two().max(4096);
            let buf = device
                .inner()
                .newBufferWithLength_options(cap as NSUInteger, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| RendererError::VulkanError("particle MTLBuffer alloc failed".to_string()))?;
            self.particle_buf = Some((cap, buf));
        }
        let pbuf = self.particle_buf.as_ref().unwrap().1.clone();
        let bytes = bytemuck::cast_slice::<GpuParticle, u8>(particles);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), pbuf.contents().as_ptr().cast::<u8>(), bytes.len());
        }
        let ubo = ParticleViewUniformsGpu {
            view_proj: view_proj.to_cols_array_2d(),
            cam_right: [camera.right.x, camera.right.y, camera.right.z, 0.0],
            cam_up: [camera.up.x, camera.up.y, camera.up.z, 0.0],
        };
        let encoder = cmd.renderCommandEncoderWithDescriptor(&descriptor).ok_or_else(|| {
            RendererError::VulkanError("particle render encoder failed".to_string())
        })?;
        unsafe {
            encoder.setCullMode(objc2_metal::MTLCullMode::None);
            encoder.setDepthStencilState(Some(&ds));
            encoder.setVertexBuffer_offset_atIndex(Some(&pbuf), 0, 0);
            let ubo_bytes = bytemuck::bytes_of(&ubo);
            encoder.setVertexBytes_length_atIndex(
                std::ptr::NonNull::new(ubo_bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                ubo_bytes.len() as NSUInteger,
                1,
            );
            // Draw alpha particles and additive particles in two simple passes.
            let has_alpha = additive_flags.iter().any(|&a| !a);
            let has_add = additive_flags.iter().any(|&a| a);
            if has_alpha && !has_add {
                encoder.setRenderPipelineState(&alpha_pso);
                encoder.drawPrimitives_vertexStart_vertexCount_instanceCount(
                    MTLPrimitiveType::Triangle,
                    0,
                    6,
                    particles.len() as NSUInteger,
                );
            } else if has_add && !has_alpha {
                encoder.setRenderPipelineState(&add_pso);
                encoder.drawPrimitives_vertexStart_vertexCount_instanceCount(
                    MTLPrimitiveType::Triangle,
                    0,
                    6,
                    particles.len() as NSUInteger,
                );
            } else {
                let mut cur_add = false;
                encoder.setRenderPipelineState(&alpha_pso);
                for (idx, &is_add) in additive_flags.iter().enumerate() {
                    if is_add != cur_add {
                        encoder.setRenderPipelineState(if is_add { &add_pso } else { &alpha_pso });
                        cur_add = is_add;
                    }
                    let offset = (idx * std::mem::size_of::<GpuParticle>()) as NSUInteger;
                    encoder.setVertexBufferOffset_atIndex(offset, 0);
                    encoder.drawPrimitives_vertexStart_vertexCount_instanceCount(
                        MTLPrimitiveType::Triangle,
                        0,
                        6,
                        1,
                    );
                }
            }
            encoder.endEncoding();
        }
        Ok(())
    }

    pub fn build_overlay_descriptor(
        &self,
        color_tex: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<Retained<MTLRenderPassDescriptor>, RendererError> {
        let resolved_depth = self
            .resolved_depth
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("resolved depth target missing".to_string()))?;
        let descriptor = MTLRenderPassDescriptor::renderPassDescriptor();
        let color = MTLRenderPassColorAttachmentDescriptor::new();
        color.setTexture(Some(color_tex));
        color.setLoadAction(MTLLoadAction::Load);
        color.setStoreAction(MTLStoreAction::Store);
        unsafe {
            descriptor
                .colorAttachments()
                .setObject_atIndexedSubscript(Some(&color), 0);
        }
        let depth = descriptor.depthAttachment();
        depth.setTexture(Some(resolved_depth));
        depth.setLoadAction(MTLLoadAction::Load);
        depth.setStoreAction(MTLStoreAction::Store);
        Ok(descriptor)
    }

    pub fn history_textures(
        &self,
    ) -> Option<(
        &ProtocolObject<dyn MTLTexture>,
        &ProtocolObject<dyn MTLTexture>,
    )> {
        Some((self.history_color.as_deref()?, self.history_depth.as_deref()?))
    }

    pub fn copy_history_from_current(
        &mut self,
        cmd: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<(), RendererError> {
        let (Some(hdr), Some(hist_c), Some(depth), Some(hist_d)) = (
            self.hdr_color.as_ref(),
            self.history_color.as_ref(),
            self.resolved_depth.as_ref(),
            self.history_depth.as_ref(),
        ) else {
            return Ok(());
        };
        let (w, h) = self.extent;
        unsafe {
            let blit = cmd.blitCommandEncoder().ok_or_else(|| {
                RendererError::VulkanError("history blit encoder creation failed".to_string())
            })?;
            let origin = MTLOrigin { x: 0, y: 0, z: 0 };
            let size = MTLSize {
                width: w as NSUInteger,
                height: h as NSUInteger,
                depth: 1,
            };
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                hdr, 0, 0, origin, size, hist_c, 0, 0, origin,
            );
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                depth, 0, 0, origin, size, hist_d, 0, 0, origin,
            );
            blit.endEncoding();
        }
        self.reflections_history_valid = true;
        Ok(())
    }

    fn make_compute_pso(
        device: &RetainedMetalDevice,
        lib: &ProtocolObject<dyn MTLLibrary>,
        name: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, RendererError> {
        let func = lib
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| RendererError::VulkanError(format!("MSL compute function `{name}` not found")))?;
        device
            .inner()
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|err| {
                RendererError::VulkanError(format!(
                    "MTLComputePipelineState failed for `{name}`: {}",
                    ns_error_description(&err)
                ))
            })
    }

    pub fn ensure_compute_pipelines(
        &mut self,
        device: &RetainedMetalDevice,
        post_lib: &ProtocolObject<dyn MTLLibrary>,
    ) -> Result<(), RendererError> {
        if self.ssao_pso.is_none() {
            self.ssao_pso = Some(Self::make_compute_pso(device, post_lib, "quick3d_ssao_resolve")?);
        }
        if self.bloom_down_pso.is_none() {
            self.bloom_down_pso = Some(Self::make_compute_pso(device, post_lib, "quick3d_bloom_downsample")?);
        }
        if self.bloom_blur_pso.is_none() {
            self.bloom_blur_pso = Some(Self::make_compute_pso(device, post_lib, "quick3d_bloom_blur")?);
        }
        if self.composite_pso.is_none() {
            self.composite_pso = Some(Self::make_compute_pso(device, post_lib, "quick3d_post_composite")?);
        }
        if self.dof_pso.is_none() {
            self.dof_pso = Some(Self::make_compute_pso(device, post_lib, "quick3d_dof")?);
        }
        if self.motion_blur_pso.is_none() {
            self.motion_blur_pso = Some(Self::make_compute_pso(device, post_lib, "quick3d_motion_blur")?);
        }
        if self.lut_pso.is_none() {
            self.lut_pso = Some(Self::make_compute_pso(device, post_lib, "quick3d_lut")?);
        }
        if self.fxaa_pso.is_none() {
            self.fxaa_pso = Some(Self::make_compute_pso(device, post_lib, "quick3d_fxaa")?);
        }
        Ok(())
    }

    fn dispatch_2d(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, width: u32, height: u32) {
        let tg = MTLSize {
            width: 8,
            height: 8,
            depth: 1,
        };
        let groups = MTLSize {
            width: ((width.max(1) + 7) / 8) as NSUInteger,
            height: ((height.max(1) + 7) / 8) as NSUInteger,
            depth: 1,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, tg);
    }

    pub fn encode_post_chain(
        &mut self,
        device: &RetainedMetalDevice,
        post_lib: &ProtocolObject<dyn MTLLibrary>,
        cmd: &ProtocolObject<dyn MTLCommandBuffer>,
        inputs: &MetalPostInputs<'_>,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        self.ensure_compute_pipelines(device, post_lib)?;
        let w = inputs.width;
        let h = inputs.height;
        let half_w = (w / 2).max(1);
        let half_h = (h / 2).max(1);

        let hdr_color = self.hdr_color.as_ref().unwrap().clone();
        let resolved_depth = self.resolved_depth.as_ref().unwrap().clone();
        let post_out = self.post_out.as_ref().unwrap().clone();
        let post_scratch = self.post_scratch.as_ref().unwrap().clone();
        let ssao_tex = self.ssao_tex.as_ref().unwrap().clone();
        let oit_accum = self.oit_accum.as_ref().unwrap().clone();
        let oit_reveal = self.oit_reveal.as_ref().unwrap().clone();

        let do_ssao = inputs.ssao_enabled && inputs.ssao_config.intensity > 1e-4;
        let do_bloom = inputs.bloom_enabled && inputs.bloom_config.intensity > 1e-4;
        let bloom_levels = if do_bloom {
            inputs
                .bloom_config
                .mip_levels
                .clamp(1, self.bloom_mips.len().max(1))
        } else {
            0
        };
        let do_fog = inputs.fog_config.enabled;
        let do_dof = inputs.dof_enabled
            && inputs.dof_config.enabled
            && inputs.dof_config.max_blur_radius > 0.25;
        let do_mb = inputs.motion_blur_enabled
            && inputs.motion_blur_config.enabled
            && inputs.motion_blur_config.strength > 1e-4
            && self.prev_view_proj_valid;
        let do_lut = inputs.lut_enabled
            && inputs.lut_config.enabled
            && inputs.lut_config.intensity > 1e-4
            && self.lut_tex.is_some();
        let do_fxaa = inputs.fxaa_enabled && inputs.fxaa_config.enabled;

        let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
            RendererError::VulkanError("MTLComputeCommandEncoder creation failed".to_string())
        })?;

        unsafe {
            // 1. Half-res 16-sample view-space SSAO (exact port of shaders/ssao.comp)
            if do_ssao {
                let mut kernel = [[0.0f32; 4]; SSAO_KERNEL_SIZE];
                for (i, k) in ssao_hemisphere_kernel(SSAO_KERNEL_SIZE).into_iter().enumerate() {
                    kernel[i] = [k[0], k[1], k[2], 0.0];
                }
                let ubo = SsaoUniformsGpu {
                    proj: inputs.proj_clip.to_cols_array_2d(),
                    inv_proj: inputs.inv_proj_clip.to_cols_array_2d(),
                    params: [
                        inputs.ssao_config.radius,
                        inputs.ssao_config.bias,
                        inputs.ssao_config.intensity,
                        inputs.ssao_config.power,
                    ],
                    kernel,
                };
                encoder.setComputePipelineState(self.ssao_pso.as_ref().unwrap());
                encoder.setTexture_atIndex(Some(&resolved_depth), 0);
                encoder.setTexture_atIndex(Some(&ssao_tex), 1);
                let bytes = bytemuck::bytes_of(&ubo);
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                    bytes.len() as NSUInteger,
                    0,
                );
                Self::dispatch_2d(&encoder, half_w, half_h);
            }

            // 2. 5-mip bloom threshold + downsample + 9-tap separable Gaussian blur
            if do_bloom {
                let gw = gaussian_kernel_5_weights(inputs.bloom_config.blur_sigma);
                let weights0 = [gw[0], gw[1], gw[2], gw[3]];
                let weights1 = [gw[4], 0.0, 0.0, 0.0];
                let extents = bloom_mip_chain(w, h, bloom_levels);
                for (lvl, &(mw, mh)) in extents.iter().enumerate() {
                    let src = if lvl == 0 {
                        &hdr_color
                    } else {
                        &self.bloom_mips[lvl - 1]
                    };
                    let dst = &self.bloom_mips[lvl];
                    let bp_down = BloomParamsGpu {
                        params: [
                            inputs.bloom_config.threshold,
                            inputs.bloom_config.knee,
                            if lvl == 0 { 1.0 } else { 0.0 },
                            0.0,
                        ],
                        weights0,
                        weights1,
                    };
                    encoder.setComputePipelineState(self.bloom_down_pso.as_ref().unwrap());
                    encoder.setTexture_atIndex(Some(src), 0);
                    encoder.setTexture_atIndex(Some(dst), 1);
                    let bytes = bytemuck::bytes_of(&bp_down);
                    encoder.setBytes_length_atIndex(
                        std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                        bytes.len() as NSUInteger,
                        0,
                    );
                    Self::dispatch_2d(&encoder, mw, mh);
                }
                for (lvl, &(mw, mh)) in extents.iter().enumerate() {
                    let mip = &self.bloom_mips[lvl];
                    let tmp = &self.bloom_temp[lvl];
                    let bp_h = BloomParamsGpu {
                        params: [0.0, 0.0, 0.0, 1.0],
                        weights0,
                        weights1,
                    };
                    encoder.setComputePipelineState(self.bloom_blur_pso.as_ref().unwrap());
                    encoder.setTexture_atIndex(Some(mip), 0);
                    encoder.setTexture_atIndex(Some(tmp), 1);
                    let bytes = bytemuck::bytes_of(&bp_h);
                    encoder.setBytes_length_atIndex(
                        std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                        bytes.len() as NSUInteger,
                        0,
                    );
                    Self::dispatch_2d(&encoder, mw, mh);

                    let bp_v = BloomParamsGpu {
                        params: [0.0, 0.0, 0.0, 0.0],
                        weights0,
                        weights1,
                    };
                    encoder.setTexture_atIndex(Some(tmp), 0);
                    encoder.setTexture_atIndex(Some(mip), 1);
                    let bytes = bytemuck::bytes_of(&bp_v);
                    encoder.setBytes_length_atIndex(
                        std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                        bytes.len() as NSUInteger,
                        0,
                    );
                    Self::dispatch_2d(&encoder, mw, mh);
                }
            }

            // 3. Main composite: HDR + SSAO + OIT + 5-mip Bloom + linear-HDR Fog + Exposure + Tonemap
            let pc = PostCompositeParamsGpu {
                params: [
                    inputs.bloom_config.intensity,
                    bloom_levels as f32,
                    if do_ssao { 1.0 } else { 0.0 },
                    if inputs.tonemapping_enabled && inputs.tonemap_mode != TonemapMode::None {
                        1.0
                    } else {
                        0.0
                    },
                ],
                tonemap_params: [
                    inputs.exposure.max(0.0),
                    inputs.tonemap_mode.as_shader_id(),
                    if do_fog { 1.0 } else { 0.0 },
                    if inputs.oit_active { 1.0 } else { 0.0 },
                ],
            };
            let sun_n = inputs.sun_dir.normalize_or_zero();
            let sun_n = if sun_n.length_squared() > 1e-6 {
                sun_n
            } else {
                Vec3::new(0.3, 0.8, 0.4).normalize()
            };
            let fog = FogUniformsGpu {
                inv_view_proj: inputs.inv_view_proj.to_cols_array_2d(),
                camera_pos: inputs.camera_pos,
                sun_dir_and_active: [sun_n.x, sun_n.y, sun_n.z, if do_fog { 1.0 } else { 0.0 }],
                color_and_density: [
                    inputs.fog_config.color[0],
                    inputs.fog_config.color[1],
                    inputs.fog_config.color[2],
                    inputs.fog_config.density,
                ],
                height_and_start: [
                    inputs.fog_config.start_distance,
                    inputs.fog_config.max_opacity,
                    inputs.fog_config.height_density,
                    inputs.fog_config.height_falloff,
                ],
                height_base_and_aerial: [
                    inputs.fog_config.height_base,
                    inputs.fog_config.aerial_perspective,
                    inputs.fog_config.sun_intensity,
                    inputs.fog_config.sun_exponent,
                ],
                horizon_color: [
                    inputs.fog_config.horizon_color[0],
                    inputs.fog_config.horizon_color[1],
                    inputs.fog_config.horizon_color[2],
                    0.0,
                ],
                sun_color: [
                    inputs.fog_config.sun_color[0],
                    inputs.fog_config.sun_color[1],
                    inputs.fog_config.sun_color[2],
                    0.0,
                ],
            };
            encoder.setComputePipelineState(self.composite_pso.as_ref().unwrap());
            encoder.setTexture_atIndex(Some(&hdr_color), 0);
            encoder.setTexture_atIndex(Some(&self.bloom_mips[0]), 1);
            encoder.setTexture_atIndex(Some(&ssao_tex), 2);
            encoder.setTexture_atIndex(Some(&resolved_depth), 3);
            encoder.setTexture_atIndex(Some(&post_out), 4);
            let b = |i: usize| &self.bloom_mips[i.min(self.bloom_mips.len() - 1)];
            encoder.setTexture_atIndex(Some(b(1)), 5);
            encoder.setTexture_atIndex(Some(b(2)), 6);
            encoder.setTexture_atIndex(Some(b(3)), 7);
            encoder.setTexture_atIndex(Some(b(4)), 8);
            encoder.setTexture_atIndex(Some(&oit_accum), 9);
            encoder.setTexture_atIndex(Some(&oit_reveal), 10);
            let pc_bytes = bytemuck::bytes_of(&pc);
            encoder.setBytes_length_atIndex(
                std::ptr::NonNull::new(pc_bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                pc_bytes.len() as NSUInteger,
                0,
            );
            let fog_bytes = bytemuck::bytes_of(&fog);
            encoder.setBytes_length_atIndex(
                std::ptr::NonNull::new(fog_bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                fog_bytes.len() as NSUInteger,
                1,
            );
            Self::dispatch_2d(&encoder, w, h);

            let mut cur_is_out = true;
            let ping = |is_out: bool| -> (&Retained<ProtocolObject<dyn MTLTexture>>, &Retained<ProtocolObject<dyn MTLTexture>>) {
                if is_out {
                    (&post_out, &post_scratch)
                } else {
                    (&post_scratch, &post_out)
                }
            };

            if do_dof {
                let (src, dst) = ping(cur_is_out);
                let dp = DofParamsGpu {
                    params0: [
                        inputs.dof_config.focus_distance,
                        inputs.dof_config.focus_range,
                        inputs.dof_config.max_blur_radius,
                        inputs.dof_config.near_blur_scale,
                    ],
                    params1: [
                        inputs.dof_config.far_blur_scale,
                        inputs.camera.near_plane,
                        inputs.camera.far_plane,
                        0.0,
                    ],
                };
                encoder.setComputePipelineState(self.dof_pso.as_ref().unwrap());
                encoder.setTexture_atIndex(Some(src), 0);
                encoder.setTexture_atIndex(Some(&resolved_depth), 1);
                encoder.setTexture_atIndex(Some(dst), 2);
                let bytes = bytemuck::bytes_of(&dp);
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                    bytes.len() as NSUInteger,
                    0,
                );
                Self::dispatch_2d(&encoder, w, h);
                cur_is_out = !cur_is_out;
            }

            if do_mb {
                let (src, dst) = ping(cur_is_out);
                let mb = MotionBlurUniformsGpu {
                    inv_view_proj: inputs.inv_view_proj.to_cols_array_2d(),
                    prev_view_proj: self.prev_view_proj.to_cols_array_2d(),
                    params: [
                        inputs.motion_blur_config.strength,
                        inputs.motion_blur_config.max_velocity_px,
                        inputs.motion_blur_config.sample_count as f32,
                        1.0,
                    ],
                };
                encoder.setComputePipelineState(self.motion_blur_pso.as_ref().unwrap());
                encoder.setTexture_atIndex(Some(src), 0);
                encoder.setTexture_atIndex(Some(&resolved_depth), 1);
                encoder.setTexture_atIndex(Some(dst), 2);
                let bytes = bytemuck::bytes_of(&mb);
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                    bytes.len() as NSUInteger,
                    0,
                );
                Self::dispatch_2d(&encoder, w, h);
                cur_is_out = !cur_is_out;
            }

            if do_lut {
                let (src, dst) = ping(cur_is_out);
                let lp = LutParamsGpu {
                    params: [
                        inputs.lut_config.intensity,
                        self.lut_size.max(2) as f32,
                        0.0,
                        0.0,
                    ],
                };
                encoder.setComputePipelineState(self.lut_pso.as_ref().unwrap());
                encoder.setTexture_atIndex(Some(src), 0);
                encoder.setTexture_atIndex(Some(self.lut_tex.as_ref().unwrap()), 1);
                encoder.setTexture_atIndex(Some(dst), 2);
                let bytes = bytemuck::bytes_of(&lp);
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                    bytes.len() as NSUInteger,
                    0,
                );
                Self::dispatch_2d(&encoder, w, h);
                cur_is_out = !cur_is_out;
            }

            if do_fxaa {
                let (src, dst) = ping(cur_is_out);
                let (_, _, _, max_steps) = inputs.fxaa_config.quality.params();
                let fp = FxaaParamsGpu {
                    params: [
                        inputs.fxaa_config.edge_threshold,
                        inputs.fxaa_config.edge_threshold_min,
                        inputs.fxaa_config.subpix_quality,
                        max_steps as f32,
                    ],
                };
                encoder.setComputePipelineState(self.fxaa_pso.as_ref().unwrap());
                encoder.setTexture_atIndex(Some(src), 0);
                encoder.setTexture_atIndex(Some(dst), 1);
                let bytes = bytemuck::bytes_of(&fp);
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                    bytes.len() as NSUInteger,
                    0,
                );
                Self::dispatch_2d(&encoder, w, h);
                cur_is_out = !cur_is_out;
            }

            encoder.endEncoding();

            self.prev_view_proj = inputs.view_proj;
            self.prev_view_proj_valid = true;

            Ok(if cur_is_out { post_out } else { post_scratch })
        }
    }

    pub fn ensure_blit_pipeline(
        &mut self,
        device: &RetainedMetalDevice,
        post_lib: &ProtocolObject<dyn MTLLibrary>,
        target_format: MTLPixelFormat,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, RendererError> {
        let key = target_format.0 as usize;
        if let Some(pso) = self.blit_psos.get(&key) {
            return Ok(pso.clone());
        }
        let vertex = post_lib
            .newFunctionWithName(&NSString::from_str("quick3d_blit_vertex"))
            .ok_or_else(|| RendererError::VulkanError("quick3d_blit_vertex not found".to_string()))?;
        let fragment = post_lib
            .newFunctionWithName(&NSString::from_str("quick3d_blit_fragment"))
            .ok_or_else(|| RendererError::VulkanError("quick3d_blit_fragment not found".to_string()))?;
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(&vertex));
        desc.setFragmentFunction(Some(&fragment));
        let att = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
        att.setPixelFormat(target_format);
        let pso = device
            .inner()
            .newRenderPipelineStateWithDescriptor_error(&desc)
            .map_err(|err| {
                RendererError::VulkanError(format!(
                    "blit MTLPipelineState failed: {}",
                    ns_error_description(&err)
                ))
            })?;
        self.blit_psos.insert(key, pso.clone());
        Ok(pso)
    }

    pub fn encode_blit_to_target(
        &mut self,
        device: &RetainedMetalDevice,
        post_lib: &ProtocolObject<dyn MTLLibrary>,
        cmd: &ProtocolObject<dyn MTLCommandBuffer>,
        src_hdr: &ProtocolObject<dyn MTLTexture>,
        target_tex: &ProtocolObject<dyn MTLTexture>,
        target_format: MTLPixelFormat,
    ) -> Result<(), RendererError> {
        let pso = self.ensure_blit_pipeline(device, post_lib, target_format)?;
        let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
        let color = MTLRenderPassColorAttachmentDescriptor::new();
        color.setTexture(Some(target_tex));
        color.setLoadAction(MTLLoadAction::DontCare);
        color.setStoreAction(MTLStoreAction::Store);
        unsafe {
            rpd.colorAttachments()
                .setObject_atIndexedSubscript(Some(&color), 0);
        }
        let encoder = cmd.renderCommandEncoderWithDescriptor(&rpd).ok_or_else(|| {
            RendererError::VulkanError("blit render encoder creation failed".to_string())
        })?;
        unsafe {
            encoder.setRenderPipelineState(&pso);
            encoder.setFragmentTexture_atIndex(Some(src_hdr), 0);
            encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            encoder.endEncoding();
        }
        Ok(())
    }

    pub fn ensure_offscreen_target_and_readback(
        &mut self,
        device: &RetainedMetalDevice,
        width: u32,
        height: u32,
        format: ReadbackFormat,
    ) -> Result<
        (
            MTLPixelFormat,
            Retained<ProtocolObject<dyn MTLTexture>>,
            Retained<ProtocolObject<dyn MTLBuffer>>,
        ),
        RendererError,
    > {
        let pixel_format = match format {
            ReadbackFormat::Rgba8Srgb => MTLPixelFormat::BGRA8Unorm_sRGB,
            ReadbackFormat::Rgba8Unorm => MTLPixelFormat::BGRA8Unorm,
        };
        let needs_tex = match &self.offscreen_target {
            Some((w, h, fmt, _)) => *w != width || *h != height || *fmt != pixel_format,
            None => true,
        };
        if needs_tex {
            let tex = Self::make_2d_texture(
                device,
                pixel_format,
                width,
                height,
                1,
                MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
            )?;
            self.offscreen_target = Some((width, height, pixel_format, tex));
        }
        let byte_len = (width as usize) * (height as usize) * 4;
        let needs_buf = match &self.readback_buffer {
            Some((cap, _)) => *cap < byte_len,
            None => true,
        };
        if needs_buf {
            let buf = device
                .inner()
                .newBufferWithLength_options(
                    byte_len.max(1) as NSUInteger,
                    MTLResourceOptions::StorageModeShared,
                )
                .ok_or_else(|| {
                    RendererError::VulkanError("readback MTLBuffer allocation failed".to_string())
                })?;
            self.readback_buffer = Some((byte_len.max(1), buf));
        }
        Ok((
            pixel_format,
            self.offscreen_target.as_ref().unwrap().3.clone(),
            self.readback_buffer.as_ref().unwrap().1.clone(),
        ))
    }
}
