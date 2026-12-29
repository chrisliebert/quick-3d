// Copyright (C) 2016-2026 Chris Liebert
//! Core WebGPU PBR graphics pipeline, bind-group layouts, depth/MSAA targets, and draw planning (`B-162`).

use std::collections::HashMap;

use crate::backend::webgpu::resources::WebGpuMaterialUniforms;
use crate::backend::webgpu::shaders;
use crate::common::{AlphaMode, VertexPbr};

/// Pipeline specialization key for the core lit PBR pass.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct LitPipelineKey {
    pub cull_backface: bool,
    pub alpha_blend: bool,
    pub sample_count: u32,
    pub color_format: wgpu::TextureFormat,
}

impl LitPipelineKey {
    /// Derive the pipeline key matching a mesh's `AlphaMode` and `double_sided` flag.
    #[inline]
    #[must_use]
    pub fn for_mesh(
        alpha_mode: AlphaMode,
        double_sided: bool,
        sample_count: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let is_blend = matches!(alpha_mode, AlphaMode::Blend);
        let cull_backface = !double_sided && matches!(alpha_mode, AlphaMode::Opaque);
        Self {
            cull_backface,
            alpha_blend: is_blend,
            sample_count,
            color_format,
        }
    }
}

/// Shared layouts, compiled WGSL modules, and cached PBR pipelines.
pub struct LitPipelineCache {
    pub frame_bgl: wgpu::BindGroupLayout,
    pub material_bgl: wgpu::BindGroupLayout,
    pub lighting_bgl: wgpu::BindGroupLayout,
    pub extra_bgl: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    vert_module: wgpu::ShaderModule,
    frag_module: wgpu::ShaderModule,
    pipelines: HashMap<LitPipelineKey, wgpu::RenderPipeline>,
}

impl LitPipelineCache {
    /// Build bind group layouts, pipeline layout, and compile the core lit WGSL modules.
    ///
    /// When `cube_array_supported` is `false` (downlevel/WebGL2 adapters missing
    /// `DownlevelFlags::CUBE_ARRAY_TEXTURES` or local-shadow capacity `0`), `@group(2) @binding(8)`
    /// uses a `Cube` view dimension instead of `CubeArray`.
    /// Note: `shaders/wgsl/vulkan.frag.wgsl` currently declares `texture_depth_cube_array` and
    /// 7 read-only storage buffers; a full UBO-only, non-`CubeArray` downlevel WebGL2 fragment
    /// shader variant requires a separate follow-up task.
    pub fn new(device: &wgpu::Device, cube_array_supported: bool) -> Self {
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-frame-bgl"),
            entries: &[
                // @binding(0): FrameUniforms
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(1): DrawUniforms (dynamic offset per draw)
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(2): skybox cubemap
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                // @binding(3): skybox sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let mut mat_entries = Vec::with_capacity(10);
        mat_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: core::num::NonZeroU64::new(
                    std::mem::size_of::<WebGpuMaterialUniforms>() as u64,
                ),
            },
            count: None,
        });
        for b in 1..=8u32 {
            mat_entries.push(wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
        }
        mat_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 9,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });

        let material_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-material-bgl"),
            entries: &mat_entries,
        });

        let lighting_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-lighting-bgl"),
            entries: &[
                // @binding(0): lights SSBO
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(1): cluster_grid SSBO
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(2): cluster_indices SSBO
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(3): decals SSBO
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(4): decal_cluster_grid SSBO
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(5): decal_cluster_indices SSBO
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(6): 3-cascade CSM Depth32Float 2D array
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                // @binding(7): PCF comparison sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                // @binding(8): local-light Depth32Float cube array (falls back to Cube on downlevel)
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: if cube_array_supported {
                            wgpu::TextureViewDimension::CubeArray
                        } else {
                            wgpu::TextureViewDimension::Cube
                        },
                        multisampled: false,
                    },
                    count: None,
                },
                // @binding(9): active baked reflection probe cubemap (PCC)
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                // @binding(10): previous-frame color history (SSR / transmission)
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // @binding(11): previous-frame depth history (SSR via textureLoad)
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        // @group(3): GPU skinning, morph targets (VERTEX) + SH L2 GI probe volume (FRAGMENT).
        // Vertex SSBOs: 4/8; Fragment SSBOs: 6 (@group(2)) + 1 (@group(3)) = 7/8 core limit.
        let extra_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-extra-bgl"),
            entries: &[
                // @binding(0): skin_matrices SSBO
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(1): skin_influences SSBO
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(2): morph_params uniform (dynamic offset per draw)
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(3): morph_deltas SSBO
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(4): morph_weights SSBO
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(5): gi_ubo uniform
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(6): gi_probes SH L2 SSBO (7th fragment SSBO)
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quick3d-webgpu-lit-layout"),
            bind_group_layouts: &[
                Some(&frame_bgl),
                Some(&material_bgl),
                Some(&lighting_bgl),
                Some(&extra_bgl),
            ],
            immediate_size: 0,
        });

        let vert_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-vulkan-vert"),
            source: wgpu::ShaderSource::Wgsl(shaders::lit_vertex_wgsl().into()),
        });
        let frag_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-vulkan-frag"),
            source: wgpu::ShaderSource::Wgsl(shaders::lit_fragment_wgsl().into()),
        });

        Self {
            frame_bgl,
            material_bgl,
            lighting_bgl,
            extra_bgl,
            pipeline_layout,
            vert_module,
            frag_module,
            pipelines: HashMap::new(),
        }
    }

    /// Fetch or lazily build the render pipeline for `key`.
    pub fn get_or_create(
        &mut self,
        device: &wgpu::Device,
        key: LitPipelineKey,
    ) -> &wgpu::RenderPipeline {
        self.pipelines.entry(key).or_insert_with(|| {
            const VERTEX_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x3,
                2 => Float32x2,
                3 => Float32x4,
            ];
            const INSTANCE_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
                4 => Float32x4,
                5 => Float32x4,
                6 => Float32x4,
                7 => Float32x4,
            ];

            let blend = if key.alpha_blend {
                Some(wgpu::BlendState::ALPHA_BLENDING)
            } else {
                None
            };
            let cull_mode = if key.cull_backface {
                Some(wgpu::Face::Back)
            } else {
                None
            };

            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("quick3d-webgpu-lit-pipeline"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.vert_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<VertexPbr>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &VERTEX_ATTRS,
                        }),
                        Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<[[f32; 4]; 4]>() as u64,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &INSTANCE_ATTRS,
                        }),
                    ],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(!key.alpha_blend),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: key.sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.frag_module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: key.color_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

/// Depth (`Depth32Float`) and optional MSAA resolve color targets sized to the active viewport.
pub struct FrameAttachments {
    pub width: u32,
    pub height: u32,
    pub sample_count: u32,
    pub color_format: wgpu::TextureFormat,
    pub depth_view: wgpu::TextureView,
    pub depth_texture: wgpu::Texture,
    pub msaa_color_view: Option<wgpu::TextureView>,
    _msaa_color_texture: Option<wgpu::Texture>,
}

impl FrameAttachments {
    /// Allocate depth and optional MSAA color attachments.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        sample_count: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let sc = sample_count.max(1);
        let depth_usage = if sc == 1 {
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING
        } else {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        };
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quick3d-webgpu-depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: sc,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: depth_usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let (msaa_color_texture, msaa_color_view) = if sc > 1 {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("quick3d-webgpu-msaa-color"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: sc,
                dimension: wgpu::TextureDimension::D2,
                format: color_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (Some(tex), Some(view))
        } else {
            (None, None)
        };

        Self {
            width: w,
            height: h,
            sample_count: sc,
            color_format,
            depth_view,
            depth_texture,
            msaa_color_view,
            _msaa_color_texture: msaa_color_texture,
        }
    }

    /// Returns `true` when existing attachments match the requested size, MSAA count, and format.
    #[inline]
    #[must_use]
    pub fn matches(
        &self,
        width: u32,
        height: u32,
        sample_count: u32,
        color_format: wgpu::TextureFormat,
    ) -> bool {
        self.width == width.max(1)
            && self.height == height.max(1)
            && self.sample_count == sample_count.max(1)
            && self.color_format == color_format
    }
}
