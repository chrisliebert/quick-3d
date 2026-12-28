// Copyright (C) 2016-2026 Chris Liebert
//! Mipmapped texture upload, fallback textures, cubemap upload, and sampler creation (`B-162`).

use crate::backend::BackendCapabilities;
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::{RendererError, SamplerConfig, TextureColorSpace};
#[cfg(target_arch = "wasm32")]
use crate::renderer_wasm::{RendererError, SamplerConfig, TextureColorSpace};

/// Compute the number of mip levels for a 2D texture of size `(width, height)`.
#[inline]
#[must_use]
pub fn mip_level_count(width: u32, height: u32) -> u32 {
    let max_dim = width.max(height).max(1);
    (u32::BITS - max_dim.leading_zeros()).max(1)
}

/// Generate a complete CPU RGBA8 mipmap chain via 2x2 box filtering.
///
/// Pure Rust and portable across native and `wasm32` (requires no blit render passes).
#[must_use]
pub fn generate_rgba8_mip_chain(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Vec<(u32, u32, Vec<u8>)> {
    let w0 = width.max(1);
    let h0 = height.max(1);
    let expected = (w0 as usize) * (h0 as usize) * 4;
    let mut base = Vec::with_capacity(expected);
    if rgba.len() >= expected {
        base.extend_from_slice(&rgba[..expected]);
    } else {
        base.extend_from_slice(rgba);
        base.resize(expected, 255);
    }

    let mut levels = vec![(w0, h0, base)];
    let mut cur_w = w0;
    let mut cur_h = h0;
    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let prev = &levels[levels.len() - 1].2;
        let mut next = vec![0u8; (next_w as usize) * (next_h as usize) * 4];
        for y in 0..next_h {
            let sy0 = (y * 2).min(cur_h - 1);
            let sy1 = (y * 2 + 1).min(cur_h - 1);
            for x in 0..next_w {
                let sx0 = (x * 2).min(cur_w - 1);
                let sx1 = (x * 2 + 1).min(cur_w - 1);
                let i00 = ((sy0 * cur_w + sx0) * 4) as usize;
                let i10 = ((sy0 * cur_w + sx1) * 4) as usize;
                let i01 = ((sy1 * cur_w + sx0) * 4) as usize;
                let i11 = ((sy1 * cur_w + sx1) * 4) as usize;
                let dst = ((y * next_w + x) * 4) as usize;
                for c in 0..4 {
                    let sum = prev[i00 + c] as u32
                        + prev[i10 + c] as u32
                        + prev[i01 + c] as u32
                        + prev[i11 + c] as u32;
                    next[dst + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        levels.push((next_w, next_h, next));
        cur_w = next_w;
        cur_h = next_h;
    }
    levels
}

/// GPU texture slot owned by [`super::WebGpuBackend`].
pub struct WebGpuTextureSlot {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub color_space: TextureColorSpace,
}

impl WebGpuTextureSlot {
    /// Upload an RGBA8 image with full CPU-generated mipmaps.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_rgba8(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        caps: &BackendCapabilities,
        label: &str,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<Self, RendererError> {
        let max_dim = caps.max_texture_dimension_2d.max(1);
        if width == 0 || height == 0 {
            return Err(RendererError::VulkanError(
                "WebGPU texture upload dimensions must be non-zero".to_string(),
            ));
        }
        if width > max_dim || height > max_dim {
            return Err(RendererError::VulkanError(format!(
                "texture {width}x{height} exceeds WebGPU max_texture_dimension_2d ({max_dim})"
            )));
        }

        let format = match color_space {
            TextureColorSpace::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            TextureColorSpace::Linear => wgpu::TextureFormat::Rgba8Unorm,
        };
        let chain = generate_rgba8_mip_chain(rgba, width, height);
        let mip_levels = chain.len() as u32;

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        for (mip, (mw, mh, data)) in chain.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mw * 4),
                    rows_per_image: Some(*mh),
                },
                wgpu::Extent3d {
                    width: *mw,
                    height: *mh,
                    depth_or_array_layers: 1,
                },
            );
        }

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Self {
            texture,
            view,
            width,
            height,
            mip_levels,
            color_space,
        })
    }

    /// Create a 1x1 solid RGBA8 fallback texture.
    pub fn solid_1x1(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        caps: &BackendCapabilities,
        label: &str,
        pixel: [u8; 4],
        color_space: TextureColorSpace,
    ) -> Result<Self, RendererError> {
        Self::upload_rgba8(device, queue, caps, label, &pixel, 1, 1, color_space)
    }
}

/// Upload a 6-face packed RGBA8 cubemap (`+X, -X, +Y, -Y, +Z, -Z`) with a
/// cosine-weighted prefiltered IBL mip chain (up to 6 roughness levels, `B-090`/`B-164`).
pub fn upload_cubemap_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: u32,
    packed_rgba: &[u8],
) -> Result<(wgpu::Texture, wgpu::TextureView, u32), RendererError> {
    let dim = size.max(1);
    let face_bytes = (dim as usize) * (dim as usize) * 4;
    if packed_rgba.len() < face_bytes * 6 {
        return Err(RendererError::VulkanError(format!(
            "cubemap payload too small: got {} bytes, need {}",
            packed_rgba.len(),
            face_bytes * 6
        )));
    }
    #[cfg(not(target_arch = "wasm32"))]
    let (mip_levels, ibl_chain) = {
        let m = crate::renderer::ibl_mip_count(dim);
        (m, crate::renderer::build_ibl_mip_chain(dim, packed_rgba, m))
    };
    #[cfg(target_arch = "wasm32")]
    let (mip_levels, ibl_chain) = {
        let m = crate::ibl::ibl_mip_count(dim);
        (m, crate::ibl::build_ibl_mip_chain(dim, packed_rgba, m))
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("quick3d-webgpu-skybox-cubemap"),
        size: wgpu::Extent3d {
            width: dim,
            height: dim,
            depth_or_array_layers: 6,
        },
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::Cube),
    });

    for (mip, level_bytes) in ibl_chain.iter().enumerate() {
        let mw = (dim >> mip).max(1);
        let level_face_bytes = (mw as usize) * (mw as usize) * 4;
        for face in 0..6u32 {
            let start = (face as usize) * level_face_bytes;
            let end = start + level_face_bytes;
            if end > level_bytes.len() {
                continue;
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip as u32,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: face,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &level_bytes[start..end],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mw * 4),
                    rows_per_image: Some(mw),
                },
                wgpu::Extent3d {
                    width: mw,
                    height: mw,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("quick3d-webgpu-skybox-view"),
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    });
    Ok((texture, view, mip_levels))
}

/// Create a 1x1 fallback skybox cubemap matching the coastal sky tint.
#[must_use]
pub fn create_default_cubemap(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView, u32) {
    let mut faces = Vec::with_capacity(6 * 4);
    for _ in 0..6 {
        faces.extend_from_slice(&[115u8, 187, 241, 255]);
    }
    upload_cubemap_rgba8(device, queue, 1, &faces).unwrap_or_else(|_| {
        // Unreachable for 1x1 valid 24-byte slice, kept panic-free as invariant fallback.
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quick3d-webgpu-skybox-fallback"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        (tex, view, 1)
    })
}

/// Build a repeating trilinear material sampler respecting `SamplerConfig` and backend limits.
#[must_use]
pub fn create_material_sampler(
    device: &wgpu::Device,
    config: SamplerConfig,
    caps: &BackendCapabilities,
) -> wgpu::Sampler {
    let clamped = config.clamp_to_limits(caps.max_anisotropy > 1.0, caps.max_anisotropy, 0.0);
    let anisotropy_clamp = (clamped.anisotropy.round() as u16).clamp(1, 16);
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("quick3d-webgpu-material-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        anisotropy_clamp,
        ..Default::default()
    })
}

/// Build a clamp-to-edge trilinear cubemap sampler for skybox/IBL sampling.
#[must_use]
pub fn create_skybox_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("quick3d-webgpu-skybox-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_rgba8_mip_chain_dimensions_and_average() {
        let pixels = vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ];
        let chain = generate_rgba8_mip_chain(&pixels, 2, 2);
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[0].0, 2);
        assert_eq!(chain[0].1, 2);
        assert_eq!(chain[1].0, 1);
        assert_eq!(chain[1].1, 1);
        assert_eq!(chain[1].2, vec![128, 128, 128, 255]);
    }
}
