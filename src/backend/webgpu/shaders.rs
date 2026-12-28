// Copyright (C) 2016-2026 Chris Liebert
//! WGSL shader registry and `naga` validation pipeline (`B-161`).
//!
//! Covers every non-RT shader in `shaders/*.{vert,frag,comp}` (excluding
//! `vulkan_rt.frag` and `gi_probe_update_rt.comp`).

/// Ordered inventory of all 23 non-RT WGSL shaders bundled with `quick-3d`.
pub const WGSL_SHADERS: &[(&str, &str)] = &[
    (
        "vulkan.vert",
        include_str!("../../../shaders/wgsl/vulkan.vert.wgsl"),
    ),
    (
        "vulkan.frag",
        include_str!("../../../shaders/wgsl/vulkan.frag.wgsl"),
    ),
    (
        "vulkan_oit.frag",
        include_str!("../../../shaders/wgsl/vulkan_oit.frag.wgsl"),
    ),
    (
        "vulkan_shadow_depth.vert",
        include_str!("../../../shaders/wgsl/vulkan_shadow_depth.vert.wgsl"),
    ),
    (
        "skybox.vert",
        include_str!("../../../shaders/wgsl/skybox.vert.wgsl"),
    ),
    (
        "skybox.frag",
        include_str!("../../../shaders/wgsl/skybox.frag.wgsl"),
    ),
    (
        "overlay.vert",
        include_str!("../../../shaders/wgsl/overlay.vert.wgsl"),
    ),
    (
        "overlay.frag",
        include_str!("../../../shaders/wgsl/overlay.frag.wgsl"),
    ),
    (
        "particle.vert",
        include_str!("../../../shaders/wgsl/particle.vert.wgsl"),
    ),
    (
        "particle.frag",
        include_str!("../../../shaders/wgsl/particle.frag.wgsl"),
    ),
    (
        "bloom_blur.comp",
        include_str!("../../../shaders/wgsl/bloom_blur.comp.wgsl"),
    ),
    (
        "bloom_downsample.comp",
        include_str!("../../../shaders/wgsl/bloom_downsample.comp.wgsl"),
    ),
    (
        "fxaa.comp",
        include_str!("../../../shaders/wgsl/fxaa.comp.wgsl"),
    ),
    (
        "gi_probe_update.comp",
        include_str!("../../../shaders/wgsl/gi_probe_update.comp.wgsl"),
    ),
    (
        "gpu_frustum_cull.comp",
        include_str!("../../../shaders/wgsl/gpu_frustum_cull.comp.wgsl"),
    ),
    (
        "hiz_downsample.comp",
        include_str!("../../../shaders/wgsl/hiz_downsample.comp.wgsl"),
    ),
    (
        "particle_update.comp",
        include_str!("../../../shaders/wgsl/particle_update.comp.wgsl"),
    ),
    (
        "post_composite.comp",
        include_str!("../../../shaders/wgsl/post_composite.comp.wgsl"),
    ),
    (
        "post_dof.comp",
        include_str!("../../../shaders/wgsl/post_dof.comp.wgsl"),
    ),
    (
        "post_lut.comp",
        include_str!("../../../shaders/wgsl/post_lut.comp.wgsl"),
    ),
    (
        "post_motion_blur.comp",
        include_str!("../../../shaders/wgsl/post_motion_blur.comp.wgsl"),
    ),
    (
        "ssao.comp",
        include_str!("../../../shaders/wgsl/ssao.comp.wgsl"),
    ),
    (
        "vulkan_light_cull.comp",
        include_str!("../../../shaders/wgsl/vulkan_light_cull.comp.wgsl"),
    ),
];

/// Return all bundled non-RT WGSL `(shader_name, wgsl_source)` pairs.
#[inline]
#[must_use]
pub fn wgsl_shader_sources() -> &'static [(&'static str, &'static str)] {
    WGSL_SHADERS
}

/// Look up a bundled WGSL shader source by its base name (e.g. `"vulkan.frag"`).
#[must_use]
pub fn wgsl_shader_source(name: &str) -> Option<&'static str> {
    WGSL_SHADERS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, src)| *src)
}

/// Parse and validate a single WGSL source string with `naga::valid::Validator`.
pub fn validate_wgsl_module(name: &str, source: &str) -> Result<naga::valid::ModuleInfo, String> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|err| format!("WGSL parse failed for {name}: {}", err.emit_to_string(source)))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    );
    validator
        .validate(&module)
        .map_err(|err| format!("WGSL validation failed for {name}: {}", err.emit_to_string(source)))
}

/// Validate every non-RT WGSL shader module with `naga` using `ValidationFlags::all()`
/// and core WebGPU `Capabilities::default()`.
///
/// Returns the number of validated modules on success, or an error describing all failures.
pub fn validate_all_wgsl() -> Result<usize, String> {
    let mut failures = Vec::new();
    for &(name, src) in WGSL_SHADERS {
        if let Err(err) = validate_wgsl_module(name, src) {
            failures.push(err);
        }
    }
    if failures.is_empty() {
        Ok(WGSL_SHADERS.len())
    } else {
        Err(failures.join("\n\n"))
    }
}

/// Convenience helper returning the core lit vertex WGSL source (`vulkan.vert.wgsl`).
#[inline]
#[must_use]
pub fn lit_vertex_wgsl() -> &'static str {
    include_str!("../../../shaders/wgsl/vulkan.vert.wgsl")
}

/// Convenience helper returning the core lit fragment WGSL source (`vulkan.frag.wgsl`).
#[inline]
#[must_use]
pub fn lit_fragment_wgsl() -> &'static str {
    include_str!("../../../shaders/wgsl/vulkan.frag.wgsl")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;

    #[test]
    fn test_all_wgsl_shaders_validate_with_naga() {
        let count = validate_all_wgsl().unwrap_or_else(|e| panic!("WGSL validation errors:\n{e}"));
        assert_eq!(count, 23, "expected all 23 non-RT WGSL shaders");
    }

    #[test]
    fn test_wgsl_inventory_matches_non_rt_glsl_shaders() {
        let shaders_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        let excluded: BTreeSet<&str> = ["vulkan_rt.frag", "gi_probe_update_rt.comp"]
            .into_iter()
            .collect();
        let mut glsl_non_rt = BTreeSet::new();
        for entry in fs::read_dir(&shaders_dir).expect("read shaders/") {
            let path = entry.expect("dir entry").path();
            if !path.is_file() {
                continue;
            }
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if matches!(ext, "vert" | "frag" | "comp") {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap();
                if !excluded.contains(name) {
                    glsl_non_rt.insert(name.to_string());
                }
            }
        }
        let wgsl_names: BTreeSet<String> =
            WGSL_SHADERS.iter().map(|(n, _)| (*n).to_string()).collect();
        assert_eq!(
            wgsl_names, glsl_non_rt,
            "WGSL shader registry must match every non-RT shader in shaders/"
        );
    }

    #[test]
    fn test_wgsl_uses_max_four_bind_groups() {
        for &(name, src) in WGSL_SHADERS {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("parse {name}: {}", e.emit_to_string(src)));
            for (_, var) in module.global_variables.iter() {
                if let Some(binding) = &var.binding {
                    assert!(
                        binding.group < 4,
                        "{name} uses @group({}) which exceeds core WebGPU max_bind_groups (4)",
                        binding.group
                    );
                }
            }
        }
    }
}
