// Copyright (C) 2016-2026 Chris Liebert

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use glam::{Mat4, Vec3};

use crate::common::{calculate_bounding_sphere, AlphaMode, ImageBlob, Material, Mesh, Vertex8f32};
use crate::scene::{Scene, SceneError};

const MODEL_DIR: &str = "models";
const TEXTURE_DIR: &str = "textures";

fn normalize_tex_ref(tex_ref: &str) -> String {
    let mut s = tex_ref.replace('\\', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_string();
    }
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("textures/") {
        s = s[9..].to_string();
    }
    s
}

fn sanitize_path_candidate(root: &Path, rel: &Path) -> Option<PathBuf> {
    if rel.is_absolute() {
        return None;
    }
    let mut clean = PathBuf::new();
    for comp in rel.components() {
        match comp {
            std::path::Component::Normal(p) => clean.push(p),
            std::path::Component::CurDir => {}
            _ => return None,
        }
    }
    if clean.as_os_str().is_empty() {
        return None;
    }
    Some(root.join(clean))
}

fn find_file_case_insensitive(dir: &Path, filename_lower: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_file_case_insensitive(&path, filename_lower) {
                return Some(found);
            }
        } else if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if name.to_ascii_lowercase() == filename_lower {
                return Some(path);
            }
        }
    }
    None
}

fn resolve_texture_path(tex_ref: &str, model_dir: &Path) -> Option<(String, PathBuf)> {
    let normalized = normalize_tex_ref(tex_ref);
    if normalized.is_empty() {
        return None;
    }

    let basename = Path::new(&normalized)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();

    let tex_roots = [
        Path::new(TEXTURE_DIR),
        Path::new("../sdlgl3-wavefront/textures"),
    ];
    let model_roots = [
        model_dir,
        Path::new(MODEL_DIR),
        Path::new("../sdlgl3-wavefront/models"),
    ];

    let candidates = [
        Path::new(&normalized),
        Path::new(&basename),
        Path::new(tex_ref),
    ];

    for root in tex_roots {
        if !root.is_dir() {
            continue;
        }
        for cand in &candidates {
            if let Some(full) = sanitize_path_candidate(root, cand) {
                if full.is_file() {
                    return Some((normalized.clone(), full));
                }
            }
        }
    }

    for root in model_roots {
        if !root.is_dir() {
            continue;
        }
        for cand in &candidates {
            if let Some(full) = sanitize_path_candidate(root, cand) {
                if full.is_file() {
                    return Some((normalized.clone(), full));
                }
            }
        }
    }

    if !basename.is_empty() {
        let lower = basename.to_ascii_lowercase();
        for root in tex_roots {
            if root.is_dir() {
                if let Some(found) = find_file_case_insensitive(root, &lower) {
                    return Some((normalized, found));
                }
            }
        }
    }

    None
}

fn derive_base_color_texture(source: &str) -> String {
    source
        .replace("_Roughness", "_BaseColor")
        .replace("_roughness", "_BaseColor")
        .replace(" Roughness", " BaseColor")
}

/// Strip duplicate ancillary PNG chunks (such as duplicate `iCCP` chunks) that strict
/// PNG decoders reject while keeping `IHDR`, `IDAT`, and `IEND` intact.
pub fn sanitize_png_bytes(bytes: &[u8]) -> Option<Vec<u8>> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 8 || &bytes[..8] != PNG_SIG {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len());
    out.extend_from_slice(PNG_SIG);
    let mut off = 8usize;
    let mut seen_iccp = false;
    let mut stripped = false;

    while off + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            as usize;
        let ctype = &bytes[off + 4..off + 8];
        let total = 12usize.checked_add(len)?;
        if off + total > bytes.len() {
            return None;
        }
        if ctype == b"iCCP" {
            if seen_iccp {
                stripped = true;
                off += total;
                continue;
            }
            seen_iccp = true;
        }
        out.extend_from_slice(&bytes[off..off + total]);
        off += total;
        if ctype == b"IEND" {
            break;
        }
    }

    if stripped {
        Some(out)
    } else {
        None
    }
}

/// Resolve a model path directly or under the repository's known model roots.
///
/// This checks the requested path, `models/`, and the sibling
/// `../sdlgl3-wavefront/models/` root. Returns `None` when no file exists.
pub fn resolve_model_path(requested: &Path) -> Option<PathBuf> {
    if requested.is_file() {
        return Some(requested.to_path_buf());
    }
    let file_part = requested.strip_prefix(MODEL_DIR).unwrap_or(requested);
    [
        Path::new(MODEL_DIR).join(file_part),
        Path::new("../sdlgl3-wavefront/models").join(file_part),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file())
}

fn compute_flat_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut normals = vec![[0.0f32, 0.0, 0.0]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let p0 = Vec3::from(positions[i0]);
        let p1 = Vec3::from(positions[i1]);
        let p2 = Vec3::from(positions[i2]);
        let n = (p1 - p0).cross(p2 - p0);
        for idx in [i0, i1, i2] {
            normals[idx][0] += n.x;
            normals[idx][1] += n.y;
            normals[idx][2] += n.z;
        }
    }
    for n in &mut normals {
        let v = Vec3::from(*n).normalize_or_zero();
        *n = if v.length_squared() > 0.0 {
            v.to_array()
        } else {
            [0.0, 1.0, 0.0]
        };
    }
    normals
}

fn parse_group_usemtl_map(obj_path: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Ok(contents) = fs::read_to_string(obj_path) else {
        return map;
    };
    let mut current_group = String::new();
    let mut current_usemtl = String::new();
    for raw_line in contents.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("o ").or_else(|| line.strip_prefix("g ")) {
            current_group = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("usemtl ") {
            current_usemtl = rest.trim().to_string();
            if !current_group.is_empty() && !current_usemtl.is_empty() {
                map.entry(current_group.clone())
                    .or_insert_with(|| current_usemtl.clone());
            }
        } else if line.starts_with("f ") && !current_group.is_empty() && !current_usemtl.is_empty()
        {
            map.entry(current_group.clone())
                .or_insert_with(|| current_usemtl.clone());
        }
    }
    map
}

/// Load a Wavefront `.obj` + `.mtl` file into a [`Scene`].
///
/// Faces are triangulated and unified to a single index. Missing normals are
/// generated and missing UVs become zero. Material support includes diffuse
/// color/maps, opacity, and selected roughness/metallic/normal-map conventions;
/// it is not a complete MTL implementation. Referenced texture files that
/// cannot be resolved are omitted rather than treated as fatal errors.
pub fn load_obj_scene(requested_path: impl AsRef<Path>) -> Result<Scene, SceneError> {
    let model_path = resolve_model_path(requested_path.as_ref()).ok_or_else(|| {
        SceneError::Format(format!(
            "Wavefront OBJ file not found: {}",
            requested_path.as_ref().display()
        ))
    })?;

    let model_dir = model_path.parent().unwrap_or_else(|| Path::new("."));
    let options = tobj::LoadOptions {
        triangulate: true,
        single_index: true,
        ..Default::default()
    };

    let (models, materials_res) = tobj::load_obj(&model_path, &options)
        .map_err(|e| SceneError::Format(format!("tobj error: {:?}", e)))?;
    let tobj_materials = materials_res.unwrap_or_default();

    let mut materials = Vec::with_capacity(tobj_materials.len() + 1);
    let mut images: Vec<ImageBlob> = Vec::new();
    let mut loaded_textures: HashMap<String, String> = HashMap::new();

    let mut load_tex_blob = |tex_ref: &str| -> Option<String> {
        let (norm_key, full_path) = resolve_texture_path(tex_ref, model_dir)?;
        if let Some(existing_key) = loaded_textures.get(&norm_key) {
            return Some(existing_key.clone());
        }
        const MAX_TEXTURE_FILE_BYTES: u64 = 256 * 1024 * 1024;
        if fs::metadata(&full_path)
            .map(|m| m.len() > MAX_TEXTURE_FILE_BYTES)
            .unwrap_or(true)
        {
            return None;
        }
        let raw_bytes = fs::read(&full_path).ok()?;
        let final_bytes = sanitize_png_bytes(&raw_bytes).unwrap_or(raw_bytes);
        images.push(ImageBlob {
            name: norm_key.clone(),
            image: final_bytes,
        });
        loaded_textures.insert(norm_key.clone(), norm_key.clone());
        Some(norm_key)
    };

    for m in &tobj_materials {
        let mut resolved_tex = String::new();

        if let Some(kd_tex) = m.diffuse_texture.as_deref() {
            if !kd_tex.is_empty() {
                if let Some(key) = load_tex_blob(kd_tex) {
                    resolved_tex = key;
                }
            }
        }

        if resolved_tex.is_empty() {
            let roughness_sources = [
                m.shininess_texture.as_deref(),
                m.unknown_param.get("map_Pr").map(|s| s.as_str()),
            ];
            for src_opt in roughness_sources.into_iter().flatten() {
                if src_opt.is_empty() {
                    continue;
                }
                let base_color = derive_base_color_texture(src_opt);
                if let Some(key) = load_tex_blob(&base_color) {
                    resolved_tex = key;
                    break;
                }
            }
        }

        if resolved_tex.is_empty() {
            let mat_lower = m.name.to_ascii_lowercase();
            let heuristic = if mat_lower.contains("chair_wood") || mat_lower.contains("woodsurface")
            {
                Some("cloth_ball/cracked_wood_plank_diffuse_xtm.jpg")
            } else if mat_lower.contains("chair_thickness") || mat_lower.contains("towel") {
                Some("cloth_ball/Striped_cotton_01_diffuse_xtm.png")
            } else if mat_lower.contains("water") {
                Some("water/top.jpg")
            } else if mat_lower == "white" {
                Some("bar/bar_Paint White_BaseColor.png")
            } else {
                None
            };
            if let Some(cand) = heuristic {
                if let Some(key) = load_tex_blob(cand) {
                    resolved_tex = key;
                }
            }
        }

        let normal_texname = m
            .normal_texture
            .as_deref()
            .or_else(|| m.unknown_param.get("map_Bump").map(|s| s.as_str()))
            .or_else(|| m.unknown_param.get("norm").map(|s| s.as_str()))
            .and_then(|ref_str| {
                if ref_str.is_empty() {
                    None
                } else {
                    load_tex_blob(ref_str)
                }
            })
            .unwrap_or_default();
        let roughness_texname = m
            .unknown_param
            .get("map_Pr")
            .map(|s| s.as_str())
            .or(m.shininess_texture.as_deref())
            .and_then(|ref_str| {
                if ref_str.is_empty() {
                    None
                } else {
                    load_tex_blob(ref_str)
                }
            })
            .unwrap_or_default();
        let metallic_texname = m
            .unknown_param
            .get("map_Pm")
            .map(|s| s.as_str())
            .and_then(|ref_str| {
                if ref_str.is_empty() {
                    None
                } else {
                    load_tex_blob(ref_str)
                }
            })
            .unwrap_or_default();
        let height_texname = m
            .unknown_param
            .get("disp")
            .map(|s| s.as_str())
            .or_else(|| m.unknown_param.get("map_Bump").map(|s| s.as_str()))
            .and_then(|ref_str| {
                if ref_str.is_empty() {
                    None
                } else {
                    load_tex_blob(ref_str)
                }
            })
            .unwrap_or_default();
        let emissive_texname = m
            .unknown_param
            .get("map_Ke")
            .or_else(|| m.unknown_param.get("map_ke"))
            .map(|s| s.as_str())
            .and_then(|ref_str| {
                if ref_str.is_empty() {
                    None
                } else {
                    load_tex_blob(ref_str)
                }
            })
            .unwrap_or_default();
        let ao_texname = m
            .unknown_param
            .get("map_AO")
            .or_else(|| m.unknown_param.get("map_ao"))
            .map(|s| s.as_str())
            .and_then(|ref_str| {
                if ref_str.is_empty() {
                    None
                } else {
                    load_tex_blob(ref_str)
                }
            })
            .unwrap_or_default();
        let emissive_factor = m
            .unknown_param
            .get("Ke")
            .or_else(|| m.unknown_param.get("ke"))
            .and_then(|s| {
                let mut parts = s.split_whitespace().filter_map(|p| p.parse::<f32>().ok());
                Some([parts.next()?, parts.next()?, parts.next()?])
            })
            .unwrap_or([0.0, 0.0, 0.0]);
        let unlit = m.illumination_model == Some(0);

        let opacity = m.dissolve.unwrap_or(1.0).clamp(0.0, 1.0);
        let alpha_mode = if opacity < 0.999 {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        };
        let roughness_factor = m
            .unknown_param
            .get("Pr")
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.85)
            .clamp(0.04, 1.0);
        let metallic_factor = resolve_metallic_factor(
            m.unknown_param.get("Pm").map(|s| s.as_str()),
            !metallic_texname.is_empty(),
        );

        let mut mat = Material::new(
            m.name.clone(),
            m.diffuse.unwrap_or([0.8, 0.8, 0.8]),
            resolved_tex,
        );
        mat.normal_texname = normal_texname;
        mat.roughness_texname = roughness_texname;
        mat.metallic_texname = metallic_texname;
        mat.height_texname = height_texname;
        mat.emissive_factor = emissive_factor;
        mat.emissive_texname = emissive_texname;
        mat.ao_texname = ao_texname;
        mat.unlit = unlit;
        mat.metallic_factor = metallic_factor;
        mat.roughness_factor = roughness_factor;
        mat.opacity = opacity;
        mat.alpha_mode = alpha_mode;
        materials.push(mat);
    }

    let default_mat_index = materials.len();
    materials.push(Material::new("__default__", [0.85, 0.80, 0.65], ""));

    let group_usemtl = if models.iter().any(|model| model.mesh.material_id.is_none()) {
        parse_group_usemtl_map(&model_path)
    } else {
        HashMap::new()
    };

    let mut meshes = Vec::with_capacity(models.len());
    for mut model in models {
        let m = &mut model.mesh;
        let num_verts = m.positions.len() / 3;
        if num_verts == 0 || m.indices.is_empty() {
            continue;
        }

        let positions: Vec<[f32; 3]> = m
            .positions
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();

        let fallback_normals = if m.normals.len() / 3 != num_verts {
            Some(compute_flat_normals(&positions, &m.indices))
        } else {
            None
        };

        let has_uvs = m.texcoords.len() / 2 == num_verts;
        let mut vertices = Vec::with_capacity(num_verts);
        for i in 0..num_verts {
            let normal = if let Some(ref fn_list) = fallback_normals {
                fn_list[i]
            } else {
                [m.normals[i * 3], m.normals[i * 3 + 1], m.normals[i * 3 + 2]]
            };
            let texcoord = if has_uvs {
                [m.texcoords[i * 2], m.texcoords[i * 2 + 1]]
            } else {
                [0.0, 0.0]
            };
            vertices.push(Vertex8f32 {
                position: positions[i],
                normal,
                texcoord,
            });
        }

        let sphere = calculate_bounding_sphere(&vertices);
        let material_index = m
            .material_id
            .filter(|&id| id < materials.len())
            .or_else(|| {
                let usemtl_ref = group_usemtl.get(&model.name)?;
                let norm = normalize_tex_ref(usemtl_ref);
                if let Some(existing) = materials.iter().position(|mat| {
                    mat.name == *usemtl_ref
                        || (!mat.diffuse_texname.is_empty() && mat.diffuse_texname == norm)
                }) {
                    return Some(existing);
                }
                let tex_key = load_tex_blob(usemtl_ref)?;
                let idx = materials.len();
                materials.push(Material::new(usemtl_ref.clone(), [0.8, 0.8, 0.8], tex_key));
                Some(idx)
            })
            .unwrap_or(default_mat_index);

        meshes.push(Mesh {
            name: model.name,
            vertices,
            indices: std::mem::take(&mut m.indices),
            lods: Vec::new(),
            material_index,
            radius: sphere.radius.max(0.05),
            center: sphere.center.to_array(),
            matrix: RefCell::new(Mat4::IDENTITY),
        });
    }

    if meshes.is_empty() {
        return Err(SceneError::Format(format!(
            "No geometry loaded from {}",
            model_path.display()
        )));
    }

    Ok(Scene {
        materials,
        meshes,
        images,
    })
}

/// Resolve an MTL material's metallic factor: explicit `Pm` values are honored
/// and clamped to `[0.0, 1.0]`; when `Pm` is absent, default to `1.0` if a
/// `map_Pm` metallic texture is bound so the texture isn't silently zeroed out,
/// or `0.0` otherwise.
#[inline]
pub(crate) fn resolve_metallic_factor(pm_param: Option<&str>, has_metallic_map: bool) -> f32 {
    let default_metallic = if has_metallic_map { 1.0 } else { 0.0 };
    pm_param
        .and_then(|s| s.trim().parse::<f32>().ok())
        .unwrap_or(default_metallic)
        .clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_resolve_metallic_factor_defaults() {
        assert_eq!(resolve_metallic_factor(None, false), 0.0);
        assert_eq!(resolve_metallic_factor(None, true), 1.0);
        assert_eq!(resolve_metallic_factor(Some("0.0"), true), 0.0);
        assert_eq!(resolve_metallic_factor(Some("0.65"), true), 0.65);
        assert_eq!(resolve_metallic_factor(Some("1.5"), false), 1.0);
        assert_eq!(resolve_metallic_factor(Some("invalid"), true), 1.0);
        assert_eq!(resolve_metallic_factor(Some("invalid"), false), 0.0);
    }

    #[test]
    fn test_obj_loader_defaults_metallic_factor_when_map_pm_present() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("quick3d_issue29_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        // Write a tiny valid 1x1 PNG so map_Pm resolves into scene.images.
        let img = image::RgbaImage::from_pixel(1, 1, image::Rgba([0, 0, 200, 255]));
        img.save(dir.join("metal.png")).unwrap();

        let mtl = "\
newmtl MappedDefault
Kd 0.8 0.8 0.8
map_Pm metal.png

newmtl MappedExplicitZero
Kd 0.8 0.8 0.8
Pm 0.0
map_Pm metal.png

newmtl PlainDielectric
Kd 0.8 0.8 0.8
";
        fs::write(dir.join("mat.mtl"), mtl).unwrap();

        let obj = "\
mtllib mat.mtl
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
vn 0 0 1
usemtl MappedDefault
f 1/1/1 2/2/1 3/3/1
usemtl MappedExplicitZero
f 1/1/1 2/2/1 3/3/1
usemtl PlainDielectric
f 1/1/1 2/2/1 3/3/1
";
        let obj_path = dir.join("tri.obj");
        fs::write(&obj_path, obj).unwrap();

        let scene = load_obj_scene(&obj_path).expect("load_obj_scene");
        let _ = fs::remove_dir_all(&dir);

        let mapped_default = scene
            .materials
            .iter()
            .find(|m| m.name == "MappedDefault")
            .unwrap();
        assert!(!mapped_default.metallic_texname.is_empty());
        assert_eq!(mapped_default.metallic_factor, 1.0);

        let mapped_zero = scene
            .materials
            .iter()
            .find(|m| m.name == "MappedExplicitZero")
            .unwrap();
        assert!(!mapped_zero.metallic_texname.is_empty());
        assert_eq!(mapped_zero.metallic_factor, 0.0);

        let plain = scene
            .materials
            .iter()
            .find(|m| m.name == "PlainDielectric")
            .unwrap();
        assert!(plain.metallic_texname.is_empty());
        assert_eq!(plain.metallic_factor, 0.0);
    }
}
