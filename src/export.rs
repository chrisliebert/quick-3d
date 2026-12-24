//! Feature-gated exporters from Quick3D scenes to common mesh formats.
//!
//! These exporters preserve triangle geometry and bake each mesh's model
//! matrix into the exported positions. Materials, textures, and scene hierarchy
//! are not represented by this first set of exporters.

#[cfg(feature = "format-3mf")]
use std::io;
#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
use std::io::Write;

use glam::Vec3;

use crate::common::Mesh;
use crate::scene::{Scene, SceneError};

type Triangle = [[f32; 3]; 3];

fn mesh_triangles(mesh: &Mesh) -> Result<Vec<Triangle>, SceneError> {
    let indices = &mesh.indices;
    let index_count = if indices.is_empty() {
        mesh.vertices.len()
    } else {
        indices.len()
    };
    if index_count % 3 != 0 {
        return Err(SceneError::Format(format!(
            "mesh {:?} does not contain complete triangles",
            mesh.name
        )));
    }

    let matrix = *mesh.matrix.borrow();
    let mut triangles = Vec::with_capacity(index_count / 3);
    for first in (0..index_count).step_by(3) {
        let mut triangle = [[0.0; 3]; 3];
        for corner in 0..3 {
            let vertex_index = if indices.is_empty() {
                first + corner
            } else {
                indices[first + corner] as usize
            };
            let vertex = mesh.vertices.get(vertex_index).ok_or_else(|| {
                SceneError::Format(format!(
                    "mesh {:?} index {} is out of bounds for {} vertices",
                    mesh.name,
                    vertex_index,
                    mesh.vertices.len()
                ))
            })?;
            let position = matrix.transform_point3(Vec3::from_array(vertex.position));
            if !position.is_finite() {
                return Err(SceneError::Format(format!(
                    "mesh {:?} contains a non-finite transformed position",
                    mesh.name
                )));
            }
            triangle[corner] = position.to_array();
        }
        triangles.push(triangle);
    }
    Ok(triangles)
}

fn scene_triangles(scene: &Scene) -> Result<Vec<Triangle>, SceneError> {
    let mut triangles = Vec::new();
    for mesh in &scene.meshes {
        triangles.extend(mesh_triangles(mesh)?);
    }
    if triangles.is_empty() {
        return Err(SceneError::Format(
            "scene contains no triangle geometry".to_string(),
        ));
    }
    Ok(triangles)
}

fn face_normal(triangle: &Triangle) -> Vec3 {
    let a = Vec3::from_array(triangle[0]);
    let b = Vec3::from_array(triangle[1]);
    let c = Vec3::from_array(triangle[2]);
    (b - a).cross(c - a).normalize_or_zero()
}

/// Write a scene as a binary STL mesh.
///
/// Mesh transforms are baked into positions. STL does not preserve materials,
/// textures, vertex normals, UVs, or scene hierarchy.
#[cfg(feature = "format-stl")]
pub fn export_stl<W: Write>(scene: &Scene, writer: &mut W) -> Result<(), SceneError> {
    let triangles = scene_triangles(scene)?;
    let stl_triangles: Vec<_> = triangles
        .iter()
        .map(|triangle| {
            let normal = face_normal(triangle).to_array();
            stl_io::Triangle {
                normal: stl_io::Normal::new(normal),
                vertices: triangle.map(stl_io::Vertex::new),
            }
        })
        .collect();
    stl_io::write_stl(writer, stl_triangles.iter())?;
    Ok(())
}

/// Write a scene as an ASCII PLY mesh with positions, flat face normals, and
/// triangle indices.
///
/// Mesh transforms are baked into positions. Vertices are duplicated per
/// triangle; materials, textures, UVs, and scene hierarchy are not preserved.
#[cfg(feature = "format-ply")]
pub fn export_ply<W: Write>(scene: &Scene, writer: &mut W) -> Result<(), SceneError> {
    use ply_rs_bw::ply::{
        Addable, DefaultElement, ElementDef, Encoding, Ply, Property, PropertyDef, PropertyType,
        ScalarType,
    };
    use ply_rs_bw::writer::Writer as PlyWriter;

    let triangles = scene_triangles(scene)?;
    let mut ply = Ply::<DefaultElement>::new();
    ply.header.encoding = Encoding::Ascii;

    let mut vertex_element = ElementDef::new("vertex".to_string());
    for name in ["x", "y", "z", "nx", "ny", "nz"] {
        vertex_element.properties.add(PropertyDef::new(
            name.to_string(),
            PropertyType::Scalar(ScalarType::Float),
        ));
    }
    ply.header.elements.add(vertex_element);

    let mut face_element = ElementDef::new("face".to_string());
    face_element.properties.add(PropertyDef::new(
        "vertex_indices".to_string(),
        PropertyType::List(ScalarType::UChar, ScalarType::Int),
    ));
    ply.header.elements.add(face_element);

    let mut vertices = Vec::with_capacity(triangles.len() * 3);
    let mut faces = Vec::with_capacity(triangles.len());
    for (triangle_index, triangle) in triangles.iter().enumerate() {
        let normal = face_normal(triangle).to_array();
        let first_vertex = triangle_index
            .checked_mul(3)
            .ok_or_else(|| SceneError::Format("PLY vertex count overflow".to_string()))?;
        let last_vertex = first_vertex
            .checked_add(2)
            .ok_or_else(|| SceneError::Format("PLY vertex count overflow".to_string()))?;
        let first_vertex = i32::try_from(first_vertex)
            .map_err(|_| SceneError::Format("PLY vertex index exceeds i32".to_string()))?;
        let last_vertex = i32::try_from(last_vertex)
            .map_err(|_| SceneError::Format("PLY vertex index exceeds i32".to_string()))?;

        for position in triangle {
            let mut vertex = DefaultElement::new();
            for (name, value) in ["x", "y", "z"].into_iter().zip(position) {
                vertex.insert(name.to_string(), Property::Float(*value));
            }
            for (name, value) in ["nx", "ny", "nz"].into_iter().zip(normal) {
                vertex.insert(name.to_string(), Property::Float(value));
            }
            vertices.push(vertex);
        }

        let mut face = DefaultElement::new();
        face.insert(
            "vertex_indices".to_string(),
            Property::ListInt(vec![first_vertex, first_vertex + 1, last_vertex]),
        );
        faces.push(face);
    }
    ply.payload.insert("vertex".to_string(), vertices);
    ply.payload.insert("face".to_string(), faces);
    PlyWriter::new().write_ply(writer, &mut ply)?;
    Ok(())
}

/// Write a scene as a 3MF package containing one object per non-empty mesh.
///
/// Mesh transforms are baked into positions. 3MF output uses the format's
/// default millimeter unit; materials, textures, UVs, and scene hierarchy are
/// not preserved.
#[cfg(feature = "format-3mf")]
pub fn export_3mf<W: Write + io::Seek>(scene: &Scene, writer: &mut W) -> Result<(), SceneError> {
    use threemf::model::{
        Build, Item, Mesh as ThreeMfMesh, Model, Object, Triangle as ThreeMfTriangle, Triangles,
        Vertex as ThreeMfVertex, Vertices,
    };

    let mut objects = Vec::new();
    let mut build_items = Vec::new();
    for mesh in &scene.meshes {
        let triangles = mesh_triangles(mesh)?;
        if triangles.is_empty() {
            continue;
        }

        let object_id = objects.len() + 1;
        let vertices: Vec<_> = triangles
            .iter()
            .flat_map(|triangle| {
                triangle.iter().map(|position| ThreeMfVertex {
                    x: f64::from(position[0]),
                    y: f64::from(position[1]),
                    z: f64::from(position[2]),
                })
            })
            .collect();
        let triangle_data = (0..triangles.len())
            .map(|index| {
                let first = index * 3;
                ThreeMfTriangle {
                    v1: first,
                    v2: first + 1,
                    v3: first + 2,
                }
            })
            .collect();

        objects.push(Object {
            id: object_id,
            partnumber: None,
            name: Some(mesh.name.clone()),
            pid: None,
            pindex: None,
            mesh: Some(ThreeMfMesh {
                vertices: Vertices { vertex: vertices },
                triangles: Triangles {
                    triangle: triangle_data,
                },
            }),
            components: None,
        });
        build_items.push(Item {
            objectid: object_id,
            transform: None,
            partnumber: None,
        });
    }
    if objects.is_empty() {
        return Err(SceneError::Format(
            "scene contains no triangle geometry".to_string(),
        ));
    }

    let mut model = Model::default();
    model.resources.object = objects;
    model.build = Build { item: build_items };
    threemf::write(writer, model)
        .map_err(|error| SceneError::Format(format!("3MF write error: {error:?}")))?;
    Ok(())
}
