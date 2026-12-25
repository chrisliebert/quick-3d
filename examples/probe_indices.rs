fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "test.bin.gz".into());
    let scene = quick3d::scene::Scene::from_compressed_binary_file(path.clone())
        .unwrap_or_else(|e| panic!("load {path}: {e:?}"));
    for (i, m) in scene.meshes.iter().enumerate() {
        println!(
            "mesh[{i}] '{}' verts={} indices={}",
            m.name,
            m.vertices.len(),
            m.indices.len()
        );
    }
}
