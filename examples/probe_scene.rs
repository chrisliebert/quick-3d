// Temporary diagnostic probe: load a scene and print mesh bounds + first-frame stats.
fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "test.bin.gz".into());
    let scene = quick3d::scene::Scene::from_compressed_binary_file(path.clone())
        .unwrap_or_else(|e| panic!("load {path}: {e:?}"));
    println!("meshes: {}", scene.meshes.len());
    for (i, m) in scene.meshes.iter().enumerate() {
        let verts = &m.vertices;
        if verts.is_empty() {
            println!("  mesh[{i}] '{}' EMPTY", m.name);
            continue;
        }
        let mut mn = [f32::MAX; 3];
        let mut mx = [f32::MIN; 3];
        for v in verts {
            for k in 0..3 {
                mn[k] = mn[k].min(v.position[k]);
                mx[k] = mx[k].max(v.position[k]);
            }
        }
        println!(
            "  mesh[{i}] '{}' verts={} x:[{:.2},{:.2}] y:[{:.2},{:.2}] z:[{:.2},{:.2}]",
            m.name,
            verts.len(),
            mn[0],
            mx[0],
            mn[1],
            mx[1],
            mn[2],
            mx[2]
        );
    }
}
