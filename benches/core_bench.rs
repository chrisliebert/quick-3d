// Copyright (C) 2016-2026 Chris Liebert
// Headless core benchmarks (zero external dev-dependencies; run with `cargo bench --bench core_bench`).

use std::cell::RefCell;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use frustum_query::frustum::Frustum;
use glam::{Mat4, Vec3};
use quick3d::common::{Material, Mesh, Vertex8f32};
use quick3d::dbloader::decode_image_bytes;
use quick3d::objloader::load_obj_scene;
use quick3d::scene::Scene;
use quick3d::scenegraph::{CullBvh, CullScratch, SceneGraph};

fn bench<F: FnMut()>(name: &str, iterations: u32, mut f: F) {
    // Warmup
    f();
    let start = Instant::now();
    for _ in 0..iterations {
        f();
    }
    let elapsed = start.elapsed();
    let avg = elapsed / iterations;
    println!(
        "{name:<42} {iterations:>6} iters | total {:>8.2} ms | avg {:>8.3} us",
        elapsed.as_secs_f64() * 1000.0,
        avg.as_secs_f64() * 1_000_000.0
    );
    black_box(elapsed);
}

fn build_synthetic_scene(count: usize) -> Scene {
    let tri = vec![
        Vertex8f32::from_f64(-0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        Vertex8f32::from_f64(0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
        Vertex8f32::from_f64(0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0),
    ];
    let mut meshes = Vec::with_capacity(count);
    let side = (count as f32).sqrt().ceil().max(1.0) as usize;
    for i in 0..count {
        let x = ((i % side) as f32 - side as f32 * 0.5) * 3.0;
        let z = ((i / side) as f32 - side as f32 * 0.5) * 3.0;
        meshes.push(Mesh {
            name: format!("mesh_{i}"),
            vertices: tri.clone(),
            indices: vec![0, 1, 2],
            material_index: 0,
            radius: 1.0,
            center: [0.0, 0.5, 0.0],
            matrix: RefCell::new(Mat4::from_translation(Vec3::new(x, 0.0, z))),
            lods: Vec::new(),
        });
    }
    Scene {
        materials: vec![Material::new("default", [0.8, 0.8, 0.8], "")],
        meshes,
        images: Vec::new(),
    }
}

fn main() {
    let overall_start = Instant::now();
    println!("quick-3d headless core benchmarks");
    println!("{:-<84}", "");

    if Path::new("test.bin.gz").is_file() {
        bench("scene.from_compressed_binary(test.bin.gz)", 20, || {
            let s = Scene::from_compressed_binary_file("test.bin.gz".to_string())
                .expect("load test.bin.gz");
            black_box(s.meshes.len());
        });
    }

    let synthetic = build_synthetic_scene(500);
    let q3d2_path = std::env::temp_dir().join("quick3d_core_bench.q3d2.bin");
    let q3d2_str = q3d2_path.to_string_lossy().into_owned();
    let mut f = fs::File::create(&q3d2_path).expect("create q3d2 bench file");
    synthetic.write_q3d2(&mut f).expect("write q3d2 bench file");
    drop(f);
    bench("scene.write_q3d2(500 meshes)", 50, || {
        let mut out = fs::File::create(&q3d2_path).expect("create q3d2");
        synthetic.write_q3d2(&mut out).expect("write q3d2");
    });
    bench("scene.from_binary_file(q3d2, 500)", 50, || {
        let s = Scene::from_binary_file(q3d2_str.clone()).expect("read q3d2");
        black_box(s.meshes.len());
    });
    let _ = fs::remove_file(&q3d2_path);

    let tracked_obj = Path::new("ffi/Lua/models/test.obj");
    if tracked_obj.is_file() {
        bench("objloader.load_obj_scene(test.obj)", 30, || {
            let s = load_obj_scene(tracked_obj).expect("load test.obj");
            black_box(s.meshes.len());
        });
    }

    let mut graph = SceneGraph::from_scene(&synthetic);
    bench("scenegraph.from_scene(500 meshes)", 200, || {
        let g = SceneGraph::from_scene(&synthetic);
        black_box(g.nodes().len());
    });
    bench("scenegraph.compute_scene_bounds(500)", 1000, || {
        black_box(graph.compute_scene_bounds());
    });

    let mut bvh = CullBvh::build(&graph, 16);
    bench("cull_bvh.build(500 meshes, leaf=16)", 200, || {
        let b = CullBvh::build(&graph, 16);
        black_box(b.is_dirty());
    });

    let view = Mat4::look_at_rh(Vec3::new(0.0, 18.0, 36.0), Vec3::ZERO, Vec3::Y);
    let proj = Mat4::perspective_rh_gl(45f32.to_radians(), 16.0 / 9.0, 0.1, 200.0);
    let frustum = Frustum::from_modelview_and_projection_2d(
        &view.to_cols_array_2d(),
        &proj.to_cols_array_2d(),
    );
    let mut scratch = CullScratch::default();
    let mut visible = Vec::with_capacity(500);
    bench("cull_bvh.collect_visible_into(500)", 5000, || {
        bvh.collect_visible_into(&graph, &frustum, &mut scratch, &mut visible);
        black_box(visible.len());
    });

    let mut step = 0.0f32;
    bench("cull_bvh.update_mesh_bounds(1 mesh)", 5000, || {
        step += 0.01;
        let sphere = graph
            .sync_mesh_matrix(
                0,
                Mat4::from_translation(Vec3::new(step.sin() * 5.0, 0.0, 0.0)),
            )
            .expect("sync mesh 0");
        black_box(bvh.update_mesh_bounds(0, sphere));
    });

    let png_path = Path::new("ffi/Lua/textures/debug.png");
    if png_path.is_file() {
        let bytes = fs::read(png_path).expect("read debug.png");
        bench("dbloader.decode_image_bytes(debug.png)", 200, || {
            let img = decode_image_bytes("debug.png", &bytes).expect("decode debug.png");
            black_box(img.width());
        });
    }

    let total: Duration = overall_start.elapsed();
    println!("{:-<84}", "");
    println!("completed in {:.2} s", total.as_secs_f64());
}
