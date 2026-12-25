#![cfg(all(feature = "native-gpu", not(target_arch = "wasm32")))]

use quick3d::camera::Camera;
use quick3d::display::Display;
use quick3d::renderer::Renderer;
use quick3d::scene::Scene;
use quick3d::shader::Shader;

fn main() {
    let display = match Display::new(320, 240, "quick3d-shadows-toggle", false) {
        Ok(display) => display,
        Err(err) => {
            eprintln!("skipping shadows toggle GPU test: {err}");
            return;
        }
    };

    let scene = Scene::from_compressed_binary_file("test.bin.gz".to_string())
        .expect("load bundled test.bin.gz");
    let renderer = Renderer::new(&display, scene).expect("create renderer");
    let shader = Shader::default_vulkan().expect("default Vulkan shader");
    let camera = Camera::new(320.0, 240.0);

    assert!(renderer.is_shadows_enabled());
    renderer
        .render(&display, &shader, &camera)
        .expect("first shadowed frame");
    assert!(
        renderer.stats().shadow_pass_rendered,
        "default-enabled shadows should render the shadow pass on the first dirty frame"
    );

    renderer.set_shadows_enabled(false);
    assert!(!renderer.is_shadows_enabled());
    renderer
        .render(&display, &shader, &camera)
        .expect("unshadowed frame");
    assert!(
        !renderer.stats().shadow_pass_rendered,
        "disabled shadows must skip the shadow pass"
    );

    renderer.set_shadows_enabled(true);
    assert!(renderer.is_shadows_enabled());
    renderer
        .render(&display, &shader, &camera)
        .expect("restored shadowed frame");
    assert!(
        renderer.stats().shadow_pass_rendered,
        "re-enabling shadows must mark the map dirty and restore the shadow pass"
    );

    println!("PASS: shadows toggle skips and restores the shadow pass");
}
