#![cfg(all(feature = "native-gpu", not(target_arch = "wasm32")))]

use quick3d::camera::Camera;
use quick3d::display::Display;
use quick3d::renderer::Renderer;
use quick3d::scene::Scene;
use quick3d::shader::Shader;

fn skip(reason: impl std::fmt::Display) {
    eprintln!("skipping ray tracing toggle GPU test: {reason}");
}

fn main() {
    let display = match Display::new(320, 240, "quick3d-ray-tracing-toggle", false) {
        Ok(display) => display,
        Err(err) => {
            skip(err);
            return;
        }
    };

    let scene = match Scene::from_compressed_binary_file("test.bin.gz".to_string()) {
        Ok(scene) => scene,
        Err(err) => {
            skip(format!("{err:?}"));
            return;
        }
    };

    let renderer = match Renderer::new(&display, scene) {
        Ok(renderer) => renderer,
        Err(err) => {
            skip(format!("{err:?}"));
            return;
        }
    };

    let shader = Shader::default_vulkan().expect("default Vulkan shader");
    let camera = Camera::new(320.0, 240.0);

    assert!(
        !renderer.is_ray_tracing_enabled(),
        "ray tracing must default to disabled"
    );
    renderer
        .render(&display, &shader, &camera)
        .expect("raster frame");
    assert!(
        !renderer.stats().ray_tracing_active,
        "default-disabled ray tracing must keep the raster lit path"
    );

    renderer.set_ray_tracing_enabled(true);
    if renderer.is_ray_tracing_supported() {
        assert!(renderer.is_ray_tracing_enabled());
        renderer
            .render(&display, &shader, &camera)
            .expect("ray-traced frame");
        assert!(
            renderer.stats().ray_tracing_active,
            "supported hardware must report ray tracing active after enable"
        );

        renderer.set_ray_tracing_enabled(false);
        assert!(!renderer.is_ray_tracing_enabled());
        renderer
            .render(&display, &shader, &camera)
            .expect("restored raster frame");
        assert!(
            !renderer.stats().ray_tracing_active,
            "disabling ray tracing must restore the raster path"
        );
        println!("PASS: ray tracing toggle activates and restores the raster path");
    } else {
        assert!(
            !renderer.is_ray_tracing_enabled(),
            "unsupported devices must keep ray tracing disabled"
        );
        renderer
            .render(&display, &shader, &camera)
            .expect("unsupported raster frame");
        assert!(!renderer.stats().ray_tracing_active);
        println!("PASS: unsupported device keeps raster rendering with ray tracing disabled");
    }
}
