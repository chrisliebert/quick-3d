#![cfg(all(feature = "native-gpu", not(target_arch = "wasm32")))]

use std::f64::consts::PI;

use glam::Vec3;
use quick3d::camera::{
    camera_aim, camera_look_at, camera_move_backward, camera_move_forward, camera_move_left,
    camera_move_right, camera_set_aspect, create_camera, free_camera, Camera,
};
use quick3d::input::{
    display_closed, events_empty, free_events, free_mouse, get_events, key_pressed, key_released,
    mouse_moved, mouse_pressed_left, mouse_pressed_right, mouse_released_left,
    mouse_released_right, EventBuffer, KeyCode,
};
use winit::dpi::PhysicalPosition;
use winit::event::{DeviceId, ElementState, MouseButton, WindowEvent};

fn aspect_of(camera: &Camera) -> f32 {
    camera.projection_matrix[1][1] / camera.projection_matrix[0][0]
}

#[test]
fn camera_new_defaults_and_projection() {
    let cam = Camera::new(800.0, 600.0);
    assert_eq!(cam.position, Vec3::new(0.0, 1.0, 0.0));
    assert!((cam.direction.length() - 1.0).abs() < 1e-5);
    assert!((cam.right.length() - 1.0).abs() < 1e-5);
    assert!((cam.up.length() - 1.0).abs() < 1e-5);
    assert_eq!(cam.pitch, 0.0);
    assert_eq!(cam.roll, 0.0);
    assert!((aspect_of(&cam) - 4.0 / 3.0).abs() < 1e-4);
    // 45-degree vertical FOV.
    assert!((cam.projection_matrix[1][1] - 2.4142135).abs() < 1e-4);
    for row in &cam.modelview_matrix {
        assert!(row.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn camera_set_aspect_handles_degenerate_and_extreme_sizes() {
    let cam = Camera::new(1280.0, 720.0);
    assert!((aspect_of(&cam) - 16.0 / 9.0).abs() < 1e-4);

    let wide = cam.set_aspect(2880.0, 720.0);
    assert!((aspect_of(&wide) - 4.0).abs() < 1e-4);
    // Original camera unchanged (returns a new camera).
    assert!((aspect_of(&cam) - 16.0 / 9.0).abs() < 1e-4);

    // Zero, negative, or non-finite sizes fall back to 16:9.
    for (w, h) in [
        (0.0, 600.0),
        (800.0, 0.0),
        (0.0, 0.0),
        (-800.0, 600.0),
        (800.0, -600.0),
        (f32::NAN, 600.0),
    ] {
        let fallback = cam.set_aspect(w, h);
        assert!(
            (aspect_of(&fallback) - 16.0 / 9.0).abs() < 1e-4,
            "size ({w}, {h}) should fall back to 16:9, got {}",
            aspect_of(&fallback)
        );
        assert!(fallback.projection_matrix.iter().flatten().all(|v| v.is_finite()));
    }

    // Extreme positive aspect stays finite.
    let extreme = cam.set_aspect(1.0e6, 1.0);
    assert!(extreme.projection_matrix.iter().flatten().all(|v| v.is_finite()));
    assert!(aspect_of(&extreme) > 1.0e5);
}

#[test]
fn camera_look_at_points_at_target() {
    let cam = Camera::look_at(800.0, 600.0, Vec3::new(5.0, 2.0, 5.0), Vec3::new(0.0, 2.0, 0.0));
    assert_eq!(cam.position, Vec3::new(5.0, 2.0, 5.0));
    let expected = (Vec3::new(0.0, 2.0, 0.0) - Vec3::new(5.0, 2.0, 5.0)).normalize();
    assert!(cam.direction.dot(expected) > 0.9999);
    assert!(cam.direction.is_finite());
    assert!((cam.up.length() - 1.0).abs() < 1e-4);
    assert!(cam.up.y > 0.0);
}

#[test]
fn camera_look_at_singular_and_parallel_targets() {
    // Singular: target == position falls back to -Z without NaN.
    let pos = Vec3::new(1.0, 2.0, 3.0);
    let cam = Camera::look_at(800.0, 600.0, pos, pos);
    assert!(cam.direction.is_finite());
    assert!((cam.direction.length() - 1.0).abs() < 1e-5);
    assert!(cam.modelview_matrix.iter().flatten().all(|v| v.is_finite()));

    // Straight up and straight down targets hit the pitch clamp but stay finite/unit.
    let up = Camera::look_at(800.0, 600.0, pos, pos + Vec3::Y * 10.0);
    assert!(up.pitch <= 1.55 + 1e-6);
    assert!(up.direction.is_finite());
    assert!((up.direction.length() - 1.0).abs() < 1e-4);
    assert!(up.modelview_matrix.iter().flatten().all(|v| v.is_finite()));

    let down = Camera::look_at(800.0, 600.0, pos, pos - Vec3::Y * 10.0);
    assert!(down.pitch >= -1.55 - 1e-6);
    assert!(down.direction.is_finite());
    assert!((down.direction.length() - 1.0).abs() < 1e-4);
    assert!(down.modelview_matrix.iter().flatten().all(|v| v.is_finite()));
}

#[test]
fn camera_aim_clamps_pitch_at_extremes() {
    let cam = Camera::new(800.0, 600.0);

    let up = cam.aim(0.0, 1.0e6);
    assert!((up.pitch - 1.55).abs() < 1e-9);
    assert!(up.direction.is_finite());
    assert!((up.direction.length() - 1.0).abs() < 1e-4);
    assert!(up.up.is_finite());
    assert!((up.up.length() - 1.0).abs() < 1e-4);
    assert!(up.modelview_matrix.iter().flatten().all(|v| v.is_finite()));

    let down = cam.aim(0.0, -1.0e6);
    assert!((down.pitch + 1.55).abs() < 1e-9);
    assert!(down.direction.is_finite());
    assert!((down.direction.length() - 1.0).abs() < 1e-4);
    assert!(down.up.is_finite());
    assert!((down.up.length() - 1.0).abs() < 1e-4);

    // Repeated aim calls keep clamping and yaw accumulates without bound.
    let mut c = cam.clone();
    for _ in 0..1000 {
        c = c.aim(10.0, 100.0);
    }
    assert!(c.pitch <= 1.55 + 1e-9);
    assert!(c.pitch >= -1.55 - 1e-9);
    assert!(c.direction.is_finite());
    assert!((c.direction.length() - 1.0).abs() < 1e-4);
    assert!(c.yaw.is_finite() && c.yaw > PI);

    // Negative yaw sweep.
    let mut c2 = cam.clone();
    for _ in 0..1000 {
        c2 = c2.aim(-10.0, -100.0);
    }
    assert!(c2.pitch >= -1.55 - 1e-9);
    assert!(c2.yaw.is_finite() && c2.yaw < 0.0);
}

#[test]
fn camera_movement_vectors() {
    let cam = Camera::new(800.0, 600.0);
    let fwd = cam.direction;

    let moved_fwd = cam.move_forward(2.0);
    assert!((moved_fwd.position - (cam.position + fwd * 2.0)).length() < 1e-5);
    assert_eq!(moved_fwd.direction, cam.direction);

    let moved_back = cam.move_backward(2.0);
    assert!((moved_back.position - (cam.position - fwd * 2.0)).length() < 1e-5);

    let round_trip = cam.move_forward(3.0).move_backward(3.0);
    assert!((round_trip.position - cam.position).length() < 1e-5);

    let right = cam.right;
    let moved_right = cam.move_right(1.5);
    assert!((moved_right.position - (cam.position + right * 1.5)).length() < 1e-5);

    let moved_left = cam.move_left(1.5);
    assert!((moved_left.position - (cam.position - right * 1.5)).length() < 1e-5);

    let lateral_round_trip = cam.move_right(4.0).move_left(4.0);
    assert!((lateral_round_trip.position - cam.position).length() < 1e-5);

    // Zero movement is a no-op for position.
    assert_eq!(cam.move_forward(0.0).position, cam.position);
    assert_eq!(cam.move_right(0.0).position, cam.position);
}

#[test]
fn ffi_camera_handle_lifecycle() {
    let handle = create_camera(800.0, 600.0);
    assert_ne!(handle, 0);
    // Handle is stable across mutation calls.
    assert_eq!(camera_set_aspect(handle, 1024.0, 768.0), handle);
    assert_eq!(camera_aim(handle, 25.0, 10.0), handle);
    assert_eq!(camera_move_forward(handle, 1.0), handle);
    assert_eq!(camera_move_backward(handle, 0.5), handle);
    assert_eq!(camera_move_left(handle, 0.25), handle);
    assert_eq!(camera_move_right(handle, 0.25), handle);
    assert_eq!(camera_set_aspect(handle, 0.0, 0.0), handle);

    free_camera(handle);
    // Double free and use-after-free are no-ops returning 0.
    free_camera(handle);
    assert_eq!(camera_aim(handle, 1.0, 1.0), 0);
    assert_eq!(camera_set_aspect(handle, 800.0, 600.0), 0);
    assert_eq!(camera_move_forward(handle, 1.0), 0);
    assert_eq!(camera_move_backward(handle, 1.0), 0);
    assert_eq!(camera_move_left(handle, 1.0), 0);
    assert_eq!(camera_move_right(handle, 1.0), 0);
}

#[test]
fn ffi_camera_invalid_handles_return_zero() {
    for bad in [0u64, 1, u64::MAX, 0xdead_beef, 1u64 << 60] {
        assert_eq!(camera_aim(bad, 1.0, 1.0), 0, "handle {bad}");
        assert_eq!(camera_set_aspect(bad, 800.0, 600.0), 0, "handle {bad}");
        assert_eq!(camera_move_forward(bad, 1.0), 0, "handle {bad}");
        assert_eq!(camera_move_backward(bad, 1.0), 0, "handle {bad}");
        assert_eq!(camera_move_left(bad, 1.0), 0, "handle {bad}");
        assert_eq!(camera_move_right(bad, 1.0), 0, "handle {bad}");
        free_camera(bad);
    }
}

#[test]
fn ffi_camera_look_at_creates_independent_handles() {
    let a = camera_look_at(800.0, 600.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0);
    let b = camera_look_at(800.0, 600.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0);
    assert_ne!(a, 0);
    assert_ne!(b, 0);
    assert_ne!(a, b);

    // Singular look_at through FFI is safe.
    let singular = camera_look_at(800.0, 600.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
    assert_ne!(singular, 0);
    assert_eq!(camera_aim(singular, 0.0, 0.0), singular);

    // Freeing one does not invalidate the other.
    free_camera(a);
    assert_eq!(camera_aim(a, 0.0, 0.0), 0);
    assert_eq!(camera_aim(b, 0.0, 0.0), b);
    free_camera(b);
    free_camera(singular);
}

#[test]
fn ffi_camera_handles_are_thread_local() {
    let handle = create_camera(800.0, 600.0);
    let result = std::thread::spawn(move || {
        // Handles are owned by the creating thread; foreign thread sees invalid handle.
        let aim = camera_aim(handle, 1.0, 1.0);
        let aspect = camera_set_aspect(handle, 800.0, 600.0);
        free_camera(handle);
        (aim, aspect)
    })
    .join()
    .expect("cross-thread camera calls must not panic");
    assert_eq!(result, (0, 0));
    // Original thread still owns its handle.
    assert_eq!(camera_aim(handle, 0.0, 0.0), handle);
    free_camera(handle);
}

#[test]
fn keycode_from_raw_round_trips_full_range() {
    let total = KeyCode::YEN as i32 + 1;
    assert_eq!(total, 149);
    for raw in 0..total {
        let kc = KeyCode::from_raw(raw).unwrap_or_else(|| panic!("raw {raw} should map"));
        assert_eq!(kc as i32, raw);
        assert_eq!(KeyCode::from_raw(kc as i32), Some(kc));
    }
    // Out-of-range and negative discriminants.
    assert_eq!(KeyCode::from_raw(-1), None);
    assert_eq!(KeyCode::from_raw(i32::MIN), None);
    assert_eq!(KeyCode::from_raw(total), None);
    assert_eq!(KeyCode::from_raw(total + 100), None);
    assert_eq!(KeyCode::from_raw(i32::MAX), None);
}

#[test]
fn keycode_get_enum_mappings() {
    assert_eq!(KeyCode::A.get_enum(), Some(winit::keyboard::KeyCode::KeyA));
    assert_eq!(KeyCode::W.get_enum(), Some(winit::keyboard::KeyCode::KeyW));
    assert_eq!(
        KeyCode::KEY1.get_enum(),
        Some(winit::keyboard::KeyCode::Digit1)
    );
    assert_eq!(
        KeyCode::ESCAPE.get_enum(),
        Some(winit::keyboard::KeyCode::Escape)
    );
    assert_eq!(
        KeyCode::YEN.get_enum(),
        Some(winit::keyboard::KeyCode::IntlYen)
    );

    // KeyCodes without a winit equivalent map to None rather than panicking.
    for unmapped in [
        KeyCode::ABNTC1,
        KeyCode::ABNTC2,
        KeyCode::AT,
        KeyCode::AX,
        KeyCode::CALCULATOR,
        KeyCode::COLON,
        KeyCode::KANJI,
        KeyCode::MAIL,
        KeyCode::MEDIASELECT,
        KeyCode::MYCOMPUTER,
        KeyCode::NAVIGATEFORWARD,
        KeyCode::NAVIGATEBACKWARD,
        KeyCode::STOP,
        KeyCode::SYSRQ,
        KeyCode::UNDERLINE,
        KeyCode::UNLABELED,
    ] {
        assert_eq!(unmapped.get_enum(), None, "{unmapped:?} should be unmapped");
    }

    // Every raw discriminant round-trips to a KeyCode, and most map to winit.
    let mut mapped = 0;
    for raw in 0..149 {
        let kc = KeyCode::from_raw(raw).unwrap();
        if kc.get_enum().is_some() {
            mapped += 1;
        }
    }
    assert_eq!(mapped, 149 - 16);
}

fn mouse_input(state: ElementState, button: MouseButton) -> WindowEvent {
    WindowEvent::MouseInput {
        device_id: DeviceId::dummy(),
        state,
        button,
    }
}

fn cursor_moved(x: f64, y: f64) -> WindowEvent {
    WindowEvent::CursorMoved {
        device_id: DeviceId::dummy(),
        position: PhysicalPosition::new(x, y),
    }
}

#[test]
fn event_buffer_empty_and_closed() {
    let empty = EventBuffer::from_events(Vec::new());
    assert!(empty.empty());
    assert!(!empty.closed());
    assert!(!empty.mouse_pressed_left());
    assert!(!empty.mouse_pressed_right());
    assert!(!empty.mouse_released_left());
    assert!(!empty.mouse_released_right());
    assert_eq!(empty.mouse_moved().x, 0);
    assert_eq!(empty.mouse_moved().y, 0);

    let closed = EventBuffer::from_events(vec![WindowEvent::CloseRequested]);
    assert!(closed.closed());
    assert!(!closed.empty());
    let destroyed = EventBuffer::from_events(vec![WindowEvent::Destroyed]);
    assert!(destroyed.closed());
}

#[test]
fn event_buffer_mouse_press_release_edge_cases() {
    // Left press only.
    let left_down = EventBuffer::from_events(vec![mouse_input(
        ElementState::Pressed,
        MouseButton::Left,
    )]);
    assert!(left_down.mouse_pressed_left());
    assert!(!left_down.mouse_released_left());
    assert!(!left_down.mouse_pressed_right());
    assert!(!left_down.mouse_released_right());

    // Left release only (no preceding press).
    let left_up = EventBuffer::from_events(vec![mouse_input(
        ElementState::Released,
        MouseButton::Left,
    )]);
    assert!(!left_up.mouse_pressed_left());
    assert!(left_up.mouse_released_left());

    // Press then release in one buffer: both flags set (sticky query semantics).
    let left_click = EventBuffer::from_events(vec![
        mouse_input(ElementState::Pressed, MouseButton::Left),
        mouse_input(ElementState::Released, MouseButton::Left),
    ]);
    assert!(left_click.mouse_pressed_left());
    assert!(left_click.mouse_released_left());
    assert!(!left_click.mouse_pressed_right());
    assert!(!left_click.mouse_released_right());

    // Right press and release.
    let right_click = EventBuffer::from_events(vec![
        mouse_input(ElementState::Pressed, MouseButton::Right),
        mouse_input(ElementState::Released, MouseButton::Right),
    ]);
    assert!(right_click.mouse_pressed_right());
    assert!(right_click.mouse_released_right());
    assert!(!right_click.mouse_pressed_left());
    assert!(!right_click.mouse_released_left());

    // Other mouse buttons do not leak into left/right queries.
    let other = EventBuffer::from_events(vec![
        mouse_input(ElementState::Pressed, MouseButton::Middle),
        mouse_input(ElementState::Released, MouseButton::Other(4)),
    ]);
    assert!(!other.mouse_pressed_left());
    assert!(!other.mouse_pressed_right());
    assert!(!other.mouse_released_left());
    assert!(!other.mouse_released_right());

    // Repeated presses remain true.
    let double_press = EventBuffer::from_events(vec![
        mouse_input(ElementState::Pressed, MouseButton::Left),
        mouse_input(ElementState::Pressed, MouseButton::Left),
    ]);
    assert!(double_press.mouse_pressed_left());
    assert!(!double_press.mouse_released_left());
}

#[test]
fn event_buffer_mouse_moved_uses_last_cursor_position() {
    let buf = EventBuffer::from_events(vec![cursor_moved(10.4, 20.6), cursor_moved(99.2, -3.7)]);
    let mouse = buf.mouse_moved();
    assert_eq!(mouse.x, 99);
    assert_eq!(mouse.y, -4);
    assert_eq!(buf.events().len(), 2);
}

#[test]
fn ffi_input_invalid_handles_are_safe() {
    for bad in [0u64, 1, u64::MAX, 0xdead_beef] {
        assert!(display_closed(bad));
        assert_eq!(get_events(bad), 0);
        assert!(events_empty(bad));
        assert!(!key_pressed(bad, KeyCode::A as i32));
        assert!(!key_released(bad, KeyCode::A as i32));
        assert_eq!(mouse_moved(bad), 0);
        assert!(!mouse_pressed_left(bad));
        assert!(!mouse_pressed_right(bad));
        assert!(!mouse_released_left(bad));
        assert!(!mouse_released_right(bad));
        free_events(bad);
        free_mouse(bad);
    }

    // Out-of-range keycode discriminants against a valid-looking handle are safe.
    for raw in [-1, 149, i32::MAX, i32::MIN] {
        assert!(!key_pressed(1, raw));
        assert!(!key_released(1, raw));
    }
}

#[test]
fn ffi_mouse_handle_queries_are_safe_on_invalid_handle() {
    use quick3d::input::{mouse_x, mouse_y};
    for bad in [0u64, 1, u64::MAX] {
        assert_eq!(mouse_x(bad), 0);
        assert_eq!(mouse_y(bad), 0);
    }
}
