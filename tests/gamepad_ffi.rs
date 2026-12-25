#![cfg(feature = "gamepad")]
//! Headless FFI tests for the optional `gamepad` module.
//!
//! These tests link against the static `libgamepad` library (`#[link(name = "gamepad")]`).
//! When that library is unavailable the test binary cannot link; the module is gated on the
//! `gamepad` feature so default `cargo test` is unaffected.

use std::mem::size_of;

use quick3d::gamepad::{
    gamepad_button_down, gamepad_button_released, gamepad_button_triggered, gamepad_init,
    gamepad_is_connected, gamepad_set_rumble, gamepad_shutdown, gamepad_stick_angle,
    gamepad_stick_dir, gamepad_stick_dir_triggered, gamepad_stick_length, gamepad_stick_norm_xy,
    gamepad_stick_xy, gamepad_trigger_down, gamepad_trigger_length, gamepad_trigger_released,
    gamepad_trigger_triggered, gamepad_trigger_value, gamepad_update, GAMEPAD_BOOL,
    GAMEPAD_BUTTON, GAMEPAD_DEVICE, GAMEPAD_STICK, GAMEPAD_STICKDIR, GAMEPAD_TRIGGER,
};

const ALL_DEVICES: [GAMEPAD_DEVICE; 4] = [
    GAMEPAD_DEVICE::GAMEPAD_0,
    GAMEPAD_DEVICE::GAMEPAD_1,
    GAMEPAD_DEVICE::GAMEPAD_2,
    GAMEPAD_DEVICE::GAMEPAD_3,
];

const ALL_BUTTONS: [GAMEPAD_BUTTON; 14] = [
    GAMEPAD_BUTTON::BUTTON_DPAD_UP,
    GAMEPAD_BUTTON::BUTTON_DPAD_DOWN,
    GAMEPAD_BUTTON::BUTTON_DPAD_LEFT,
    GAMEPAD_BUTTON::BUTTON_DPAD_RIGHT,
    GAMEPAD_BUTTON::BUTTON_START,
    GAMEPAD_BUTTON::BUTTON_BACK,
    GAMEPAD_BUTTON::BUTTON_LEFT_THUMB,
    GAMEPAD_BUTTON::BUTTON_RIGHT_THUMB,
    GAMEPAD_BUTTON::BUTTON_LEFT_SHOULDER,
    GAMEPAD_BUTTON::BUTTON_RIGHT_SHOULDER,
    GAMEPAD_BUTTON::BUTTON_A,
    GAMEPAD_BUTTON::BUTTON_B,
    GAMEPAD_BUTTON::BUTTON_X,
    GAMEPAD_BUTTON::BUTTON_Y,
];

const ALL_TRIGGERS: [GAMEPAD_TRIGGER; 2] =
    [GAMEPAD_TRIGGER::TRIGGER_LEFT, GAMEPAD_TRIGGER::TRIGGER_RIGHT];

const ALL_STICKS: [GAMEPAD_STICK; 2] = [GAMEPAD_STICK::STICK_LEFT, GAMEPAD_STICK::STICK_RIGHT];

const ALL_STICK_DIRS: [GAMEPAD_STICKDIR; 5] = [
    GAMEPAD_STICKDIR::STICKDIR_CENTER,
    GAMEPAD_STICKDIR::STICKDIR_UP,
    GAMEPAD_STICKDIR::STICKDIR_DOWN,
    GAMEPAD_STICKDIR::STICKDIR_LEFT,
    GAMEPAD_STICKDIR::STICKDIR_RIGHT,
];

#[test]
fn enum_discriminant_bounds() {
    assert_eq!(GAMEPAD_DEVICE::GAMEPAD_0 as i32, 0);
    assert_eq!(GAMEPAD_DEVICE::GAMEPAD_3 as i32, 3);
    assert_eq!(GAMEPAD_DEVICE::GAMEPAD_COUNT as i32, 4);
    assert_eq!(ALL_DEVICES.len(), GAMEPAD_DEVICE::GAMEPAD_COUNT as usize);

    assert_eq!(GAMEPAD_BUTTON::BUTTON_DPAD_UP as i32, 0);
    assert_eq!(GAMEPAD_BUTTON::BUTTON_Y as i32, 13);
    assert_eq!(GAMEPAD_BUTTON::BUTTON_COUNT as i32, 14);
    assert_eq!(ALL_BUTTONS.len(), GAMEPAD_BUTTON::BUTTON_COUNT as usize);

    assert_eq!(GAMEPAD_TRIGGER::TRIGGER_LEFT as i32, 0);
    assert_eq!(GAMEPAD_TRIGGER::TRIGGER_RIGHT as i32, 1);
    assert_eq!(GAMEPAD_TRIGGER::TRIGGER_COUNT as i32, 2);
    assert_eq!(ALL_TRIGGERS.len(), GAMEPAD_TRIGGER::TRIGGER_COUNT as usize);

    assert_eq!(GAMEPAD_STICK::STICK_LEFT as i32, 0);
    assert_eq!(GAMEPAD_STICK::STICK_RIGHT as i32, 1);
    assert_eq!(GAMEPAD_STICK::STICK_COUNT as i32, 2);
    assert_eq!(ALL_STICKS.len(), GAMEPAD_STICK::STICK_COUNT as usize);

    assert_eq!(GAMEPAD_STICKDIR::STICKDIR_CENTER as i32, 0);
    assert_eq!(GAMEPAD_STICKDIR::STICKDIR_RIGHT as i32, 4);
    assert_eq!(GAMEPAD_STICKDIR::STICKDIR_COUNT as i32, 5);
    assert_eq!(ALL_STICK_DIRS.len(), GAMEPAD_STICKDIR::STICKDIR_COUNT as usize);

    assert_eq!(GAMEPAD_BOOL::GAMEPAD_FALSE as i32, 0);
    assert_eq!(GAMEPAD_BOOL::GAMEPAD_TRUE as i32, 1);
}

#[test]
fn enums_use_c_int_representation() {
    // All gamepad enums are #[repr(C)] and passed across the C boundary by value.
    assert_eq!(size_of::<GAMEPAD_DEVICE>(), size_of::<libc::c_int>());
    assert_eq!(size_of::<GAMEPAD_BUTTON>(), size_of::<libc::c_int>());
    assert_eq!(size_of::<GAMEPAD_TRIGGER>(), size_of::<libc::c_int>());
    assert_eq!(size_of::<GAMEPAD_STICK>(), size_of::<libc::c_int>());
    assert_eq!(size_of::<GAMEPAD_STICKDIR>(), size_of::<libc::c_int>());
    assert_eq!(size_of::<GAMEPAD_BOOL>(), size_of::<libc::c_int>());
}

#[test]
fn init_update_shutdown_lifecycle_is_idempotent() {
    unsafe {
        gamepad_init();
        gamepad_update();
        // Double init / single shutdown, then double shutdown; none may panic.
        gamepad_init();
        gamepad_update();
        gamepad_shutdown();
        gamepad_shutdown();
    }
}

#[test]
fn queries_before_init_and_after_shutdown_do_not_panic() {
    unsafe {
        // Calls before init and after shutdown must remain memory-safe.
        for device in ALL_DEVICES {
            let _ = gamepad_is_connected(device);
            for button in ALL_BUTTONS {
                let _ = gamepad_button_down(device, button);
                let _ = gamepad_button_triggered(device, button);
                let _ = gamepad_button_released(device, button);
            }
            for trigger in ALL_TRIGGERS {
                let _ = gamepad_trigger_value(device, trigger);
                assert!(gamepad_trigger_length(device, trigger).is_finite());
                let _ = gamepad_trigger_down(device, trigger);
                let _ = gamepad_trigger_triggered(device, trigger);
                let _ = gamepad_trigger_released(device, trigger);
            }
            for stick in ALL_STICKS {
                let mut x: libc::c_int = 0;
                let mut y: libc::c_int = 0;
                gamepad_stick_xy(device, stick, &mut x, &mut y);
                let mut nx: libc::c_float = 0.0;
                let mut ny: libc::c_float = 0.0;
                gamepad_stick_norm_xy(device, stick, &mut nx, &mut ny);
                assert!(nx.is_finite() && ny.is_finite());
                assert!(gamepad_stick_length(device, stick).is_finite());
                assert!(gamepad_stick_angle(device, stick).is_finite());
                let dir = gamepad_stick_dir(device, stick);
                assert!((dir as i32) < GAMEPAD_STICKDIR::STICKDIR_COUNT as i32);
                for d in ALL_STICK_DIRS {
                    let _ = gamepad_stick_dir_triggered(device, stick, d);
                }
            }
        }
    }
}

#[test]
fn disconnected_devices_report_no_buttons_or_triggers() {
    unsafe {
        gamepad_init();
        gamepad_update();
        for device in ALL_DEVICES {
            if gamepad_is_connected(device) {
                continue;
            }
            for button in ALL_BUTTONS {
                assert!(!gamepad_button_down(device, button));
                assert!(!gamepad_button_triggered(device, button));
                assert!(!gamepad_button_released(device, button));
            }
            for trigger in ALL_TRIGGERS {
                assert!(!gamepad_trigger_down(device, trigger));
                assert!(!gamepad_trigger_triggered(device, trigger));
                assert!(!gamepad_trigger_released(device, trigger));
            }
        }
        gamepad_shutdown();
    }
}

#[test]
fn trigger_and_stick_values_are_normalized() {
    unsafe {
        gamepad_init();
        gamepad_update();
        for device in ALL_DEVICES {
            if !gamepad_is_connected(device) {
                continue;
            }
            for trigger in ALL_TRIGGERS {
                let length = gamepad_trigger_length(device, trigger);
                assert!((0.0..=1.0).contains(&length), "trigger length {length}");
                let raw = gamepad_trigger_value(device, trigger);
                assert!((0..=255).contains(&raw), "trigger raw value {raw}");
            }
            for stick in ALL_STICKS {
                let mut x: libc::c_int = 0;
                let mut y: libc::c_int = 0;
                gamepad_stick_xy(device, stick, &mut x, &mut y);
                let mut nx: libc::c_float = 0.0;
                let mut ny: libc::c_float = 0.0;
                gamepad_stick_norm_xy(device, stick, &mut nx, &mut ny);
                assert!((-1.0..=1.0).contains(&nx), "stick nx {nx}");
                assert!((-1.0..=1.0).contains(&ny), "stick ny {ny}");
                let length = gamepad_stick_length(device, stick);
                assert!((0.0..=1.0).contains(&length), "stick length {length}");
                let angle = gamepad_stick_angle(device, stick);
                assert!(angle.is_finite(), "stick angle {angle}");
                let dir = gamepad_stick_dir(device, stick);
                assert!((dir as i32) < GAMEPAD_STICKDIR::STICKDIR_COUNT as i32);
                for d in ALL_STICK_DIRS {
                    let _ = gamepad_stick_dir_triggered(device, stick, d);
                }
            }
        }
        gamepad_shutdown();
    }
}

#[test]
fn disconnected_stick_and_trigger_outputs_are_bounded() {
    unsafe {
        gamepad_init();
        gamepad_update();
        for device in ALL_DEVICES {
            if gamepad_is_connected(device) {
                continue;
            }
            for trigger in ALL_TRIGGERS {
                assert_eq!(gamepad_trigger_length(device, trigger), 0.0);
            }
            for stick in ALL_STICKS {
                let mut x: libc::c_int = 0;
                let mut y: libc::c_int = 0;
                gamepad_stick_xy(device, stick, &mut x, &mut y);
                let mut nx: libc::c_float = 0.0;
                let mut ny: libc::c_float = 0.0;
                gamepad_stick_norm_xy(device, stick, &mut nx, &mut ny);
                assert_eq!(x, 0);
                assert_eq!(y, 0);
                assert!(nx.abs() <= 1.0);
                assert!(ny.abs() <= 1.0);
                assert_eq!(gamepad_stick_length(device, stick), 0.0);
            }
        }
        gamepad_shutdown();
    }
}

#[test]
fn rumble_forwards_arguments_safely_without_device() {
    unsafe {
        gamepad_init();
        gamepad_update();
        for device in ALL_DEVICES {
            gamepad_set_rumble(device, 0.0, 0.0);
            gamepad_set_rumble(device, 1.0, 1.0);
            gamepad_set_rumble(device, 0.5, 0.25);
        }
        gamepad_shutdown();
    }
}

#[test]
fn button_edge_state_combinations_are_consistent() {
    unsafe {
        gamepad_init();
        gamepad_update();
        for device in ALL_DEVICES {
            if gamepad_is_connected(device) {
                continue;
            }
            for button in ALL_BUTTONS {
                let down = gamepad_button_down(device, button);
                let triggered = gamepad_button_triggered(device, button);
                let released = gamepad_button_released(device, button);
                // A disconnected device has no edges after an update.
                assert!(!down && !triggered && !released);
            }
        }
        gamepad_shutdown();
    }
}
