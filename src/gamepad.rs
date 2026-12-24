// Copyright (C) 2016-2026 Chris Liebert
// Optional C FFI wrappers for libgamepad (enabled with `--features gamepad`).

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GAMEPAD_DEVICE {
    GAMEPAD_0,
    GAMEPAD_1,
    GAMEPAD_2,
    GAMEPAD_3,
    GAMEPAD_COUNT,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GAMEPAD_BUTTON {
    BUTTON_DPAD_UP,
    BUTTON_DPAD_DOWN,
    BUTTON_DPAD_LEFT,
    BUTTON_DPAD_RIGHT,
    BUTTON_START,
    BUTTON_BACK,
    BUTTON_LEFT_THUMB,
    BUTTON_RIGHT_THUMB,
    BUTTON_LEFT_SHOULDER,
    BUTTON_RIGHT_SHOULDER,
    BUTTON_A,
    BUTTON_B,
    BUTTON_X,
    BUTTON_Y,
    BUTTON_COUNT,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GAMEPAD_TRIGGER {
    TRIGGER_LEFT,
    TRIGGER_RIGHT,
    TRIGGER_COUNT,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GAMEPAD_STICK {
    STICK_LEFT,
    STICK_RIGHT,
    STICK_COUNT,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GAMEPAD_STICKDIR {
    STICKDIR_CENTER,
    STICKDIR_UP,
    STICKDIR_DOWN,
    STICKDIR_LEFT,
    STICKDIR_RIGHT,
    STICKDIR_COUNT,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GAMEPAD_BOOL {
    GAMEPAD_FALSE,
    GAMEPAD_TRUE,
}

#[link(name = "gamepad", kind = "static")]
#[cfg_attr(target_os = "linux", link(name = "udev"))]
extern "C" {
    fn GamepadInit();
    fn GamepadShutdown();
    fn GamepadUpdate();
    fn GamepadIsConnected(device: GAMEPAD_DEVICE) -> GAMEPAD_BOOL;
    fn GamepadButtonDown(device: GAMEPAD_DEVICE, button: GAMEPAD_BUTTON) -> GAMEPAD_BOOL;
    fn GamepadButtonTriggered(device: GAMEPAD_DEVICE, button: GAMEPAD_BUTTON) -> GAMEPAD_BOOL;
    fn GamepadButtonReleased(device: GAMEPAD_DEVICE, button: GAMEPAD_BUTTON) -> GAMEPAD_BOOL;
    fn GamepadTriggerValue(device: GAMEPAD_DEVICE, trigger: GAMEPAD_TRIGGER) -> libc::c_int;
    fn GamepadTriggerLength(device: GAMEPAD_DEVICE, trigger: GAMEPAD_TRIGGER) -> libc::c_float;
    fn GamepadTriggerDown(device: GAMEPAD_DEVICE, trigger: GAMEPAD_TRIGGER) -> GAMEPAD_BOOL;
    fn GamepadTriggerTriggered(device: GAMEPAD_DEVICE, trigger: GAMEPAD_TRIGGER) -> GAMEPAD_BOOL;
    fn GamepadTriggerReleased(device: GAMEPAD_DEVICE, trigger: GAMEPAD_TRIGGER) -> GAMEPAD_BOOL;
    fn GamepadSetRumble(device: GAMEPAD_DEVICE, left: libc::c_float, right: libc::c_float);
    fn GamepadStickXY(
        device: GAMEPAD_DEVICE,
        stick: GAMEPAD_STICK,
        out_x: *mut libc::c_int,
        out_y: *mut libc::c_int,
    );
    fn GamepadStickNormXY(
        device: GAMEPAD_DEVICE,
        stick: GAMEPAD_STICK,
        out_x: *mut libc::c_float,
        out_y: *mut libc::c_float,
    );
    fn GamepadStickLength(device: GAMEPAD_DEVICE, stick: GAMEPAD_STICK) -> libc::c_float;
    fn GamepadStickAngle(device: GAMEPAD_DEVICE, stick: GAMEPAD_STICK) -> libc::c_float;
    fn GamepadStickDir(device: GAMEPAD_DEVICE, stick: GAMEPAD_STICK) -> GAMEPAD_STICKDIR;
    fn GamepadStickDirTriggered(
        device: GAMEPAD_DEVICE,
        stick: GAMEPAD_STICK,
        dir: GAMEPAD_STICKDIR,
    ) -> GAMEPAD_BOOL;
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_init() {
    GamepadInit();
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_shutdown() {
    GamepadShutdown();
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_update() {
    GamepadUpdate();
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_is_connected(device: GAMEPAD_DEVICE) -> bool {
    GamepadIsConnected(device) == GAMEPAD_BOOL::GAMEPAD_TRUE
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_button_down(
    device: GAMEPAD_DEVICE,
    button: GAMEPAD_BUTTON,
) -> bool {
    GamepadButtonDown(device, button) == GAMEPAD_BOOL::GAMEPAD_TRUE
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_button_triggered(
    device: GAMEPAD_DEVICE,
    button: GAMEPAD_BUTTON,
) -> bool {
    GamepadButtonTriggered(device, button) == GAMEPAD_BOOL::GAMEPAD_TRUE
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_button_released(
    device: GAMEPAD_DEVICE,
    button: GAMEPAD_BUTTON,
) -> bool {
    GamepadButtonReleased(device, button) == GAMEPAD_BOOL::GAMEPAD_TRUE
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_trigger_value(
    device: GAMEPAD_DEVICE,
    trigger: GAMEPAD_TRIGGER,
) -> libc::c_int {
    GamepadTriggerValue(device, trigger)
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_trigger_length(
    device: GAMEPAD_DEVICE,
    trigger: GAMEPAD_TRIGGER,
) -> libc::c_float {
    GamepadTriggerLength(device, trigger)
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_trigger_down(
    device: GAMEPAD_DEVICE,
    trigger: GAMEPAD_TRIGGER,
) -> bool {
    GamepadTriggerDown(device, trigger) == GAMEPAD_BOOL::GAMEPAD_TRUE
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_trigger_triggered(
    device: GAMEPAD_DEVICE,
    trigger: GAMEPAD_TRIGGER,
) -> bool {
    GamepadTriggerTriggered(device, trigger) == GAMEPAD_BOOL::GAMEPAD_TRUE
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_trigger_released(
    device: GAMEPAD_DEVICE,
    trigger: GAMEPAD_TRIGGER,
) -> bool {
    GamepadTriggerReleased(device, trigger) == GAMEPAD_BOOL::GAMEPAD_TRUE
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_set_rumble(
    device: GAMEPAD_DEVICE,
    left: libc::c_float,
    right: libc::c_float,
) {
    GamepadSetRumble(device, left, right);
}

#[no_mangle]
/// # Safety
/// `out_x` and `out_y` must be valid, aligned, writable pointers.
pub unsafe extern "C" fn gamepad_stick_xy(
    device: GAMEPAD_DEVICE,
    stick: GAMEPAD_STICK,
    out_x: *mut libc::c_int,
    out_y: *mut libc::c_int,
) {
    GamepadStickXY(device, stick, out_x, out_y);
}

#[no_mangle]
/// # Safety
/// `out_x` and `out_y` must be valid, aligned, writable pointers.
pub unsafe extern "C" fn gamepad_stick_norm_xy(
    device: GAMEPAD_DEVICE,
    stick: GAMEPAD_STICK,
    out_x: *mut libc::c_float,
    out_y: *mut libc::c_float,
) {
    GamepadStickNormXY(device, stick, out_x, out_y);
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_stick_length(
    device: GAMEPAD_DEVICE,
    stick: GAMEPAD_STICK,
) -> libc::c_float {
    GamepadStickLength(device, stick)
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_stick_angle(
    device: GAMEPAD_DEVICE,
    stick: GAMEPAD_STICK,
) -> libc::c_float {
    GamepadStickAngle(device, stick)
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_stick_dir(
    device: GAMEPAD_DEVICE,
    stick: GAMEPAD_STICK,
) -> GAMEPAD_STICKDIR {
    GamepadStickDir(device, stick)
}

#[no_mangle]
pub unsafe extern "C" fn gamepad_stick_dir_triggered(
    device: GAMEPAD_DEVICE,
    stick: GAMEPAD_STICK,
    dir: GAMEPAD_STICKDIR,
) -> bool {
    GamepadStickDirTriggered(device, stick, dir) == GAMEPAD_BOOL::GAMEPAD_TRUE
}
