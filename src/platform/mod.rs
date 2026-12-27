// Copyright (C) 2016-2026 Chris Liebert
// Platform abstraction modules: camera, windowing display, keyboard/mouse input, and gamepad.

pub mod camera;
#[cfg(not(target_arch = "wasm32"))]
pub mod display;
#[cfg(feature = "gamepad")]
pub mod gamepad;
#[cfg(not(target_arch = "wasm32"))]
pub mod input;
