// Copyright (C) 2016-2026 Chris Liebert
// FFI handle registry and C-ABI support utilities.

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod handles;
#[cfg(not(target_arch = "wasm32"))]
pub mod platform;
#[cfg(not(target_arch = "wasm32"))]
pub mod renderer;
