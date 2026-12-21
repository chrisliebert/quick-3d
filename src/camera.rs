// Copyright (C) 2016-2026 Chris Liebert

use std::f64::consts::{FRAC_PI_2, PI};

use glam::{Mat4, Vec3};

const MAX_PITCH_RAD: f64 = 1.55;

/// Camera state and view/projection matrix computation.
///
/// `modelview_matrix` and `projection_matrix` are stored as column-major `[[f32; 4]; 4]`
/// arrays matching GLSL / SPIR-V uniform buffer layout and `frustum_query` conventions.
#[derive(Clone, Debug)]
#[repr(C)]
pub struct Camera {
    pub modelview_matrix: [[f32; 4]; 4],
    pub projection_matrix: [[f32; 4]; 4],
    pub position: Vec3,
    pub direction: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub yaw: f64,
    pub pitch: f64,
    pub roll: f64,
}

fn compute_view_matrix(position: Vec3, direction: Vec3, up: Vec3) -> [[f32; 4]; 4] {
    Mat4::look_at_rh(position, position + direction, up).to_cols_array_2d()
}

fn compute_projection_matrix(screen_width: f32, screen_height: f32) -> [[f32; 4]; 4] {
    let aspect = if screen_width > 0.0 && screen_height > 0.0 {
        screen_width / screen_height
    } else {
        16.0 / 9.0
    };
    // Fix: use radians (45 deg), not 45.0 radians.
    // Keep OpenGL [-1, 1] Z range here so frustum_query plane extraction is exact;
    // Vulkan vertex shaders apply the Y-flip and [0, 1] Z remap clip matrix.
    Mat4::perspective_rh_gl(45.0_f32.to_radians(), aspect, 0.1, 1000.0).to_cols_array_2d()
}

impl Camera {
    /// Create a new perspective `Camera` using `screen_width` and `screen_height`.
    pub fn new(screen_width: f32, screen_height: f32) -> Camera {
        let projection_matrix = compute_projection_matrix(screen_width, screen_height);
        let camera = Camera {
            modelview_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            projection_matrix,
            position: Vec3::new(0.0, 1.0, 0.0),
            direction: Vec3::new(0.0, 0.0, -1.0),
            right: Vec3::new(1.0, 0.0, 0.0),
            up: Vec3::new(0.0, 1.0, 0.0),
            yaw: PI,
            pitch: 0.0,
            roll: 0.0,
        };
        camera.aim(0.0, 0.0)
    }

    /// Create a perspective `Camera` at `position` looking toward `target`.
    pub fn look_at(screen_width: f32, screen_height: f32, position: Vec3, target: Vec3) -> Camera {
        let dir = (target - position).normalize_or_zero();
        let dir = if dir.length_squared() > 0.0 {
            dir
        } else {
            -Vec3::Z
        };
        let yaw = (dir.x as f64).atan2(dir.z as f64);
        let pitch = (dir.y as f64)
            .clamp(-1.0, 1.0)
            .asin()
            .clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);

        let camera = Camera {
            modelview_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            projection_matrix: compute_projection_matrix(screen_width, screen_height),
            position,
            direction: dir,
            right: Vec3::X,
            up: Vec3::Y,
            yaw,
            pitch,
            roll: 0.0,
        };
        camera.aim(0.0, 0.0)
    }

    /// Update the perspective projection matrix after a window resize.
    pub fn set_aspect(&self, screen_width: f32, screen_height: f32) -> Camera {
        let mut updated = self.clone();
        updated.projection_matrix = compute_projection_matrix(screen_width, screen_height);
        updated
    }

    /// Rotate a `Camera` using mouse-delta `(x, y)` with pitch clamped to `[-1.55, 1.55]`.
    pub fn aim(&self, x: f64, y: f64) -> Camera {
        let factor: f64 = 0.01;
        let yaw = self.yaw + x * factor;
        let pitch = (self.pitch + y * factor).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);

        let direction = Vec3::new(
            (pitch.cos() * yaw.sin()) as f32,
            pitch.sin() as f32,
            (pitch.cos() * yaw.cos()) as f32,
        )
        .normalize();

        let right = Vec3::new(
            (yaw - FRAC_PI_2).sin() as f32,
            0.0,
            (yaw - FRAC_PI_2).cos() as f32,
        )
        .normalize();

        let up = right.cross(direction).normalize();
        let modelview_matrix = compute_view_matrix(self.position, direction, up);

        Camera {
            modelview_matrix,
            projection_matrix: self.projection_matrix,
            position: self.position,
            direction,
            right,
            up,
            yaw,
            pitch,
            roll: 0.0,
        }
    }

    /// Move a `Camera` backward by `amount`.
    pub fn move_backward(&self, amount: f32) -> Camera {
        self.move_forward(-amount)
    }

    /// Move a `Camera` forward by `amount`.
    pub fn move_forward(&self, amount: f32) -> Camera {
        let position = self.position + self.direction * amount;
        let modelview_matrix = compute_view_matrix(position, self.direction, self.up);
        Camera {
            modelview_matrix,
            position,
            ..self.clone()
        }
    }

    /// Move a `Camera` left by `amount`.
    pub fn move_left(&self, amount: f32) -> Camera {
        self.move_right(-amount)
    }

    /// Move a `Camera` right by `amount`.
    pub fn move_right(&self, amount: f32) -> Camera {
        let position = self.position + self.right * amount;
        let modelview_matrix = compute_view_matrix(position, self.direction, self.up);
        Camera {
            modelview_matrix,
            position,
            ..self.clone()
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn map_camera<F>(camera: *mut Camera, op: F) -> Box<Camera>
where
    F: FnOnce(&Camera) -> Camera,
{
    assert!(!camera.is_null(), "camera pointer must not be null");
    let camera: Box<Camera> = unsafe { Box::from_raw(camera) };
    Box::new(op(&camera))
}

/// `extern Camera camera_look_at(float screen_width, float screen_height, float px, float py, float pz, float tx, float ty, float tz);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_look_at(
    screen_width: libc::c_float,
    screen_height: libc::c_float,
    px: libc::c_float,
    py: libc::c_float,
    pz: libc::c_float,
    tx: libc::c_float,
    ty: libc::c_float,
    tz: libc::c_float,
) -> Box<Camera> {
    Box::new(Camera::look_at(
        screen_width,
        screen_height,
        Vec3::new(px, py, pz),
        Vec3::new(tx, ty, tz),
    ))
}

/// `extern Camera camera_set_aspect(Camera camera, float screen_width, float screen_height);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_set_aspect(
    camera: *mut Camera,
    screen_width: libc::c_float,
    screen_height: libc::c_float,
) -> Box<Camera> {
    map_camera(camera, |c| c.set_aspect(screen_width, screen_height))
}

/// `extern Camera camera_aim(Camera camera, double x, double y);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_aim(camera: *mut Camera, x: libc::c_double, y: libc::c_double) -> Box<Camera> {
    map_camera(camera, |c| c.aim(x, y))
}

/// `extern Camera camera_move_forward(Camera camera, float amount);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_move_forward(camera: *mut Camera, amount: libc::c_float) -> Box<Camera> {
    map_camera(camera, |c| c.move_forward(amount))
}

/// `extern Camera camera_move_backward(Camera camera, float amount);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_move_backward(camera: *mut Camera, amount: libc::c_float) -> Box<Camera> {
    map_camera(camera, |c| c.move_backward(amount))
}

/// `extern Camera camera_move_left(Camera camera, float amount);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_move_left(camera: *mut Camera, amount: libc::c_float) -> Box<Camera> {
    map_camera(camera, |c| c.move_left(amount))
}

/// `extern Camera camera_move_right(Camera camera, float amount);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_move_right(camera: *mut Camera, amount: libc::c_float) -> Box<Camera> {
    map_camera(camera, |c| c.move_right(amount))
}

/// `extern Camera create_camera(float screen_width, float screen_height);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn create_camera(screen_width: f32, screen_height: f32) -> Box<Camera> {
    Box::new(Camera::new(screen_width, screen_height))
}

/// `extern void free_camera(Camera memory);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn free_camera(ptr: *mut Camera) {
    if !ptr.is_null() {
        let box_ptr: Box<Camera> = unsafe { Box::from_raw(ptr) };
        drop(box_ptr);
    }
}
