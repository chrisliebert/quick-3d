// Copyright (C) 2016-2026 Chris Liebert

use std::f64::consts::{FRAC_PI_2, PI};

use glam::{Mat4, Vec3};

const MAX_PITCH_RAD: f64 = 1.55;
const DEFAULT_FOV_RAD: f32 = std::f32::consts::FRAC_PI_4;
const DEFAULT_NEAR: f32 = 0.1;
const DEFAULT_FAR: f32 = 1000.0;
const MIN_FOV_RAD: f32 = 0.01;
const MAX_FOV_RAD: f32 = std::f32::consts::PI - 0.01;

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
    pub(crate) fov_rad: f32,
    pub(crate) near_plane: f32,
    pub(crate) far_plane: f32,
    pub(crate) aspect: f32,
    pub(crate) target_distance: f32,
    pub(crate) ortho_bounds: [f32; 4], // [left, right, bottom, top]
    pub(crate) is_ortho: bool,
}

fn safe_aspect(screen_width: f32, screen_height: f32) -> f32 {
    if screen_width.is_finite() && screen_height.is_finite() && screen_width > 0.0 && screen_height > 0.0 {
        screen_width / screen_height
    } else {
        16.0 / 9.0
    }
}

fn clamp_fov(fov_radians: f32) -> f32 {
    if fov_radians.is_finite() {
        fov_radians.clamp(MIN_FOV_RAD, MAX_FOV_RAD)
    } else {
        DEFAULT_FOV_RAD
    }
}

fn clamp_clip_planes(near: f32, far: f32) -> (f32, f32) {
    let n = if near.is_finite() && near > 0.0 {
        near.max(1e-4)
    } else {
        DEFAULT_NEAR
    };
    let f = if far.is_finite() {
        far.max(n + 1e-3)
    } else {
        (n + DEFAULT_FAR).max(DEFAULT_FAR)
    };
    (n, f)
}

fn compute_perspective_matrix(fov_rad: f32, aspect: f32, near: f32, far: f32) -> [[f32; 4]; 4] {
    // Keep OpenGL [-1, 1] Z range here so frustum_query plane extraction is exact;
    // Vulkan vertex shaders apply the Y-flip and [0, 1] Z remap clip matrix.
    Mat4::perspective_rh_gl(fov_rad, aspect, near, far).to_cols_array_2d()
}

fn compute_ortho_matrix(bounds: [f32; 4], near: f32, far: f32) -> [[f32; 4]; 4] {
    // Keep OpenGL [-1, 1] Z range so frustum_query plane extraction is exact.
    Mat4::orthographic_rh_gl(bounds[0], bounds[1], bounds[2], bounds[3], near, far)
        .to_cols_array_2d()
}

fn compute_view_matrix(position: Vec3, direction: Vec3, up: Vec3) -> [[f32; 4]; 4] {
    Mat4::look_at_rh(position, position + direction, up).to_cols_array_2d()
}

impl Camera {
    /// Create a new perspective `Camera` using `screen_width` and `screen_height`.
    pub fn new(screen_width: f32, screen_height: f32) -> Camera {
        let aspect = safe_aspect(screen_width, screen_height);
        let projection_matrix =
            compute_perspective_matrix(DEFAULT_FOV_RAD, aspect, DEFAULT_NEAR, DEFAULT_FAR);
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
            fov_rad: DEFAULT_FOV_RAD,
            near_plane: DEFAULT_NEAR,
            far_plane: DEFAULT_FAR,
            aspect,
            target_distance: 1.0,
            ortho_bounds: [-1.0, 1.0, -1.0, 1.0],
            is_ortho: false,
        };
        camera.aim(0.0, 0.0)
    }

    /// Create a perspective `Camera` at `position` looking toward `target`.
    pub fn look_at(screen_width: f32, screen_height: f32, position: Vec3, target: Vec3) -> Camera {
        let raw = target - position;
        let target_distance = raw.length().max(1e-4);
        let dir = raw.normalize_or_zero();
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
        let aspect = safe_aspect(screen_width, screen_height);

        let camera = Camera {
            modelview_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            projection_matrix: compute_perspective_matrix(
                DEFAULT_FOV_RAD,
                aspect,
                DEFAULT_NEAR,
                DEFAULT_FAR,
            ),
            position,
            direction: dir,
            right: Vec3::X,
            up: Vec3::Y,
            yaw,
            pitch,
            roll: 0.0,
            fov_rad: DEFAULT_FOV_RAD,
            near_plane: DEFAULT_NEAR,
            far_plane: DEFAULT_FAR,
            aspect,
            target_distance,
            ortho_bounds: [-1.0, 1.0, -1.0, 1.0],
            is_ortho: false,
        };
        camera.aim(0.0, 0.0)
    }

    /// Create an orthographic `Camera` with explicit view-space bounds (`left..right`, `bottom..top`)
    /// and positive clip planes (`near < far`).
    #[allow(clippy::too_many_arguments)]
    pub fn orthographic(
        screen_width: f32,
        screen_height: f32,
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    ) -> Camera {
        let aspect = safe_aspect(screen_width, screen_height);
        let (near_plane, far_plane) = clamp_clip_planes(near, far);
        let (l, r) = if left.is_finite() && right.is_finite() && (right - left).abs() > 1e-6 {
            (left, right)
        } else {
            (-1.0, 1.0)
        };
        let (b, t) = if bottom.is_finite() && top.is_finite() && (top - bottom).abs() > 1e-6 {
            (bottom, top)
        } else {
            (-1.0, 1.0)
        };
        let ortho_bounds = [l, r, b, t];
        let mut cam = Camera::new(screen_width, screen_height);
        cam.aspect = aspect;
        cam.near_plane = near_plane;
        cam.far_plane = far_plane;
        cam.ortho_bounds = ortho_bounds;
        cam.is_ortho = true;
        cam.projection_matrix = compute_ortho_matrix(ortho_bounds, near_plane, far_plane);
        cam
    }

    /// Create a symmetric orthographic `Camera` sized by vertical world-space height `ortho_height`.
    pub fn orthographic_size(
        screen_width: f32,
        screen_height: f32,
        ortho_height: f32,
        near: f32,
        far: f32,
    ) -> Camera {
        let aspect = safe_aspect(screen_width, screen_height);
        let half_h = (if ortho_height.is_finite() {
            ortho_height.abs()
        } else {
            2.0
        })
        .max(1e-4)
            * 0.5;
        let half_w = half_h * aspect;
        Self::orthographic(
            screen_width,
            screen_height,
            -half_w,
            half_w,
            -half_h,
            half_h,
            near,
            far,
        )
    }

    /// Update the projection matrix after a window resize (preserving perspective or ortho mode).
    pub fn set_aspect(&self, screen_width: f32, screen_height: f32) -> Camera {
        let mut updated = self.clone();
        let aspect = safe_aspect(screen_width, screen_height);
        updated.aspect = aspect;
        if updated.is_ortho {
            let cx = 0.5 * (updated.ortho_bounds[0] + updated.ortho_bounds[1]);
            let half_h = 0.5 * (updated.ortho_bounds[3] - updated.ortho_bounds[2]).abs();
            let half_w = half_h * aspect;
            updated.ortho_bounds = [
                cx - half_w,
                cx + half_w,
                updated.ortho_bounds[2],
                updated.ortho_bounds[3],
            ];
            updated.projection_matrix =
                compute_ortho_matrix(updated.ortho_bounds, updated.near_plane, updated.far_plane);
        } else {
            updated.projection_matrix = compute_perspective_matrix(
                updated.fov_rad,
                aspect,
                updated.near_plane,
                updated.far_plane,
            );
        }
        updated
    }

    /// Set the vertical field of view in radians (clamped to `[0.01, PI - 0.01]`) and switch to perspective mode.
    pub fn set_fov(&self, fov_radians: f32) -> Camera {
        let mut updated = self.clone();
        updated.fov_rad = clamp_fov(fov_radians);
        updated.is_ortho = false;
        updated.projection_matrix = compute_perspective_matrix(
            updated.fov_rad,
            updated.aspect,
            updated.near_plane,
            updated.far_plane,
        );
        updated
    }

    /// Set the near and far clip planes (validated positive with `near < far`).
    pub fn set_clip_planes(&self, near: f32, far: f32) -> Camera {
        let mut updated = self.clone();
        let (n, f) = clamp_clip_planes(near, far);
        updated.near_plane = n;
        updated.far_plane = f;
        updated.projection_matrix = if updated.is_ortho {
            compute_ortho_matrix(updated.ortho_bounds, n, f)
        } else {
            compute_perspective_matrix(updated.fov_rad, updated.aspect, n, f)
        };
        updated
    }

    /// Rotate a `Camera` using mouse-delta `(x, y)` with pitch clamped to `[-1.55, 1.55]`.
    pub fn aim(&self, x: f64, y: f64) -> Camera {
        let dx = if x.is_finite() { x } else { 0.0 };
        let dy = if y.is_finite() { y } else { 0.0 };
        let factor: f64 = 0.01;
        let base_yaw = if self.yaw.is_finite() { self.yaw } else { PI };
        let base_pitch = if self.pitch.is_finite() { self.pitch } else { 0.0 };
        let yaw = base_yaw + dx * factor;
        let pitch = (base_pitch + dy * factor).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);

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
            direction,
            right,
            up,
            yaw,
            pitch,
            roll: 0.0,
            ..self.clone()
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

    /// Move a `Camera` up along its local up axis by `amount`.
    pub fn move_up(&self, amount: f32) -> Camera {
        let position = self.position + self.up * amount;
        let modelview_matrix = compute_view_matrix(position, self.direction, self.up);
        Camera {
            modelview_matrix,
            position,
            ..self.clone()
        }
    }

    /// Move a `Camera` down along its local up axis by `amount`.
    pub fn move_down(&self, amount: f32) -> Camera {
        self.move_up(-amount)
    }

    /// World-space camera position.
    #[inline]
    #[must_use]
    pub fn position(&self) -> Vec3 {
        self.position
    }

    /// Unit forward look direction.
    #[inline]
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.direction
    }

    /// Unit camera-right axis.
    #[inline]
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.right
    }

    /// Unit camera-up axis.
    #[inline]
    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.up
    }

    /// Current look target (`position + forward * target_distance`).
    #[inline]
    #[must_use]
    pub fn target(&self) -> Vec3 {
        self.position + self.direction * self.target_distance
    }

    /// Vertical field of view in radians.
    #[inline]
    #[must_use]
    pub fn fov(&self) -> f32 {
        self.fov_rad
    }

    /// Near clip plane distance.
    #[inline]
    #[must_use]
    pub fn near(&self) -> f32 {
        self.near_plane
    }

    /// Far clip plane distance.
    #[inline]
    #[must_use]
    pub fn far(&self) -> f32 {
        self.far_plane
    }

    /// Returns `true` when the camera uses orthographic projection.
    #[inline]
    #[must_use]
    pub fn is_orthographic(&self) -> bool {
        self.is_ortho
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn map_camera<F>(camera: u64, op: F) -> u64
where
    F: FnOnce(&Camera) -> Camera,
{
    crate::ffi_handles::with_mut(camera, crate::ffi_handles::CAMERA, |current| {
        *current = op(current);
    })
    .map_or(0, |_| camera)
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
) -> u64 {
    crate::ffi_handles::insert(
        crate::ffi_handles::CAMERA,
        Camera::look_at(
            screen_width,
            screen_height,
            Vec3::new(px, py, pz),
            Vec3::new(tx, ty, tz),
        ),
    )
}

/// `extern Camera camera_set_aspect(Camera camera, float screen_width, float screen_height);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_set_aspect(
    camera: u64,
    screen_width: libc::c_float,
    screen_height: libc::c_float,
) -> u64 {
    map_camera(camera, |c| c.set_aspect(screen_width, screen_height))
}

/// `extern Camera camera_aim(Camera camera, double x, double y);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_aim(camera: u64, x: libc::c_double, y: libc::c_double) -> u64 {
    map_camera(camera, |c| c.aim(x, y))
}

/// `extern Camera camera_move_forward(Camera camera, float amount);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_move_forward(camera: u64, amount: libc::c_float) -> u64 {
    map_camera(camera, |c| c.move_forward(amount))
}

/// `extern Camera camera_move_backward(Camera camera, float amount);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_move_backward(camera: u64, amount: libc::c_float) -> u64 {
    map_camera(camera, |c| c.move_backward(amount))
}

/// `extern Camera camera_move_left(Camera camera, float amount);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_move_left(camera: u64, amount: libc::c_float) -> u64 {
    map_camera(camera, |c| c.move_left(amount))
}

/// `extern Camera camera_move_right(Camera camera, float amount);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn camera_move_right(camera: u64, amount: libc::c_float) -> u64 {
    map_camera(camera, |c| c.move_right(amount))
}

/// `extern Camera create_camera(float screen_width, float screen_height);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn create_camera(screen_width: f32, screen_height: f32) -> u64 {
    crate::ffi_handles::insert(
        crate::ffi_handles::CAMERA,
        Camera::new(screen_width, screen_height),
    )
}

/// `extern void free_camera(Camera memory);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn free_camera(handle: u64) {
    crate::ffi_handles::remove::<Camera>(handle, crate::ffi_handles::CAMERA);
}

#[cfg(test)]
mod tests {
    use super::*;
    use frustum_query::frustum::Frustum;

    #[test]
    fn test_camera_getters_and_vertical_movement() {
        let pos = Vec3::new(1.0, 2.0, 5.0);
        let target = Vec3::new(1.0, 2.0, 0.0);
        let cam = Camera::look_at(1280.0, 720.0, pos, target);
        assert!((cam.position() - pos).length() < 1e-4);
        assert!((cam.forward() - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-4);
        assert!((cam.right() - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-4);
        assert!((cam.up() - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-4);
        assert!((cam.target() - target).length() < 1e-4);
        assert!((cam.fov() - std::f32::consts::FRAC_PI_4).abs() < 1e-5);
        assert!((cam.near() - 0.1).abs() < 1e-5);
        assert!((cam.far() - 1000.0).abs() < 1e-5);
        assert!(!cam.is_orthographic());

        let up_cam = cam.move_up(3.0);
        assert!((up_cam.position() - Vec3::new(1.0, 5.0, 5.0)).length() < 1e-4);
        let down_cam = up_cam.move_down(5.0);
        assert!((down_cam.position() - Vec3::new(1.0, 0.0, 5.0)).length() < 1e-4);
    }

    #[test]
    fn test_camera_fov_and_clip_plane_validation() {
        let cam = Camera::new(800.0, 600.0);
        let narrow = cam.set_fov(-1.0);
        assert!((narrow.fov() - MIN_FOV_RAD).abs() < 1e-6);
        assert!(!narrow.is_orthographic());

        let wide = cam.set_fov(10.0);
        assert!((wide.fov() - MAX_FOV_RAD).abs() < 1e-6);

        let clipped = cam.set_clip_planes(0.5, 250.0);
        assert!((clipped.near() - 0.5).abs() < 1e-6);
        assert!((clipped.far() - 250.0).abs() < 1e-6);

        let clamped_invalid = cam.set_clip_planes(-2.0, 0.05);
        assert!(clamped_invalid.near() > 0.0);
        assert!(clamped_invalid.far() > clamped_invalid.near());
    }

    #[test]
    fn test_camera_orthographic_mode_aspect_and_frustum() {
        let ortho = Camera::orthographic_size(1280.0, 720.0, 10.0, 0.5, 100.0);
        assert!(ortho.is_orthographic());
        assert!((ortho.near() - 0.5).abs() < 1e-5);
        assert!((ortho.far() - 100.0).abs() < 1e-5);
        // Orthographic projection has w_axis.w == 1.0 (no perspective divide).
        assert!((ortho.projection_matrix[3][3] - 1.0).abs() < 1e-5);
        assert!((ortho.projection_matrix[2][3]).abs() < 1e-5);

        let resized = ortho.set_aspect(1920.0, 1080.0);
        assert!(resized.is_orthographic());
        assert!((resized.projection_matrix[0][0] - ortho.projection_matrix[0][0]).abs() < 1e-4);

        let frustum = Frustum::from_modelview_and_projection_2d(
            &ortho.modelview_matrix,
            &ortho.projection_matrix,
        );
        // Point directly ahead at z = -10 is inside the ortho frustum.
        assert!(frustum.sphere_intersecting(&0.0, &1.0, &-10.0, &0.5));
        // Point far behind the near plane (z = +5) is outside.
        assert!(!frustum.sphere_intersecting(&0.0, &1.0, &5.0, &0.5));

        // Explicit asymmetric bounds constructor.
        let asym = Camera::orthographic(800.0, 600.0, -4.0, 6.0, -2.0, 8.0, 0.2, 50.0);
        assert!(asym.is_orthographic());
        assert!((asym.near() - 0.2).abs() < 1e-5);
        assert!((asym.far() - 50.0).abs() < 1e-5);
        // Switching FOV returns to perspective mode.
        let persp = asym.set_fov(1.0);
        assert!(!persp.is_orthographic());
        assert!((persp.projection_matrix[2][3] + 1.0).abs() < 1e-5);
    }
}
