// Copyright(C) 2016-2026 Chris Liebert
// Shared interactive fly-camera controller for native examples.

use quick3d::camera::Camera;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};

/// Smoothed WASD/Arrow + Shift-sprint + left-drag aim fly-camera controller.
pub struct FlyCameraController {
    base_speed: f32,
    mouse_sensitivity: f64,
    key_forward: bool,
    key_backward: bool,
    key_left: bool,
    key_right: bool,
    key_sprint: bool,
    left_button_pressed: bool,
    has_last_mouse: bool,
    mouse_last_x: f64,
    mouse_last_y: f64,
    pending_aim_x: f64,
    pending_aim_y: f64,
    vel_forward: f32,
    vel_right: f32,
}

impl FlyCameraController {
    pub fn new(base_speed: f32) -> Self {
        Self {
            base_speed,
            mouse_sensitivity: 0.35,
            key_forward: false,
            key_backward: false,
            key_left: false,
            key_right: false,
            key_sprint: false,
            left_button_pressed: false,
            has_last_mouse: false,
            mouse_last_x: 0.0,
            mouse_last_y: 0.0,
            pending_aim_x: 0.0,
            pending_aim_y: 0.0,
            vel_forward: 0.0,
            vel_right: 0.0,
        }
    }

    pub fn reset_inputs(&mut self) {
        self.key_forward = false;
        self.key_backward = false;
        self.key_left = false;
        self.key_right = false;
        self.key_sprint = false;
        self.left_button_pressed = false;
        self.has_last_mouse = false;
        self.pending_aim_x = 0.0;
        self.pending_aim_y = 0.0;
    }

    pub fn handle_event(&mut self, event: &WindowEvent, camera: &mut Camera) {
        match event {
            WindowEvent::Focused(false) => self.reset_inputs(),
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    *camera = camera.set_aspect(new_size.width as f32, new_size.height as f32);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::KeyW | KeyCode::ArrowUp => self.key_forward = pressed,
                        KeyCode::KeyS | KeyCode::ArrowDown => self.key_backward = pressed,
                        KeyCode::KeyA | KeyCode::ArrowLeft => self.key_left = pressed,
                        KeyCode::KeyD | KeyCode::ArrowRight => self.key_right = pressed,
                        KeyCode::ShiftLeft | KeyCode::ShiftRight => self.key_sprint = pressed,
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.left_button_pressed = *state == ElementState::Pressed;
                self.has_last_mouse = false;
            }
            WindowEvent::CursorLeft { .. } if !self.left_button_pressed => {
                self.has_last_mouse = false;
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.left_button_pressed && self.has_last_mouse {
                    let dx = self.mouse_last_x - position.x;
                    let dy = self.mouse_last_y - position.y;
                    self.pending_aim_x += dx * self.mouse_sensitivity;
                    self.pending_aim_y += dy * self.mouse_sensitivity;
                }
                self.mouse_last_x = position.x;
                self.mouse_last_y = position.y;
                self.has_last_mouse = true;
            }
            _ => {}
        }
    }

    pub fn step(&mut self, dt: f32, camera: &mut Camera) {
        let aim_alpha = (1.0 - (-35.0_f64 * dt as f64).exp()).clamp(0.0, 1.0);
        let step_x = self.pending_aim_x * aim_alpha;
        let step_y = self.pending_aim_y * aim_alpha;
        self.pending_aim_x -= step_x;
        self.pending_aim_y -= step_y;
        if step_x.abs() > 1e-6 || step_y.abs() > 1e-6 {
            *camera = camera.aim(step_x, step_y);
        }

        let mut axis_forward = (self.key_forward as i32 - self.key_backward as i32) as f32;
        let mut axis_right = (self.key_right as i32 - self.key_left as i32) as f32;
        let axis_len = (axis_forward * axis_forward + axis_right * axis_right).sqrt();
        if axis_len > 1.0 {
            axis_forward /= axis_len;
            axis_right /= axis_len;
        }
        let speed = if self.key_sprint {
            self.base_speed * 2.5
        } else {
            self.base_speed
        };
        let target_forward = axis_forward * speed;
        let target_right = axis_right * speed;
        let accel_alpha = (1.0 - (-22.0_f32 * dt).exp()).clamp(0.0, 1.0);
        self.vel_forward += (target_forward - self.vel_forward) * accel_alpha;
        self.vel_right += (target_right - self.vel_right) * accel_alpha;
        if target_forward == 0.0 && self.vel_forward.abs() < 1e-4 {
            self.vel_forward = 0.0;
        }
        if target_right == 0.0 && self.vel_right.abs() < 1e-4 {
            self.vel_right = 0.0;
        }
        if self.vel_forward != 0.0 {
            *camera = camera.move_forward(self.vel_forward * dt);
        }
        if self.vel_right != 0.0 {
            *camera = camera.move_right(self.vel_right * dt);
        }
    }
}
