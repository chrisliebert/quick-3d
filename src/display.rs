// Copyright (C) 2016-2026 Chris Liebert

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{Event, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::platform::pump_events::EventLoopExtPumpEvents;
use winit::window::{Window, WindowAttributes, WindowId};

struct InitWindowHandler {
    attrs: Option<WindowAttributes>,
    window: Option<Window>,
    error: Option<String>,
}

impl ApplicationHandler for InitWindowHandler {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            if let Some(attrs) = self.attrs.take() {
                match event_loop.create_window(attrs) {
                    Ok(w) => self.window = Some(w),
                    Err(e) => self.error = Some(format!("failed to create window: {}", e)),
                }
            }
        }
    }

    fn window_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        _event: WindowEvent,
    ) {
    }
}

struct EventCollector {
    events: Vec<WindowEvent>,
}

impl ApplicationHandler for EventCollector {
    fn resumed(&mut self, _event_loop: &ActiveEventLoop) {}

    fn window_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        self.events.push(event);
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {}
}

/// Guard tracking whether a `Display` currently has an active Vulkan `Renderer`.
#[derive(Debug)]
pub struct DisplayRendererGuard(Arc<AtomicBool>);

impl Drop for DisplayRendererGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Cross-platform window and event loop wrapper backed by `winit 0.30`.
pub struct Display {
    event_loop: EventLoop<()>,
    window: Window,
    has_active_renderer: Arc<AtomicBool>,
}

impl Display {
    /// Create a new window with the specified dimensions, title, and initial visibility.
    pub fn new(width: u32, height: u32, title: &str, visible: bool) -> Result<Self, String> {
        let mut event_loop =
            EventLoop::new().map_err(|e| format!("failed to create EventLoop: {}", e))?;

        let attrs = WindowAttributes::default()
            .with_title(title)
            .with_inner_size(PhysicalSize::new(width.max(1), height.max(1)))
            .with_visible(visible);

        let mut handler = InitWindowHandler {
            attrs: Some(attrs),
            window: None,
            error: None,
        };

        // Pump once with zero timeout so winit emits `Resumed` and creates the window.
        let _ = event_loop.pump_app_events(Some(Duration::ZERO), &mut handler);
        if let Some(err) = handler.error {
            return Err(err);
        }

        let window = handler
            .window
            .ok_or_else(|| "winit did not emit Resumed to create window".to_string())?;

        Ok(Self {
            event_loop,
            window,
            has_active_renderer: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Reserve exclusive surface/swapchain ownership for a `Renderer` attached to this `Display`.
    pub fn acquire_renderer_guard(&self) -> Result<DisplayRendererGuard, String> {
        self.has_active_renderer
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| DisplayRendererGuard(Arc::clone(&self.has_active_renderer)))
            .map_err(|_| {
                "display already has an active Renderer/swapchain; free the existing Renderer before creating another".to_string()
            })
    }

    /// Returns whether a `Renderer` currently owns a surface/swapchain on this `Display`.
    pub fn has_active_renderer(&self) -> bool {
        self.has_active_renderer.load(Ordering::Acquire)
    }

    /// Non-blocking poll of pending window events.
    pub fn poll_events(&mut self) -> Vec<WindowEvent> {
        let mut collector = EventCollector { events: Vec::new() };
        let _ = self
            .event_loop
            .pump_app_events(Some(Duration::ZERO), &mut collector);
        collector.events
    }

    /// Borrow the underlying `winit::window::Window`.
    pub fn window(&self) -> &Window {
        &self.window
    }

    pub fn set_title(&self, title: &str) {
        self.window.set_title(title);
    }

    pub fn show(&self) {
        self.window.set_visible(true);
    }

    pub fn hide(&self) {
        self.window.set_visible(false);
    }

    pub fn inner_size(&self) -> (u32, u32) {
        let size = self.window.inner_size();
        (size.width, size.height)
    }

    pub fn set_cursor_position(&self, x: i32, y: i32) {
        let _ = self
            .window
            .set_cursor_position(winit::dpi::PhysicalPosition::new(x, y));
    }
}

/// Also support legacy `Event<()>` re-export helpers if needed.
#[allow(dead_code)]
fn _assert_event_send(_: Event<()>) {}
