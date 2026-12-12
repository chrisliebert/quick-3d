// Copyright (C) 2016-2026 Chris Liebert

use std::ffi::CString;
use std::sync::{Arc, Mutex};

use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::keyboard::{KeyCode as WinitKeyCode, PhysicalKey};

use crate::display::Display;

#[derive(Debug)]
pub struct EventBuffer(Vec<WindowEvent>);

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KeyCode {
    KEY1, KEY2, KEY3, KEY4, KEY5, KEY6, KEY7, KEY8, KEY9, KEY0,
    A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
    ESCAPE,
    F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, F13, F14, F15,
    SNAPSHOT, SCROLL, PAUSE, INSERT, HOME, DELETE, END, PAGEDOWN, PAGEUP,
    LEFT, UP, RIGHT, DOWN, BACK, RETURN, SPACE, NUMLOCK,
    NUMPAD0, NUMPAD1, NUMPAD2, NUMPAD3, NUMPAD4, NUMPAD5, NUMPAD6, NUMPAD7, NUMPAD8, NUMPAD9,
    ABNTC1, ABNTC2, ADD, APOSTROPHE, APPS, AT, AX, BACKSLASH, CALCULATOR, CAPITAL, COLON, COMMA,
    CONVERT, DECIMAL, DIVIDE, EQUALS, GRAVE, KANA, KANJI, LALT, LBRACKET, LCONTROL, LMENU, LSHIFT, LWIN,
    MAIL, MEDIASELECT, MEDIASTOP, MINUS, MULTIPLY, MUTE, MYCOMPUTER, NAVIGATEFORWARD, NAVIGATEBACKWARD, NEXTTRACK,
    NOCONVERT, NUMPADCOMMA, NUMPADENTER, NUMPADEQUALS, OEM102, PERIOD, PLAYPAUSE, POWER, PREVTRACK, RALT, RBRACKET,
    RCONTROL, RMENU, RSHIFT, RWIN, SEMICOLON, SLASH, SLEEP, STOP, SUBTRACT, SYSRQ, TAB, UNDERLINE, UNLABELED,
    VOLUMEDOWN, VOLUMEUP, WAKE, WEBBACK, WEBFAVORITES, WEBFORWARD, WEBHOME, WEBREFRESH, WEBSEARCH, WEBSTOP, YEN,
}

const ALL_KEY_CODES: [KeyCode; 149] = [
    KeyCode::KEY1, KeyCode::KEY2, KeyCode::KEY3, KeyCode::KEY4, KeyCode::KEY5,
    KeyCode::KEY6, KeyCode::KEY7, KeyCode::KEY8, KeyCode::KEY9, KeyCode::KEY0,
    KeyCode::A, KeyCode::B, KeyCode::C, KeyCode::D, KeyCode::E, KeyCode::F, KeyCode::G,
    KeyCode::H, KeyCode::I, KeyCode::J, KeyCode::K, KeyCode::L, KeyCode::M, KeyCode::N,
    KeyCode::O, KeyCode::P, KeyCode::Q, KeyCode::R, KeyCode::S, KeyCode::T, KeyCode::U,
    KeyCode::V, KeyCode::W, KeyCode::X, KeyCode::Y, KeyCode::Z,
    KeyCode::ESCAPE,
    KeyCode::F1, KeyCode::F2, KeyCode::F3, KeyCode::F4, KeyCode::F5, KeyCode::F6,
    KeyCode::F7, KeyCode::F8, KeyCode::F9, KeyCode::F10, KeyCode::F11, KeyCode::F12,
    KeyCode::F13, KeyCode::F14, KeyCode::F15,
    KeyCode::SNAPSHOT, KeyCode::SCROLL, KeyCode::PAUSE, KeyCode::INSERT, KeyCode::HOME,
    KeyCode::DELETE, KeyCode::END, KeyCode::PAGEDOWN, KeyCode::PAGEUP,
    KeyCode::LEFT, KeyCode::UP, KeyCode::RIGHT, KeyCode::DOWN, KeyCode::BACK,
    KeyCode::RETURN, KeyCode::SPACE, KeyCode::NUMLOCK,
    KeyCode::NUMPAD0, KeyCode::NUMPAD1, KeyCode::NUMPAD2, KeyCode::NUMPAD3,
    KeyCode::NUMPAD4, KeyCode::NUMPAD5, KeyCode::NUMPAD6, KeyCode::NUMPAD7,
    KeyCode::NUMPAD8, KeyCode::NUMPAD9,
    KeyCode::ABNTC1, KeyCode::ABNTC2, KeyCode::ADD, KeyCode::APOSTROPHE, KeyCode::APPS,
    KeyCode::AT, KeyCode::AX, KeyCode::BACKSLASH, KeyCode::CALCULATOR, KeyCode::CAPITAL,
    KeyCode::COLON, KeyCode::COMMA, KeyCode::CONVERT, KeyCode::DECIMAL, KeyCode::DIVIDE,
    KeyCode::EQUALS, KeyCode::GRAVE, KeyCode::KANA, KeyCode::KANJI, KeyCode::LALT,
    KeyCode::LBRACKET, KeyCode::LCONTROL, KeyCode::LMENU, KeyCode::LSHIFT, KeyCode::LWIN,
    KeyCode::MAIL, KeyCode::MEDIASELECT, KeyCode::MEDIASTOP, KeyCode::MINUS, KeyCode::MULTIPLY,
    KeyCode::MUTE, KeyCode::MYCOMPUTER, KeyCode::NAVIGATEFORWARD, KeyCode::NAVIGATEBACKWARD,
    KeyCode::NEXTTRACK, KeyCode::NOCONVERT, KeyCode::NUMPADCOMMA, KeyCode::NUMPADENTER,
    KeyCode::NUMPADEQUALS, KeyCode::OEM102, KeyCode::PERIOD, KeyCode::PLAYPAUSE,
    KeyCode::POWER, KeyCode::PREVTRACK, KeyCode::RALT, KeyCode::RBRACKET, KeyCode::RCONTROL,
    KeyCode::RMENU, KeyCode::RSHIFT, KeyCode::RWIN, KeyCode::SEMICOLON, KeyCode::SLASH,
    KeyCode::SLEEP, KeyCode::STOP, KeyCode::SUBTRACT, KeyCode::SYSRQ, KeyCode::TAB,
    KeyCode::UNDERLINE, KeyCode::UNLABELED, KeyCode::VOLUMEDOWN, KeyCode::VOLUMEUP,
    KeyCode::WAKE, KeyCode::WEBBACK, KeyCode::WEBFAVORITES, KeyCode::WEBFORWARD,
    KeyCode::WEBHOME, KeyCode::WEBREFRESH, KeyCode::WEBSEARCH, KeyCode::WEBSTOP,
    KeyCode::YEN,
];

impl KeyCode {
    /// Safely map an integer discriminant passed across FFI into a `KeyCode`.
    pub fn from_raw(raw: libc::c_int) -> Option<Self> {
        usize::try_from(raw)
            .ok()
            .and_then(|idx| ALL_KEY_CODES.get(idx).copied())
    }

    pub fn get_enum(&self) -> Option<WinitKeyCode> {
        match self {
            KeyCode::KEY1 => Some(WinitKeyCode::Digit1),
            KeyCode::KEY2 => Some(WinitKeyCode::Digit2),
            KeyCode::KEY3 => Some(WinitKeyCode::Digit3),
            KeyCode::KEY4 => Some(WinitKeyCode::Digit4),
            KeyCode::KEY5 => Some(WinitKeyCode::Digit5),
            KeyCode::KEY6 => Some(WinitKeyCode::Digit6),
            KeyCode::KEY7 => Some(WinitKeyCode::Digit7),
            KeyCode::KEY8 => Some(WinitKeyCode::Digit8),
            KeyCode::KEY9 => Some(WinitKeyCode::Digit9),
            KeyCode::KEY0 => Some(WinitKeyCode::Digit0),
            KeyCode::A => Some(WinitKeyCode::KeyA),
            KeyCode::B => Some(WinitKeyCode::KeyB),
            KeyCode::C => Some(WinitKeyCode::KeyC),
            KeyCode::D => Some(WinitKeyCode::KeyD),
            KeyCode::E => Some(WinitKeyCode::KeyE),
            KeyCode::F => Some(WinitKeyCode::KeyF),
            KeyCode::G => Some(WinitKeyCode::KeyG),
            KeyCode::H => Some(WinitKeyCode::KeyH),
            KeyCode::I => Some(WinitKeyCode::KeyI),
            KeyCode::J => Some(WinitKeyCode::KeyJ),
            KeyCode::K => Some(WinitKeyCode::KeyK),
            KeyCode::L => Some(WinitKeyCode::KeyL),
            KeyCode::M => Some(WinitKeyCode::KeyM),
            KeyCode::N => Some(WinitKeyCode::KeyN),
            KeyCode::O => Some(WinitKeyCode::KeyO),
            KeyCode::P => Some(WinitKeyCode::KeyP),
            KeyCode::Q => Some(WinitKeyCode::KeyQ),
            KeyCode::R => Some(WinitKeyCode::KeyR),
            KeyCode::S => Some(WinitKeyCode::KeyS),
            KeyCode::T => Some(WinitKeyCode::KeyT),
            KeyCode::U => Some(WinitKeyCode::KeyU),
            KeyCode::V => Some(WinitKeyCode::KeyV),
            KeyCode::W => Some(WinitKeyCode::KeyW),
            KeyCode::X => Some(WinitKeyCode::KeyX),
            KeyCode::Y => Some(WinitKeyCode::KeyY),
            KeyCode::Z => Some(WinitKeyCode::KeyZ),
            KeyCode::ESCAPE => Some(WinitKeyCode::Escape),
            KeyCode::F1 => Some(WinitKeyCode::F1),
            KeyCode::F2 => Some(WinitKeyCode::F2),
            KeyCode::F3 => Some(WinitKeyCode::F3),
            KeyCode::F4 => Some(WinitKeyCode::F4),
            KeyCode::F5 => Some(WinitKeyCode::F5),
            KeyCode::F6 => Some(WinitKeyCode::F6),
            KeyCode::F7 => Some(WinitKeyCode::F7),
            KeyCode::F8 => Some(WinitKeyCode::F8),
            KeyCode::F9 => Some(WinitKeyCode::F9),
            KeyCode::F10 => Some(WinitKeyCode::F10),
            KeyCode::F11 => Some(WinitKeyCode::F11),
            KeyCode::F12 => Some(WinitKeyCode::F12),
            KeyCode::F13 => Some(WinitKeyCode::F13),
            KeyCode::F14 => Some(WinitKeyCode::F14),
            KeyCode::F15 => Some(WinitKeyCode::F15),
            KeyCode::SNAPSHOT => Some(WinitKeyCode::PrintScreen),
            KeyCode::SCROLL => Some(WinitKeyCode::ScrollLock),
            KeyCode::PAUSE => Some(WinitKeyCode::Pause),
            KeyCode::INSERT => Some(WinitKeyCode::Insert),
            KeyCode::HOME => Some(WinitKeyCode::Home),
            KeyCode::DELETE => Some(WinitKeyCode::Delete),
            KeyCode::END => Some(WinitKeyCode::End),
            KeyCode::PAGEDOWN => Some(WinitKeyCode::PageDown),
            KeyCode::PAGEUP => Some(WinitKeyCode::PageUp),
            KeyCode::LEFT => Some(WinitKeyCode::ArrowLeft),
            KeyCode::UP => Some(WinitKeyCode::ArrowUp),
            KeyCode::RIGHT => Some(WinitKeyCode::ArrowRight),
            KeyCode::DOWN => Some(WinitKeyCode::ArrowDown),
            KeyCode::BACK => Some(WinitKeyCode::Backspace),
            KeyCode::RETURN => Some(WinitKeyCode::Enter),
            KeyCode::SPACE => Some(WinitKeyCode::Space),
            KeyCode::NUMLOCK => Some(WinitKeyCode::NumLock),
            KeyCode::NUMPAD0 => Some(WinitKeyCode::Numpad0),
            KeyCode::NUMPAD1 => Some(WinitKeyCode::Numpad1),
            KeyCode::NUMPAD2 => Some(WinitKeyCode::Numpad2),
            KeyCode::NUMPAD3 => Some(WinitKeyCode::Numpad3),
            KeyCode::NUMPAD4 => Some(WinitKeyCode::Numpad4),
            KeyCode::NUMPAD5 => Some(WinitKeyCode::Numpad5),
            KeyCode::NUMPAD6 => Some(WinitKeyCode::Numpad6),
            KeyCode::NUMPAD7 => Some(WinitKeyCode::Numpad7),
            KeyCode::NUMPAD8 => Some(WinitKeyCode::Numpad8),
            KeyCode::NUMPAD9 => Some(WinitKeyCode::Numpad9),
            KeyCode::ADD => Some(WinitKeyCode::NumpadAdd),
            KeyCode::APOSTROPHE => Some(WinitKeyCode::Quote),
            KeyCode::APPS => Some(WinitKeyCode::ContextMenu),
            KeyCode::BACKSLASH => Some(WinitKeyCode::Backslash),
            KeyCode::CAPITAL => Some(WinitKeyCode::CapsLock),
            KeyCode::COMMA => Some(WinitKeyCode::Comma),
            KeyCode::CONVERT => Some(WinitKeyCode::Convert),
            KeyCode::DECIMAL => Some(WinitKeyCode::NumpadDecimal),
            KeyCode::DIVIDE => Some(WinitKeyCode::NumpadDivide),
            KeyCode::EQUALS => Some(WinitKeyCode::Equal),
            KeyCode::GRAVE => Some(WinitKeyCode::Backquote),
            KeyCode::KANA => Some(WinitKeyCode::KanaMode),
            KeyCode::LALT | KeyCode::LMENU => Some(WinitKeyCode::AltLeft),
            KeyCode::LBRACKET => Some(WinitKeyCode::BracketLeft),
            KeyCode::LCONTROL => Some(WinitKeyCode::ControlLeft),
            KeyCode::LSHIFT => Some(WinitKeyCode::ShiftLeft),
            KeyCode::LWIN => Some(WinitKeyCode::SuperLeft),
            KeyCode::MEDIASTOP => Some(WinitKeyCode::MediaStop),
            KeyCode::MINUS => Some(WinitKeyCode::Minus),
            KeyCode::MULTIPLY => Some(WinitKeyCode::NumpadMultiply),
            KeyCode::MUTE => Some(WinitKeyCode::AudioVolumeMute),
            KeyCode::NEXTTRACK => Some(WinitKeyCode::MediaTrackNext),
            KeyCode::NOCONVERT => Some(WinitKeyCode::NonConvert),
            KeyCode::NUMPADCOMMA => Some(WinitKeyCode::NumpadComma),
            KeyCode::NUMPADENTER => Some(WinitKeyCode::NumpadEnter),
            KeyCode::NUMPADEQUALS => Some(WinitKeyCode::NumpadEqual),
            KeyCode::OEM102 => Some(WinitKeyCode::IntlBackslash),
            KeyCode::PERIOD => Some(WinitKeyCode::Period),
            KeyCode::PLAYPAUSE => Some(WinitKeyCode::MediaPlayPause),
            KeyCode::POWER => Some(WinitKeyCode::Power),
            KeyCode::PREVTRACK => Some(WinitKeyCode::MediaTrackPrevious),
            KeyCode::RALT | KeyCode::RMENU => Some(WinitKeyCode::AltRight),
            KeyCode::RBRACKET => Some(WinitKeyCode::BracketRight),
            KeyCode::RCONTROL => Some(WinitKeyCode::ControlRight),
            KeyCode::RSHIFT => Some(WinitKeyCode::ShiftRight),
            KeyCode::RWIN => Some(WinitKeyCode::SuperRight),
            KeyCode::SEMICOLON => Some(WinitKeyCode::Semicolon),
            KeyCode::SLASH => Some(WinitKeyCode::Slash),
            KeyCode::SLEEP => Some(WinitKeyCode::Sleep),
            KeyCode::SUBTRACT => Some(WinitKeyCode::NumpadSubtract),
            KeyCode::TAB => Some(WinitKeyCode::Tab),
            KeyCode::VOLUMEDOWN => Some(WinitKeyCode::AudioVolumeDown),
            KeyCode::VOLUMEUP => Some(WinitKeyCode::AudioVolumeUp),
            KeyCode::WAKE => Some(WinitKeyCode::WakeUp),
            KeyCode::WEBBACK => Some(WinitKeyCode::BrowserBack),
            KeyCode::WEBFAVORITES => Some(WinitKeyCode::BrowserFavorites),
            KeyCode::WEBFORWARD => Some(WinitKeyCode::BrowserForward),
            KeyCode::WEBHOME => Some(WinitKeyCode::BrowserHome),
            KeyCode::WEBREFRESH => Some(WinitKeyCode::BrowserRefresh),
            KeyCode::WEBSEARCH => Some(WinitKeyCode::BrowserSearch),
            KeyCode::WEBSTOP => Some(WinitKeyCode::BrowserStop),
            KeyCode::YEN => Some(WinitKeyCode::IntlYen),
            _ => None,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Mouse {
    pub x: i32,
    pub y: i32,
}

impl EventBuffer {
    pub fn from_events(events: Vec<WindowEvent>) -> Self {
        Self(events)
    }

    pub fn new(display: &mut Display) -> EventBuffer {
        EventBuffer(display.poll_events())
    }

    pub fn events(&self) -> &[WindowEvent] {
        &self.0
    }

    pub fn closed(&self) -> bool {
        self.0
            .iter()
            .any(|e| matches!(e, WindowEvent::CloseRequested | WindowEvent::Destroyed))
    }

    pub fn empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn pressed(&self, keycode: WinitKeyCode) -> bool {
        self.0.iter().any(|e| match e {
            WindowEvent::KeyboardInput { event, .. } => {
                event.state == ElementState::Pressed
                    && matches!(event.physical_key, PhysicalKey::Code(c) if c == keycode)
            }
            _ => false,
        })
    }

    pub fn released(&self, keycode: WinitKeyCode) -> bool {
        self.0.iter().any(|e| match e {
            WindowEvent::KeyboardInput { event, .. } => {
                event.state == ElementState::Released
                    && matches!(event.physical_key, PhysicalKey::Code(c) if c == keycode)
            }
            _ => false,
        })
    }

    pub fn mouse_moved(&self) -> Mouse {
        let mut mouse_x: i32 = 0;
        let mut mouse_y: i32 = 0;
        for e in &self.0 {
            if let WindowEvent::CursorMoved { position, .. } = e {
                mouse_x = position.x.round() as i32;
                mouse_y = position.y.round() as i32;
            }
        }
        Mouse {
            x: mouse_x,
            y: mouse_y,
        }
    }

    pub fn mouse_pressed_left(&self) -> bool {
        self.0.iter().any(|e| {
            matches!(
                e,
                WindowEvent::MouseInput {
                    state: ElementState::Pressed,
                    button: MouseButton::Left,
                    ..
                }
            )
        })
    }

    pub fn mouse_pressed_right(&self) -> bool {
        self.0.iter().any(|e| {
            matches!(
                e,
                WindowEvent::MouseInput {
                    state: ElementState::Pressed,
                    button: MouseButton::Right,
                    ..
                }
            )
        })
    }

    pub fn mouse_released_left(&self) -> bool {
        self.0.iter().any(|e| {
            matches!(
                e,
                WindowEvent::MouseInput {
                    state: ElementState::Released,
                    button: MouseButton::Left,
                    ..
                }
            )
        })
    }

    pub fn mouse_released_right(&self) -> bool {
        self.0.iter().any(|e| {
            matches!(
                e,
                WindowEvent::MouseInput {
                    state: ElementState::Released,
                    button: MouseButton::Right,
                    ..
                }
            )
        })
    }
}

#[no_mangle]
pub extern "C" fn display_closed(buffer: *const EventBuffer) -> bool {
    unsafe { buffer.as_ref() }.is_some_and(EventBuffer::closed)
}

#[no_mangle]
pub extern "C" fn get_events(display: *mut Display) -> Box<EventBuffer> {
    assert!(!display.is_null(), "display pointer must not be null");
    let display = unsafe { &mut *display };
    Box::new(EventBuffer::new(display))
}

#[no_mangle]
pub extern "C" fn events_empty(buffer: *const EventBuffer) -> bool {
    unsafe { buffer.as_ref() }.is_none_or(EventBuffer::empty)
}

#[no_mangle]
pub extern "C" fn free_events(ptr: *mut EventBuffer) {
    if !ptr.is_null() {
        let box_ptr: Box<EventBuffer> = unsafe { Box::from_raw(ptr) };
        drop(box_ptr);
    }
}

#[no_mangle]
pub extern "C" fn free_mouse(ptr: *mut Mouse) {
    if !ptr.is_null() {
        let box_ptr: Box<Mouse> = unsafe { Box::from_raw(ptr) };
        drop(box_ptr);
    }
}

#[no_mangle]
pub extern "C" fn print_events(ptr: *const EventBuffer) {
    if let Some(buf) = unsafe { ptr.as_ref() } {
        println!("{:?}", buf);
    }
}

#[no_mangle]
pub extern "C" fn key_pressed(buffer: *const EventBuffer, keycode: libc::c_int) -> bool {
    let Some(buf) = (unsafe { buffer.as_ref() }) else {
        return false;
    };
    KeyCode::from_raw(keycode)
        .and_then(|kc| kc.get_enum())
        .is_some_and(|k| buf.pressed(k))
}

#[no_mangle]
pub extern "C" fn key_released(buffer: *const EventBuffer, keycode: libc::c_int) -> bool {
    let Some(buf) = (unsafe { buffer.as_ref() }) else {
        return false;
    };
    KeyCode::from_raw(keycode)
        .and_then(|kc| kc.get_enum())
        .is_some_and(|k| buf.released(k))
}

#[no_mangle]
pub extern "C" fn mouse_moved(buffer: *const EventBuffer) -> Box<Mouse> {
    let pos = unsafe { buffer.as_ref() }
        .map(EventBuffer::mouse_moved)
        .unwrap_or(Mouse { x: 0, y: 0 });
    Box::new(pos)
}

#[no_mangle]
pub extern "C" fn mouse_pressed_left(buffer: *const EventBuffer) -> bool {
    unsafe { buffer.as_ref() }.is_some_and(EventBuffer::mouse_pressed_left)
}

#[no_mangle]
pub extern "C" fn mouse_pressed_right(buffer: *const EventBuffer) -> bool {
    unsafe { buffer.as_ref() }.is_some_and(EventBuffer::mouse_pressed_right)
}

#[no_mangle]
pub extern "C" fn mouse_released_left(buffer: *const EventBuffer) -> bool {
    unsafe { buffer.as_ref() }.is_some_and(EventBuffer::mouse_released_left)
}

#[no_mangle]
pub extern "C" fn mouse_released_right(buffer: *const EventBuffer) -> bool {
    unsafe { buffer.as_ref() }.is_some_and(EventBuffer::mouse_released_right)
}

pub struct ConsoleInput {
    pub thread_handle: std::thread::JoinHandle<i32>,
    pub buffer: Arc<Mutex<String>>,
    pub finished: Arc<Mutex<bool>>,
}

#[no_mangle]
pub extern "C" fn create_console_reader() -> Box<ConsoleInput> {
    use std::thread;
    let buffer_arc: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let buffer_arc_copy = buffer_arc.clone();
    let finished_arc: Arc<Mutex<bool>> = Arc::new(Mutex::new(false));
    let finished_arc_copy = finished_arc.clone();

    let child = thread::spawn(move || {
        println!("Enter command, or return to close console");
        loop {
            let mut buffer = String::new();
            match std::io::stdin().read_line(&mut buffer) {
                Ok(0) => break,
                Ok(_) => {
                    buffer = buffer.replace('\r', "").replace('\n', " ");
                    if buffer.len() == 1 {
                        break;
                    }
                    let mut writer = buffer_arc
                        .lock()
                        .expect("Unable to acquire console buffer write lock");
                    writer.push_str(&buffer);
                    std::thread::yield_now();
                }
                Err(e) => {
                    println!("Error: {:?}", e);
                    break;
                }
            }
        }
        println!("Console closed");
        let mut finished_lock = finished_arc
            .lock()
            .expect("Unable to acquire console buffer lock");
        *finished_lock = true;
        0
    });

    std::thread::yield_now();
    Box::new(ConsoleInput {
        thread_handle: child,
        buffer: buffer_arc_copy,
        finished: finished_arc_copy,
    })
}

#[no_mangle]
pub extern "C" fn console_is_closed(console: *const ConsoleInput) -> bool {
    let Some(console) = (unsafe { console.as_ref() }) else {
        return true;
    };
    *console
        .finished
        .lock()
        .expect("Unable to acquire console input lock")
}

#[no_mangle]
pub extern "C" fn read_console_buffer(console: *const ConsoleInput) -> *mut libc::c_char {
    let Some(console) = (unsafe { console.as_ref() }) else {
        return std::ptr::null_mut();
    };
    let mut mutex = console
        .buffer
        .lock()
        .expect("Unable to acquire console input lock");
    let retval = std::mem::take(&mut *mutex);
    match CString::new(retval) {
        Ok(s) => s.into_raw(),
        Err(e) => panic!("Unable to read console buffer: {:?}", e),
    }
}

/// `extern void free_console_buffer(char* buffer);`
#[no_mangle]
pub extern "C" fn free_console_buffer(ptr: *mut libc::c_char) {
    if !ptr.is_null() {
        let s = unsafe { CString::from_raw(ptr) };
        drop(s);
    }
}

#[no_mangle]
pub extern "C" fn wait_console_quit(handle: *mut ConsoleInput) {
    if !handle.is_null() {
        let child: Box<ConsoleInput> = unsafe { Box::from_raw(handle) };
        if let Err(e) = child.thread_handle.join() {
            println!("Console thread did not return: {:?}", e);
        }
    }
}
