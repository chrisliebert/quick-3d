/* Copyright (C) 2016-2026 Chris Liebert */
/*
 * C ABI declarations for quick-3d (ash 0.38 / Vulkan 1.2 + winit 0.30).
 *
 * NOTE: This header intentionally avoids C preprocessor directives (#include,
 * #ifndef, #ifdef) so LuaJIT's ffi.cdef() can parse it directly. C/C++ callers
 * must #include <stdbool.h> and <stdint.h> before including "quick3d.h", and
 * C++ callers must wrap the #include in extern "C" { ... } (handled by quick3d.i).
 *
 * Ownership & lifecycle:
 * - Handle typedefs (Camera, Display, Renderer, Shader, EventBuffer, DBLoader,
 *   ConsoleInput) are opaque void* pointers backed by Rust Box<T> allocations.
 *   Release each handle with its matching free_*() (or wait_console_quit()).
 * - camera_aim() and camera_move_*() consume the passed Camera handle and
 *   return a newly allocated Camera handle. Always assign the return value back
 *   to your Camera variable and never reuse the old handle.
 */

typedef void* Camera;
typedef void* DBLoader;
typedef void* Renderer;
typedef void* Shader;
typedef void* Display;
typedef void* ConsoleInput;
typedef void* EventBuffer;

typedef enum KeyCode {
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
} KeyCode;

typedef struct Mouse {
    int x, y;
} Mouse;

/* Display & thread lifecycle */
extern Display create_display(int screen_width, int screen_height, const char* title);
extern Display create_hidden_display(int screen_width, int screen_height, const char* title);
extern void window_hide(Display display);
extern void window_show(Display display);
extern void free_display(Display memory);
extern void thread_sleep(int ms);
extern void thread_yield(void);

/* Camera (camera_aim / camera_move_* / camera_set_aspect consume input Camera and return new handle) */
extern Camera create_camera(float screen_width, float screen_height);
extern Camera camera_look_at(float screen_width, float screen_height, float px, float py, float pz, float tx, float ty, float tz);
extern Camera camera_set_aspect(Camera camera, float screen_width, float screen_height);
extern Camera camera_aim(Camera camera, double x, double y);
extern Camera camera_move_forward(Camera camera, float amount);
extern Camera camera_move_backward(Camera camera, float amount);
extern Camera camera_move_left(Camera camera, float amount);
extern Camera camera_move_right(Camera camera, float amount);
extern void free_camera(Camera camera);

/* Renderer (create_renderer_from_binary supports legacy .bin and Q3D2 .q3d2.bin) */
extern Renderer create_renderer_from_obj(const char* filename, Display display);
extern Renderer create_renderer_from_binary(const char* filename, Display display);
extern Renderer create_renderer_from_compressed_binary(const char* filename, Display display);
extern Renderer create_renderer_from_db_loader(DBLoader loader, Display display);
extern void renderer_set_skybox_enabled(Renderer renderer, bool enabled);
extern bool renderer_is_skybox_enabled(Renderer renderer);
extern void render(Renderer renderer, Shader shader, Camera camera, Display display);
extern void free_renderer(Renderer renderer);

/* Shader (Display parameter is retained for FFI compatibility; ignored by Vulkan SPIR-V) */
extern Shader shader_default(Display display);
extern Shader get_shader_from_dbloader(const char* name, DBLoader dbloader, Display display);
extern Shader get_shader_from_source(const char* vertex, const char* fragment, Display display);
extern bool shader_source_is_valid(const char* vertex, const char* fragment, Display display);
extern void free_shader(Shader shader);

/* Input & window events */
extern EventBuffer get_events(Display display);
extern bool display_closed(EventBuffer event);
extern bool events_empty(EventBuffer events);
extern void print_events(EventBuffer events);
extern bool key_pressed(EventBuffer event, KeyCode keycode);
extern bool key_released(EventBuffer event, KeyCode keycode);
extern bool mouse_pressed_left(EventBuffer event);
extern bool mouse_pressed_right(EventBuffer event);
extern bool mouse_released_left(EventBuffer event);
extern bool mouse_released_right(EventBuffer event);
extern Mouse* mouse_moved(EventBuffer event);
extern void free_mouse(Mouse* mouse);
extern void free_events(EventBuffer events);

/* Asynchronous stdin console reader */
extern ConsoleInput create_console_reader(void);
extern bool console_is_closed(ConsoleInput console);
extern char* read_console_buffer(ConsoleInput console);
extern void free_console_buffer(char* buffer);
extern void wait_console_quit(ConsoleInput console);

/* SQLite loader (create_db_loader, obj2sqlite require --features sqlite) and headless OBJ converters */
extern DBLoader create_db_loader(const char* filename);
extern void free_db_loader(DBLoader dbloader);
extern void obj2sqlite(const char* wavefront, const char* database);
extern void obj2bin(const char* wavefront, const char* filename);
extern void obj2compressed(const char* wavefront, const char* filename);
