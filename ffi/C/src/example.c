// Copyright (C) 2016-2026 Chris Liebert

#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "quick3d.h"

static bool ends_with(const char* str, const char* suffix) {
    size_t str_len = strlen(str);
    size_t suffix_len = strlen(suffix);
    if (str_len < suffix_len) {
        return false;
    }
    return strcmp(str + (str_len - suffix_len), suffix) == 0;
}

static bool file_exists(const char* path) {
    FILE* f = fopen(path, "rb");
    if (f != NULL) {
        fclose(f);
        return true;
    }
    return false;
}

static const char* find_default_scene(void) {
    static const char* candidates[] = {
        "test.bin.gz",
        "../../test.bin.gz",
        "../../../test.bin.gz",
        "cache/scene.obj.q3d2.bin",
        "../../cache/scene.obj.q3d2.bin",
        "../../../cache/scene.obj.q3d2.bin"
    };
    size_t count = sizeof(candidates) / sizeof(candidates[0]);
    for (size_t i = 0; i < count; ++i) {
        if (file_exists(candidates[i])) {
            return candidates[i];
        }
    }
    return NULL;
}

int main(int argc, char** argv) {
    const int screen_width = 1280;
    const int screen_height = 720;

    const char* scene_path = (argc > 1) ? argv[1] : find_default_scene();
    if (scene_path == NULL) {
        fprintf(stderr, "Usage: %s <scene.bin.gz | scene.bin | scene.q3d2.bin>\n",
                argc > 0 ? argv[0] : "c_example");
        fprintf(stderr, "Unable to locate default test.bin.gz in working directory or repo root.\n");
        return 1;
    }

    bool is_compressed = ends_with(scene_path, ".bin.gz");
    bool is_binary = !is_compressed && ends_with(scene_path, ".bin");
    if (!is_compressed && !is_binary) {
        fprintf(stderr,
                "Unsupported scene extension for C FFI: '%s'\n"
                "Pass a .bin.gz or .bin / .q3d2.bin file (see src/renderer.rs for C FFI exports).\n",
                scene_path);
        return 1;
    }

    if (!file_exists(scene_path)) {
        fprintf(stderr, "Scene file not found: %s\n", scene_path);
        return 1;
    }

    /* Create hidden display during Vulkan & scene initialization, then reveal. */
    uint64_t display = create_hidden_display(screen_width, screen_height, "Quick3D C Example (Vulkan)");
    uint64_t shader = shader_default(display);
    uint64_t renderer = is_compressed
        ? create_renderer_from_compressed_binary(scene_path, display)
        : create_renderer_from_binary(scene_path, display);

    /* Position camera in an elevated 3/4 view matching the modernized Rust example. */
    uint64_t camera = create_camera((float)screen_width, (float)screen_height);
    camera = camera_aim(camera, 50.0, -28.0);
    camera = camera_move_backward(camera, 12.5f);

    window_show(display);

    bool running = true;
    bool key_forward = false;
    bool key_backward = false;
    bool key_left = false;
    bool key_right = false;
    bool key_sprint = false;

    bool dragging = false;
    bool has_last_mouse = false;
    int last_mouse_x = 0;
    int last_mouse_y = 0;

    const float base_speed = 0.08f;
    const double mouse_sensitivity = 0.35;

    while (running) {
        render(renderer, shader, camera, display);

        uint64_t events = get_events(display);
        if (display_closed(events) || key_pressed(events, ESCAPE)) {
            running = false;
        }

        if (key_pressed(events, W) || key_pressed(events, UP)) {
            key_forward = true;
        }
        if (key_released(events, W) || key_released(events, UP)) {
            key_forward = false;
        }
        if (key_pressed(events, S) || key_pressed(events, DOWN)) {
            key_backward = true;
        }
        if (key_released(events, S) || key_released(events, DOWN)) {
            key_backward = false;
        }
        if (key_pressed(events, A) || key_pressed(events, LEFT)) {
            key_left = true;
        }
        if (key_released(events, A) || key_released(events, LEFT)) {
            key_left = false;
        }
        if (key_pressed(events, D) || key_pressed(events, RIGHT)) {
            key_right = true;
        }
        if (key_released(events, D) || key_released(events, RIGHT)) {
            key_right = false;
        }
        if (key_pressed(events, LSHIFT) || key_pressed(events, RSHIFT)) {
            key_sprint = true;
        }
        if (key_released(events, LSHIFT) || key_released(events, RSHIFT)) {
            key_sprint = false;
        }

        if (mouse_pressed_left(events)) {
            dragging = true;
            has_last_mouse = false;
        }
        if (mouse_released_left(events)) {
            dragging = false;
            has_last_mouse = false;
        }

        uint64_t mouse = mouse_moved(events);
        int mouse_x_pos = mouse_x(mouse);
        int mouse_y_pos = mouse_y(mouse);
        if (mouse != 0 && (mouse_x_pos != 0 || mouse_y_pos != 0)) {
            if (dragging) {
                if (has_last_mouse) {
                    double dx = (double)(last_mouse_x - mouse_x_pos) * mouse_sensitivity;
                    double dy = (double)(last_mouse_y - mouse_y_pos) * mouse_sensitivity;
                    camera = camera_aim(camera, dx, dy);
                }
                has_last_mouse = true;
            }
            last_mouse_x = mouse_x_pos;
            last_mouse_y = mouse_y_pos;
        }
        free_mouse(mouse);
        free_events(events);

        float speed = key_sprint ? (base_speed * 2.5f) : base_speed;
        if (key_forward) {
            camera = camera_move_forward(camera, speed);
        }
        if (key_backward) {
            camera = camera_move_backward(camera, speed);
        }
        if (key_left) {
            camera = camera_move_left(camera, speed);
        }
        if (key_right) {
            camera = camera_move_right(camera, speed);
        }

        thread_sleep(1);
    }

    free_shader(shader);
    free_renderer(renderer);
    free_camera(camera);
    free_display(display);
    return 0;
}
