// Copyright (C) 2016-2026 Chris Liebert

#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "quick3d.h"

static bool file_exists(const char* path) {
    FILE* f = fopen(path, "rb");
    if (f != NULL) {
        fclose(f);
        return true;
    }
    return false;
}

static const char* find_test_scene(void) {
    static const char* candidates[] = {
        "test.bin.gz",
        "../../test.bin.gz",
        "../../../test.bin.gz"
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
    const int width = 640;
    const int height = 480;
    const char* scene_path = (argc > 1) ? argv[1] : find_test_scene();

    uint64_t display = create_hidden_display(width, height, "Quick3D C FFI Test");
    assert(display != 0);

    uint64_t camera = create_camera((float)width, (float)height);
    assert(camera != 0);
    camera = camera_move_backward(camera, 8.0f);
    camera = camera_move_forward(camera, 1.0f);
    camera = camera_move_left(camera, 0.5f);
    camera = camera_move_right(camera, 0.5f);
    camera = camera_aim(camera, 15.0, -10.0);
    assert(camera != 0);

    uint64_t shader = shader_default(display);
    assert(shader != 0);
    assert(shader_source_is_valid("void main(){}", "void main(){}", display));
    assert(!shader_source_is_valid("", "", display));

    uint64_t events = get_events(display);
    assert(events != 0);
    assert(!display_closed(events));
    assert(!key_pressed(events, ESCAPE));
    assert(!key_released(events, W));
    assert(!mouse_pressed_left(events));
    assert(!mouse_pressed_right(events));
    assert(!mouse_released_left(events));
    assert(!mouse_released_right(events));
    uint64_t mouse = mouse_moved(events);
    assert(mouse != 0);
    (void)mouse_x(mouse);
    (void)mouse_y(mouse);
    free_mouse(mouse);
    free_events(events);

    if (scene_path != NULL && file_exists(scene_path)) {
        uint64_t renderer = create_renderer_from_compressed_binary(scene_path, display);
        assert(renderer != 0);
        render(renderer, shader, camera, display);
        free_renderer(renderer);
    }

    thread_sleep(10);
    thread_yield();

    free_shader(shader);
    free_camera(camera);
    free_display(display);
    return 0;
}
