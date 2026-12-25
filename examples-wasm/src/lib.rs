// Copyright(C) 2016-2026 Chris Liebert
// This software is available under the "MIT License" see LICENSE

//! quick-3d WASM export example.
//!
//! Demonstrates the wasm32-unknown-unknown build path for quick-3d.
//! Once B-043 lands (native Vulkan backends gated behind a native-only cfg),
//! this module will route real rendering through quick-3d's public API and a
//! WebGPU/WebGL2 backend. Until then it pulls in quick-3d types that compile
//! for wasm32 (`quick3d::camera::Camera`, glam math) and draws a triangle
//! with raw WebGL2 so the export pipeline itself is exercised end to end.

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

const VERT_SRC: &str = r#"#version 300 es
in vec2 a_position;
void main() {
    gl_Position = vec4(a_position, 0.0, 1.0);
}
"#;

const FRAG_SRC: &str = r#"#version 300 es
precision mediump float;
out vec4 o_color;
void main() {
    o_color = vec4(0.35, 0.65, 0.95, 1.0);
}
"#;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = log)]
    fn console_log(s: &str);
}

/// quick-3d public API surface check that compiles for wasm32.
#[wasm_bindgen(js_name = describeScene)]
pub fn describe_scene() -> String {
    // glam math types are usable from wasm; the Camera type from the quick3d
    // crate is constructed here so the export pulls in quick-3d code.
    let _camera = quick3d::camera::Camera::new(640.0, 480.0);
    let v = glam::vec3(1.0, 2.0, 3.0);
    format!(
        "quick-3d wasm example: glam vector length = {:.3}",
        v.length()
    )
}

/// Attach to a `<canvas id="...">` element and draw a triangle with WebGL2.
#[wasm_bindgen]
pub fn start(canvas_id: &str) -> Result<(), JsValue> {
    console_error_panic_hook::set_once();

    let window = web_sys::window().ok_or_else(|| JsValue::from_str("no global window"))?;
    let document = window
        .document()
        .ok_or_else(|| JsValue::from_str("no document"))?;
    let canvas = document
        .get_element_by_id(canvas_id)
        .ok_or_else(|| JsValue::from_str("canvas element not found"))?
        .dyn_into::<web_sys::HtmlCanvasElement>()?;

    let gl = canvas
        .get_context("webgl2")?
        .ok_or_else(|| JsValue::from_str("WebGL2 is not supported in this browser"))?
        .dyn_into::<web_sys::WebGl2RenderingContext>()?;

    let program = build_program(&gl)?;
    gl.use_program(Some(&program));

    let vertices: [f32; 6] = [-0.7, -0.6, 0.7, -0.6, 0.0, 0.7];
    let buffer = gl
        .create_buffer()
        .ok_or_else(|| JsValue::from_str("create_buffer failed"))?;
    gl.bind_buffer(web_sys::WebGl2RenderingContext::ARRAY_BUFFER, Some(&buffer));
    let vertex_bytes: Vec<u8> = bytemuck::cast_slice(&vertices).to_vec();
    let vertex_array = js_sys::Uint8Array::new_with_length(vertex_bytes.len() as u32);
    vertex_array.copy_from(&vertex_bytes);
    let array_buffer: js_sys::ArrayBuffer = vertex_array.buffer().unchecked_into();
    let view = web_sys::WebGl2RenderingContext::ARRAY_BUFFER;
    gl.buffer_data_with_array_buffer_view(
        view,
        &array_buffer,
        web_sys::WebGl2RenderingContext::STATIC_DRAW,
    );

    let position_attr = gl.get_attrib_location(&program, "a_position");
    gl.enable_vertex_attrib_array(position_attr as u32);
    gl.vertex_attrib_pointer_with_i32(
        position_attr as u32,
        2,
        web_sys::WebGl2RenderingContext::FLOAT,
        false,
        0,
        0,
    );

    gl.clear_color(0.08, 0.09, 0.11, 1.0);
    gl.clear(web_sys::WebGl2RenderingContext::COLOR_BUFFER_BIT);
    gl.draw_arrays(
        web_sys::WebGl2RenderingContext::TRIANGLES,
        0,
        (vertices.len() / 2) as i32,
    );

    console_log(&describe_scene());
    Ok(())
}

fn build_program(gl: &web_sys::WebGl2RenderingContext) -> Result<web_sys::WebGlProgram, JsValue> {
    let compile = |gl: &web_sys::WebGl2RenderingContext,
                   kind,
                   src: &str|
     -> Result<web_sys::WebGlShader, JsValue> {
        let shader = gl
            .create_shader(kind)
            .ok_or_else(|| JsValue::from_str("create_shader failed"))?;
        gl.shader_source(&shader, src);
        gl.compile_shader(&shader);
        if gl
            .get_shader_parameter(&shader, web_sys::WebGl2RenderingContext::COMPILE_STATUS)
            .as_bool()
            == Some(true)
        {
            Ok(shader)
        } else {
            Err(JsValue::from_str(
                &gl.get_shader_info_log(&shader).unwrap_or_default(),
            ))
        }
    };
    let vert = compile(gl, web_sys::WebGl2RenderingContext::VERTEX_SHADER, VERT_SRC)?;
    let frag = compile(
        gl,
        web_sys::WebGl2RenderingContext::FRAGMENT_SHADER,
        FRAG_SRC,
    )?;
    let program = gl
        .create_program()
        .ok_or_else(|| JsValue::from_str("create_program failed"))?;
    gl.attach_shader(&program, &vert);
    gl.attach_shader(&program, &frag);
    gl.link_program(&program);
    if gl
        .get_program_parameter(&program, web_sys::WebGl2RenderingContext::LINK_STATUS)
        .as_bool()
        == Some(true)
    {
        Ok(program)
    } else {
        Err(JsValue::from_str(
            &gl.get_program_info_log(&program).unwrap_or_default(),
        ))
    }
}
