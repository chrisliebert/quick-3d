// Copyright (C) 2016-2026 Chris Liebert

#[cfg(feature = "sqlite")]
use std::ffi::CStr;
use std::fs;
use std::io;
use std::path::Path;

#[cfg(feature = "sqlite")]
use crate::dbloader::{DBLoader, DBLoaderError};

const DEFAULT_VERT_SPV: &[u8] = include_bytes!("../shaders/vulkan.vert.spv");
const DEFAULT_FRAG_SPV: &[u8] = include_bytes!("../shaders/vulkan.frag.spv");
const DEFAULT_SHADOW_VERT_SPV: &[u8] = include_bytes!("../shaders/vulkan_shadow_depth.vert.spv");
const DEFAULT_SKYBOX_VERT_SPV: &[u8] = include_bytes!("../shaders/skybox.vert.spv");
const DEFAULT_SKYBOX_FRAG_SPV: &[u8] = include_bytes!("../shaders/skybox.frag.spv");

/// Errors produced when loading or validating Vulkan shaders.
#[derive(Debug)]
pub enum ShaderError {
    IoError(io::Error),
    InvalidSpirv(String),
    DatabaseError(String),
}

impl From<io::Error> for ShaderError {
    fn from(err: io::Error) -> Self {
        ShaderError::IoError(err)
    }
}

/// Compiled SPIR-V shader bundle for the Vulkan rendering pipeline.
#[derive(Clone, Debug)]
pub struct Shader {
    pub name: String,
    pub vertex_spv: Vec<u32>,
    pub fragment_spv: Vec<u32>,
    pub shadow_vertex_spv: Vec<u32>,
    pub skybox_vertex_spv: Vec<u32>,
    pub skybox_fragment_spv: Vec<u32>,
    pub vertex_source: String,
    pub fragment_source: String,
}

fn bytes_to_words(bytes: &[u8]) -> Result<Vec<u32>, ShaderError> {
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(ShaderError::InvalidSpirv(format!(
            "SPIR-V byte length {} must be a non-zero multiple of 4",
            bytes.len()
        )));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // SPIR-V magic number: 0x07230203
    if words.first().copied() != Some(0x0723_0203) {
        return Err(ShaderError::InvalidSpirv(
            "missing SPIR-V magic header 0x07230203".to_string(),
        ));
    }
    Ok(words)
}

impl Shader {
    /// Load the built-in Vulkan SPIR-V shaders (with directional shadow and skybox support).
    pub fn default_vulkan() -> Result<Self, ShaderError> {
        Ok(Self {
            name: "default".to_string(),
            vertex_spv: bytes_to_words(DEFAULT_VERT_SPV)?,
            fragment_spv: bytes_to_words(DEFAULT_FRAG_SPV)?,
            shadow_vertex_spv: bytes_to_words(DEFAULT_SHADOW_VERT_SPV)?,
            skybox_vertex_spv: bytes_to_words(DEFAULT_SKYBOX_VERT_SPV)?,
            skybox_fragment_spv: bytes_to_words(DEFAULT_SKYBOX_FRAG_SPV)?,
            vertex_source: include_str!("../shaders/vulkan.vert").to_string(),
            fragment_source: include_str!("../shaders/vulkan.frag").to_string(),
        })
    }

    /// Load custom SPIR-V files for the main vertex and fragment stages,
    /// reusing the built-in shadow depth and skybox shaders.
    pub fn from_spv_files(
        vertex_spv_path: impl AsRef<Path>,
        fragment_spv_path: impl AsRef<Path>,
    ) -> Result<Self, ShaderError> {
        let vert_bytes = fs::read(vertex_spv_path)?;
        let frag_bytes = fs::read(fragment_spv_path)?;
        Ok(Self {
            name: "custom_spv".to_string(),
            vertex_spv: bytes_to_words(&vert_bytes)?,
            fragment_spv: bytes_to_words(&frag_bytes)?,
            shadow_vertex_spv: bytes_to_words(DEFAULT_SHADOW_VERT_SPV)?,
            skybox_vertex_spv: bytes_to_words(DEFAULT_SKYBOX_VERT_SPV)?,
            skybox_fragment_spv: bytes_to_words(DEFAULT_SKYBOX_FRAG_SPV)?,
            vertex_source: String::new(),
            fragment_source: String::new(),
        })
    }

    /// Create a `Shader` carrying GLSL source metadata backed by the default SPIR-V modules,
    /// validating that both sources are non-empty.
    pub fn from_source(vertex_source: &str, fragment_source: &str) -> Result<Self, ShaderError> {
        if vertex_source.trim().is_empty() || fragment_source.trim().is_empty() {
            return Err(ShaderError::InvalidSpirv(
                "vertex and fragment sources must be non-empty".to_string(),
            ));
        }
        let mut shader = Self::default_vulkan()?;
        shader.vertex_source = vertex_source.to_string();
        shader.fragment_source = fragment_source.to_string();
        Ok(shader)
    }

    /// Load shader sources from `DBLoader` (SQLite) when enabled.
    #[cfg(feature = "sqlite")]
    pub fn from_dbloader(shader_name: &str, dbloader: &DBLoader) -> Result<Self, ShaderError> {
        let (vertex_source, fragment_source) = dbloader
            .load_shader_sources(shader_name, "450")
            .or_else(|_| dbloader.load_shader_sources(shader_name, "330"))
            .map_err(|e: DBLoaderError| ShaderError::DatabaseError(format!("{:?}", e)))?;
        let mut shader = Self::default_vulkan()?;
        shader.name = shader_name.to_string();
        shader.vertex_source = vertex_source;
        shader.fragment_source = fragment_source;
        Ok(shader)
    }
}

/// `extern Shader shader_default(Display display);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn shader_default(display: u64) -> u64 {
    if crate::ffi_handles::with::<crate::display::Display, _>(
        display,
        crate::ffi_handles::DISPLAY,
        |_| (),
    )
    .is_none()
    {
        return 0;
    }
    match Shader::default_vulkan() {
        Ok(s) => crate::ffi_handles::insert(crate::ffi_handles::SHADER, s),
        Err(e) => panic!("Unable to load default Vulkan shader: {:?}", e),
    }
}

/// `extern void free_shader(Shader shader);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn free_shader(handle: u64) {
    crate::ffi_handles::remove::<Shader>(handle, crate::ffi_handles::SHADER);
}

/// `extern Shader get_shader_from_dbloader(const char* name, DBLoader dbloader, Display display);`
#[cfg(feature = "sqlite")]
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
/// # Safety
/// `shader_name_cstr` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn get_shader_from_dbloader(
    shader_name_cstr: *const libc::c_char,
    dbloader: u64,
    display: u64,
) -> u64 {
    let Some(shader) = (unsafe {
        crate::ffi_handles::with::<DBLoader, _>(
            dbloader,
            crate::ffi_handles::DB_LOADER,
            |dbloader| {
                if crate::ffi_handles::with::<crate::display::Display, _>(
                    display,
                    crate::ffi_handles::DISPLAY,
                    |_| (),
                )
                .is_none()
                {
                    return None;
                }
                let shader_name = crate::cstr_to_string(shader_name_cstr, "shader_name");
                Some(
                    Shader::from_dbloader(&shader_name, dbloader)
                        .expect("Unable to load shader from database"),
                )
            },
        )
    })
    .flatten() else {
        return 0;
    };
    crate::ffi_handles::insert(crate::ffi_handles::SHADER, shader)
}

#[cfg(not(feature = "sqlite"))]
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
/// # Safety
/// `shader_name_cstr` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn get_shader_from_dbloader(
    _shader_name_cstr: *const libc::c_char,
    _dbloader: u64,
    _display: u64,
) -> u64 {
    panic!("The SQLite feature is not enabled");
}

/// `extern Shader get_shader_from_source(const char* vertex, const char* fragment, Display display);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
/// # Safety
/// Both source arguments must point to valid NUL-terminated C strings.
pub unsafe extern "C" fn get_shader_from_source(
    vertex_cstr: *const libc::c_char,
    fragment_cstr: *const libc::c_char,
    display: u64,
) -> u64 {
    if crate::ffi_handles::with::<crate::display::Display, _>(
        display,
        crate::ffi_handles::DISPLAY,
        |_| (),
    )
    .is_none()
    {
        return 0;
    }
    let vertex = unsafe { crate::cstr_to_string(vertex_cstr, "vertex") };
    let fragment = unsafe { crate::cstr_to_string(fragment_cstr, "fragment") };
    let shader = Shader::from_source(&vertex, &fragment).expect("Unable to create shader");
    crate::ffi_handles::insert(crate::ffi_handles::SHADER, shader)
}

/// `extern bool shader_source_is_valid(const char* vertex, const char* fragment, Display display);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
/// # Safety
/// Both source arguments must point to valid NUL-terminated C strings.
pub unsafe extern "C" fn shader_source_is_valid(
    vertex_cstr: *const libc::c_char,
    fragment_cstr: *const libc::c_char,
    display: u64,
) -> bool {
    if vertex_cstr.is_null()
        || fragment_cstr.is_null()
        || crate::ffi_handles::with::<crate::display::Display, _>(
            display,
            crate::ffi_handles::DISPLAY,
            |_| (),
        )
        .is_none()
    {
        return false;
    }
    let vertex = unsafe { std::ffi::CStr::from_ptr(vertex_cstr).to_string_lossy() };
    let fragment = unsafe { std::ffi::CStr::from_ptr(fragment_cstr).to_string_lossy() };
    Shader::from_source(&vertex, &fragment).is_ok()
}
