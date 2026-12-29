// Copyright (C) 2016-2026 Chris Liebert

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io;
use std::path::Path;

#[cfg(feature = "sqlite")]
use crate::dbloader::{DBLoader, DBLoaderError};

const DEFAULT_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/vulkan.vert.spv"));
const DEFAULT_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/vulkan.frag.spv"));
const DEFAULT_SHADOW_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/vulkan_shadow_depth.vert.spv"));
const DEFAULT_SKYBOX_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/skybox.vert.spv"));
const DEFAULT_SKYBOX_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/skybox.frag.spv"));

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
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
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
            vertex_source: include_str!("../../shaders/vulkan.vert").to_string(),
            fragment_source: include_str!("../../shaders/vulkan.frag").to_string(),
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

/// Floating-point precision mode for shader compilation (B-138).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShaderPrecision {
    /// Full 32-bit IEEE floating point across all shader intermediates (default).
    #[default]
    Full,
    /// Relaxed 16-bit (`mediump`) precision on safe color, BRDF, AO, and bloom intermediates.
    Relaxed,
}

impl ShaderPrecision {
    /// Preprocessor define passed to `glslc`/`glslangValidator` (`-D...`), or `None` for full fp32.
    #[must_use]
    pub const fn compiler_define(self) -> Option<&'static str> {
        match self {
            ShaderPrecision::Full => None,
            ShaderPrecision::Relaxed => Some("Q3D_RELAXED_PRECISION=1"),
        }
    }
}

/// Default maximum number of cached shader permutations.
pub const DEFAULT_SHADER_PERMUTATION_CACHE_CAPACITY: usize = 64;

/// Cache key describing a runtime shader permutation (B-098):
/// `(light_count, shadow_cascade_count, ray_tracing_enabled, tonemap_enabled)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShaderPermutationKey {
    /// Active local light count, clamped to `0..=16`.
    pub light_count: u8,
    /// Active directional shadow cascade count, clamped to `1..=3`.
    pub shadow_cascade_count: u8,
    /// Whether hardware ray tracing is enabled.
    pub ray_tracing_enabled: bool,
    /// Whether ACES tonemapping is enabled.
    pub tonemap_enabled: bool,
}

impl ShaderPermutationKey {
    /// Build a normalized permutation key with bounds matching the renderer uniforms.
    #[must_use]
    pub fn new(
        light_count: usize,
        shadow_cascade_count: u32,
        ray_tracing_enabled: bool,
        tonemap_enabled: bool,
    ) -> Self {
        Self {
            light_count: light_count.min(16) as u8,
            shadow_cascade_count: shadow_cascade_count.clamp(1, 3) as u8,
            ray_tracing_enabled,
            tonemap_enabled,
        }
    }
}

/// Bounded LRU cache mapping [`ShaderPermutationKey`] to compiled shader entries
/// (e.g. `vk::ShaderModule` pairs) so runtime toggles reuse compiled shaders
/// without reloading SPIR-V.
#[derive(Debug)]
pub struct ShaderPermutationCache<V> {
    max_entries: usize,
    entries: HashMap<ShaderPermutationKey, V>,
    /// Recency order: front = least recently used, back = most recently used.
    order: VecDeque<ShaderPermutationKey>,
    hits: u64,
    misses: u64,
}

impl<V> ShaderPermutationCache<V> {
    /// Create a cache with the given capacity (minimum 1).
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// Create a cache using [`DEFAULT_SHADER_PERMUTATION_CACHE_CAPACITY`].
    #[must_use]
    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_SHADER_PERMUTATION_CACHE_CAPACITY)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.max_entries
    }

    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[must_use]
    pub fn misses(&self) -> u64 {
        self.misses
    }

    #[must_use]
    pub fn contains(&self, key: &ShaderPermutationKey) -> bool {
        self.entries.contains_key(key)
    }

    fn touch(&mut self, key: ShaderPermutationKey) {
        if let Some(pos) = self.order.iter().position(|k| *k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
    }

    /// Look up an entry, updating LRU recency and hit/miss counters.
    pub fn get(&mut self, key: &ShaderPermutationKey) -> Option<&V> {
        if self.entries.contains_key(key) {
            self.hits += 1;
            self.touch(*key);
            self.entries.get(key)
        } else {
            self.misses += 1;
            None
        }
    }

    /// Insert or replace an entry, returning any displaced/evicted value so GPU
    /// callers can destroy its handles cleanly.
    pub fn insert(
        &mut self,
        key: ShaderPermutationKey,
        value: V,
    ) -> Option<(ShaderPermutationKey, V)> {
        if let Some(old) = self.entries.insert(key, value) {
            self.touch(key);
            return Some((key, old));
        }
        let evicted = if self.entries.len() > self.max_entries {
            self.order
                .pop_front()
                .and_then(|old_key| self.entries.remove(&old_key).map(|v| (old_key, v)))
        } else {
            None
        };
        self.order.push_back(key);
        evicted
    }

    /// Remove a specific entry from the cache.
    pub fn remove(&mut self, key: &ShaderPermutationKey) -> Option<V> {
        let removed = self.entries.remove(key)?;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        Some(removed)
    }

    /// Drain all cached values (for explicit GPU cleanup on shutdown or shader swap).
    pub fn drain_values(&mut self) -> Vec<V> {
        self.order.clear();
        self.entries.drain().map(|(_, v)| v).collect()
    }
}

impl<V> Default for ShaderPermutationCache<V> {
    fn default() -> Self {
        Self::with_default_capacity()
    }
}

/// `extern Shader shader_default(Display display);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn shader_default(display: u64) -> u64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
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
            Err(e) => {
                eprintln!("quick3d: Unable to load default Vulkan shader: {:?}", e);
                0
            }
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in shader_default");
        0
    })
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
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if shader_name_cstr.is_null() {
            eprintln!("quick3d: get_shader_from_dbloader shader_name pointer must not be null");
            return 0;
        }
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
                    match Shader::from_dbloader(&shader_name, dbloader) {
                        Ok(shader) => Some(shader),
                        Err(e) => {
                            eprintln!(
                                "quick3d: Unable to load shader '{}' from database: {:?}",
                                shader_name, e
                            );
                            None
                        }
                    }
                },
            )
        })
        .flatten() else {
            return 0;
        };
        crate::ffi_handles::insert(crate::ffi_handles::SHADER, shader)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in get_shader_from_dbloader");
        0
    })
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
    eprintln!("quick3d: The SQLite feature is not enabled");
    0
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
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if vertex_cstr.is_null() || fragment_cstr.is_null() {
            eprintln!("quick3d: get_shader_from_source source pointer must not be null");
            return 0;
        }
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
        match Shader::from_source(&vertex, &fragment) {
            Ok(shader) => crate::ffi_handles::insert(crate::ffi_handles::SHADER, shader),
            Err(e) => {
                eprintln!("quick3d: Unable to create shader: {:?}", e);
                0
            }
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in get_shader_from_source");
        0
    })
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
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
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
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in shader_source_is_valid");
        false
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shader_permutation_key_clamping_and_equality() {
        let a = ShaderPermutationKey::new(99, 0, true, false);
        let b = ShaderPermutationKey::new(16, 1, true, false);
        assert_eq!(a, b);
        assert_eq!(a.light_count, 16);
        assert_eq!(a.shadow_cascade_count, 1);

        let c = ShaderPermutationKey::new(2, 9, false, true);
        assert_eq!(c.shadow_cascade_count, 3);
        assert_ne!(a, c);
    }

    #[test]
    fn test_shader_permutation_cache_hits_misses_and_lru_eviction() {
        let mut cache = ShaderPermutationCache::new(2);
        let k1 = ShaderPermutationKey::new(0, 1, false, true);
        let k2 = ShaderPermutationKey::new(4, 3, false, true);
        let k3 = ShaderPermutationKey::new(4, 3, true, true);

        assert!(cache.get(&k1).is_none());
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.misses(), 1);

        assert!(cache.insert(k1, "m1").is_none());
        assert!(cache.insert(k2, "m2").is_none());
        assert_eq!(cache.len(), 2);

        // Accessing k1 refreshes it, so k2 becomes the LRU entry.
        assert_eq!(cache.get(&k1), Some(&"m1"));
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 1);

        let evicted = cache.insert(k3, "m3");
        assert_eq!(evicted, Some((k2, "m2")));
        assert!(cache.contains(&k1));
        assert!(!cache.contains(&k2));
        assert!(cache.contains(&k3));

        // Draining empties the cache and returns all remaining entries for cleanup.
        let drained = cache.drain_values();
        assert_eq!(drained.len(), 2);
        assert!(cache.is_empty());
    }
}
