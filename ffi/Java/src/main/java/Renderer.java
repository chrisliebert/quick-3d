// Copyright (C) 2016-2026 Chris Liebert

public class Renderer extends Quick3DNativeWrapper {
	private final Display display;
	private long data;

	private Renderer(long ptr, Display display) {
		if (ptr == 0) {
			throw new IllegalStateException("Failed to create quick3d Renderer");
		}
		this.display = display;
		this.data = ptr;
	}

	public Renderer(String filename, Display display) {
		if (filename == null) {
			throw new IllegalArgumentException("Scene filename must not be null");
		}
		if (display == null || display.isDisposed()) {
			throw new IllegalArgumentException("Display must be open");
		}
		this.display = display;
		if (filename.endsWith(".obj")) {
			this.data = quick3dwrapper.create_renderer_from_obj(filename, display.getPointer());
		} else if (filename.endsWith(".bin.gz")) {
			this.data = quick3dwrapper.create_renderer_from_compressed_binary(filename, display.getPointer());
		} else if (filename.endsWith(".bin")) {
			this.data = quick3dwrapper.create_renderer_from_binary(filename, display.getPointer());
		} else {
			throw new IllegalArgumentException(
				"Unsupported scene extension for Java FFI (expected .obj, .bin.gz, .bin, or .q3d2.bin): " + filename
			);
		}
		if (this.data == 0) {
			throw new IllegalStateException("Failed to create quick3d Renderer for " + filename);
		}
	}

	public static Renderer fromObj(String filename, Display display) {
		if (filename == null) {
			throw new IllegalArgumentException("Scene filename must not be null");
		}
		if (display == null || display.isDisposed()) {
			throw new IllegalArgumentException("Display must be open");
		}
		return new Renderer(
			quick3dwrapper.create_renderer_from_obj(filename, display.getPointer()),
			display
		);
	}

	public static Renderer fromBinary(String filename, Display display) {
		if (filename == null) {
			throw new IllegalArgumentException("Scene filename must not be null");
		}
		if (display == null || display.isDisposed()) {
			throw new IllegalArgumentException("Display must be open");
		}
		return new Renderer(
			quick3dwrapper.create_renderer_from_binary(filename, display.getPointer()),
			display
		);
	}

	public static Renderer fromCompressedBinary(String filename, Display display) {
		if (filename == null) {
			throw new IllegalArgumentException("Scene filename must not be null");
		}
		if (display == null || display.isDisposed()) {
			throw new IllegalArgumentException("Display must be open");
		}
		return new Renderer(
			quick3dwrapper.create_renderer_from_compressed_binary(filename, display.getPointer()),
			display
		);
	}

	public static Renderer fromDbLoader(long dbLoader, Display display) {
		if (dbLoader == 0) {
			throw new IllegalArgumentException("DBLoader handle must not be zero");
		}
		if (display == null || display.isDisposed()) {
			throw new IllegalArgumentException("Display must be open");
		}
		return new Renderer(
			quick3dwrapper.create_renderer_from_db_loader(dbLoader, display.getPointer()),
			display
		);
	}

	public void setSkyboxEnabled(boolean enabled) {
		quick3dwrapper.renderer_set_skybox_enabled(requireOpen(), enabled);
	}

	public boolean isSkyboxEnabled() {
		return quick3dwrapper.renderer_is_skybox_enabled(requireOpen());
	}

	public void setShadowsEnabled(boolean enabled) {
		quick3dwrapper.renderer_set_shadows_enabled(requireOpen(), enabled);
	}

	public boolean isShadowsEnabled() {
		return quick3dwrapper.renderer_is_shadows_enabled(requireOpen());
	}

	public void setReflectionsEnabled(boolean enabled) {
		quick3dwrapper.renderer_set_reflections_enabled(requireOpen(), enabled);
	}

	public boolean isReflectionsEnabled() {
		return quick3dwrapper.renderer_is_reflections_enabled(requireOpen());
	}

	public void setRayTracingEnabled(boolean enabled) {
		quick3dwrapper.renderer_set_ray_tracing_enabled(requireOpen(), enabled);
	}

	public boolean isRayTracingEnabled() {
		return quick3dwrapper.renderer_is_ray_tracing_enabled(requireOpen());
	}

	public boolean isRayTracingSupported() {
		return quick3dwrapper.renderer_is_ray_tracing_supported(requireOpen());
	}

	public void setForwardPlusEnabled(boolean enabled) {
		quick3dwrapper.renderer_set_forward_plus_enabled(requireOpen(), enabled);
	}

	public boolean isForwardPlusEnabled() {
		return quick3dwrapper.renderer_is_forward_plus_enabled(requireOpen());
	}

	public void setLocalLightsEnabled(boolean enabled) {
		quick3dwrapper.renderer_set_local_lights_enabled(requireOpen(), enabled);
	}

	public boolean isLocalLightsEnabled() {
		return quick3dwrapper.renderer_is_local_lights_enabled(requireOpen());
	}

	public int addPointLight(
		float x,
		float y,
		float z,
		float r,
		float g,
		float b,
		float intensity,
		float range
	) {
		return quick3dwrapper.renderer_add_point_light(requireOpen(), x, y, z, r, g, b, intensity, range);
	}

	public int addSpotLight(
		float x,
		float y,
		float z,
		float r,
		float g,
		float b,
		float intensity,
		float range,
		float dx,
		float dy,
		float dz,
		float innerCone,
		float outerCone
	) {
		return quick3dwrapper.renderer_add_spot_light(
			requireOpen(), x, y, z, r, g, b, intensity, range, dx, dy, dz, innerCone, outerCone
		);
	}

	public boolean removeLight(int lightId) {
		return quick3dwrapper.renderer_remove_light(requireOpen(), lightId);
	}

	public boolean setLightTransform(int lightId, float x, float y, float z, float dx, float dy, float dz) {
		return quick3dwrapper.renderer_set_light_transform(requireOpen(), lightId, x, y, z, dx, dy, dz);
	}

	public int getLightCount() {
		return quick3dwrapper.renderer_light_count(requireOpen());
	}

	public void setShadowCascades(int cascades) {
		quick3dwrapper.renderer_set_shadow_cascades(requireOpen(), cascades);
	}

	public int getShadowCascadeCount() {
		return quick3dwrapper.renderer_shadow_cascade_count(requireOpen());
	}

	public void setTonemappingEnabled(boolean enabled) {
		quick3dwrapper.renderer_set_tonemapping_enabled(requireOpen(), enabled);
	}

	public boolean isTonemappingEnabled() {
		return quick3dwrapper.renderer_is_tonemapping_enabled(requireOpen());
	}

	public void setPostChain(String passes) {
		quick3dwrapper.renderer_set_post_chain(requireOpen(), passes == null ? "" : passes);
	}

	public boolean setPostPassEnabled(String passName, boolean enabled) {
		if (passName == null) {
			throw new IllegalArgumentException("Post pass name must not be null");
		}
		return quick3dwrapper.renderer_set_post_pass_enabled(requireOpen(), passName, enabled);
	}

	public boolean isPostPassEnabled(String passName) {
		if (passName == null) {
			return false;
		}
		return quick3dwrapper.renderer_is_post_pass_enabled(requireOpen(), passName);
	}

	public int getPostPassCount() {
		return quick3dwrapper.renderer_post_pass_count(requireOpen());
	}

	public int addReflectionProbe(float x, float y, float z, float radius) {
		return quick3dwrapper.renderer_add_reflection_probe(requireOpen(), x, y, z, radius);
	}

	public boolean removeReflectionProbe(int probeId) {
		return quick3dwrapper.renderer_remove_reflection_probe(requireOpen(), probeId);
	}

	public boolean bakeReflectionProbes(Shader shader, Camera camera) {
		long rendererPtr = requireOpen();
		if (shader == null || shader.isDisposed()) {
			throw new IllegalArgumentException("Shader must be open");
		}
		if (camera == null || camera.isDisposed()) {
			throw new IllegalArgumentException("Camera must be open");
		}
		return quick3dwrapper.renderer_bake_reflection_probes(
			rendererPtr, shader.getPointer(), camera.getPointer()
		);
	}

	public int getReflectionProbeCount() {
		return quick3dwrapper.renderer_reflection_probe_count(requireOpen());
	}

	public void setAutoInstancingEnabled(boolean enabled) {
		quick3dwrapper.renderer_set_auto_instancing_enabled(requireOpen(), enabled);
	}

	public boolean isAutoInstancingEnabled() {
		return quick3dwrapper.renderer_is_auto_instancing_enabled(requireOpen());
	}

	public void setOitEnabled(boolean enabled) {
		quick3dwrapper.renderer_set_oit_enabled(requireOpen(), enabled);
	}

	public boolean isOitEnabled() {
		return quick3dwrapper.renderer_is_oit_enabled(requireOpen());
	}

	public void setLocalLightShadowsEnabled(boolean enabled) {
		quick3dwrapper.renderer_set_local_light_shadows_enabled(requireOpen(), enabled);
	}

	public boolean isLocalLightShadowsEnabled() {
		return quick3dwrapper.renderer_is_local_light_shadows_enabled(requireOpen());
	}

	public boolean getShaderPermutationCacheStats(
		SWIGTYPE_p_unsigned_long_long outEntries,
		SWIGTYPE_p_unsigned_long_long outHits,
		SWIGTYPE_p_unsigned_long_long outMisses
	) {
		return quick3dwrapper.renderer_shader_permutation_cache_stats(
			requireOpen(), outEntries, outHits, outMisses
		);
	}

	public boolean setMeshSkinInfluences(
		int meshIndex,
		int meshGen,
		SWIGTYPE_p_unsigned_short jointsU16,
		SWIGTYPE_p_float weightsF32,
		int vertexCount
	) {
		return quick3dwrapper.renderer_set_mesh_skin_influences(
			requireOpen(), meshIndex, meshGen, jointsU16, weightsF32, vertexCount
		);
	}

	public boolean clearMeshSkinInfluences(int meshIndex, int meshGen) {
		return quick3dwrapper.renderer_clear_mesh_skin_influences(requireOpen(), meshIndex, meshGen);
	}

	public boolean setMeshSkinIndex(int meshIndex, int meshGen, int skinIndex) {
		return quick3dwrapper.renderer_set_mesh_skin_index(requireOpen(), meshIndex, meshGen, skinIndex);
	}

	public boolean setSkinPalette(int skinIndex, SWIGTYPE_p_float matricesColMajor, int jointCount) {
		return quick3dwrapper.renderer_set_skin_palette(requireOpen(), skinIndex, matricesColMajor, jointCount);
	}

	public boolean clearSkinPalette(int skinIndex) {
		return quick3dwrapper.renderer_clear_skin_palette(requireOpen(), skinIndex);
	}

	private long requireOpen() {
		if (data == 0) {
			throw new IllegalStateException("Renderer has already been disposed");
		}
		return data;
	}

	public long getPointer() {
		return data;
	}

	@Override
	public boolean isDisposed() {
		return data == 0;
	}

	@Override
	public void dispose() {
		if (data != 0) {
			quick3dwrapper.free_renderer(data);
			data = 0;
		}
	}

	public void render(Shader shader, Camera camera) {
		long rendererPtr = requireOpen();
		if (display.isDisposed()) {
			throw new IllegalStateException("Display has already been disposed");
		}
		if (shader == null || shader.isDisposed()) {
			throw new IllegalArgumentException("Shader must be open");
		}
		if (camera == null || camera.isDisposed()) {
			throw new IllegalArgumentException("Camera must be open");
		}
		quick3dwrapper.render(rendererPtr, shader.getPointer(), camera.getPointer(), display.getPointer());
	}
}
