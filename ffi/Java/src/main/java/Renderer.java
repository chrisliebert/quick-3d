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
