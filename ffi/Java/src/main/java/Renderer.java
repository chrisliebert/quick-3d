// Copyright (C) 2016-2026 Chris Liebert

public class Renderer extends Quick3DNativeWrapper {
	private final Display display;
	private SWIGTYPE_p_Renderer data = null;

	private Renderer(SWIGTYPE_p_Renderer ptr, Display display) {
		if (ptr == null) {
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
		if (this.data == null) {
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

	public static Renderer fromDbLoader(SWIGTYPE_p_DBLoader dbLoader, Display display) {
		if (dbLoader == null) {
			throw new IllegalArgumentException("DBLoader pointer must not be null");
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

	private SWIGTYPE_p_Renderer requireOpen() {
		return requireOpen(data);
	}

	public SWIGTYPE_p_Renderer getPointer() {
		return data;
	}

	@Override
	public boolean isDisposed() {
		return data == null;
	}

	@Override
	public void dispose() {
		if (data != null) {
			quick3dwrapper.free_renderer(data);
			data = null;
		}
	}

	public void render(Shader shader, Camera camera) {
		SWIGTYPE_p_Renderer rendererPtr = requireOpen();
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
