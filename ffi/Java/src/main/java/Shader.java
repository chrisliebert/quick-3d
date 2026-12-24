// Copyright (C) 2016-2026 Chris Liebert

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;

public class Shader extends Quick3DNativeWrapper {

	private final Display display;
	private long data;
	private final String vertexFilename;
	private final String fragmentFilename;
	private String vertexSource;
	private String fragmentSource;

	private Shader(
		long ptr,
		Display display,
		String vertexFilename,
		String fragmentFilename,
		String vertexSource,
		String fragmentSource
	) {
		if (ptr == 0) {
			throw new IllegalStateException("Failed to create quick3d Shader");
		}
		this.data = ptr;
		this.display = display;
		this.vertexFilename = vertexFilename;
		this.fragmentFilename = fragmentFilename;
		this.vertexSource = vertexSource;
		this.fragmentSource = fragmentSource;
	}

	public Shader(String vertexFilename, String fragmentFilename, Display display) throws IOException {
		if (vertexFilename == null || fragmentFilename == null) {
			throw new IllegalArgumentException("Shader filenames must not be null");
		}
		if (display == null || display.isDisposed()) {
			throw new IllegalArgumentException("Display must be open");
		}
		this.display = display;
		this.vertexFilename = vertexFilename;
		this.fragmentFilename = fragmentFilename;
		this.vertexSource = loadSourceFile(vertexFilename);
		this.fragmentSource = loadSourceFile(fragmentFilename);
		this.data = quick3dwrapper.get_shader_from_source(vertexSource, fragmentSource, display.getPointer());
		if (this.data == 0) {
			throw new IllegalStateException("Failed to compile Shader from source");
		}
	}

	public static Shader createDefault(Display display) {
		if (display == null || display.isDisposed()) {
			throw new IllegalArgumentException("Display must be open");
		}
		long ptr = quick3dwrapper.shader_default(display.getPointer());
		return new Shader(ptr, display, null, null, null, null);
	}

	public static Shader fromSource(String vertexSource, String fragmentSource, Display display) {
		if (vertexSource == null || fragmentSource == null) {
			throw new IllegalArgumentException("Shader source strings must not be null");
		}
		if (display == null || display.isDisposed()) {
			throw new IllegalArgumentException("Display must be open");
		}
		long ptr = quick3dwrapper.get_shader_from_source(
			vertexSource,
			fragmentSource,
			display.getPointer()
		);
		return new Shader(ptr, display, null, null, vertexSource, fragmentSource);
	}

	public static Shader fromDbLoader(String name, long dbLoader, Display display) {
		if (name == null || dbLoader == 0) {
			throw new IllegalArgumentException("Shader name must not be null and DBLoader handle must be nonzero");
		}
		if (display == null || display.isDisposed()) {
			throw new IllegalArgumentException("Display must be open");
		}
		long ptr = quick3dwrapper.get_shader_from_dbloader(name, dbLoader, display.getPointer());
		return new Shader(ptr, display, null, null, null, null);
	}

	public static boolean isSourceValid(String vertexSource, String fragmentSource, Display display) {
		if (vertexSource == null || fragmentSource == null || display == null || display.isDisposed()) {
			return false;
		}
		return quick3dwrapper.shader_source_is_valid(vertexSource, fragmentSource, display.getPointer());
	}

	private static String loadSourceFile(String filename) throws IOException {
		byte[] bytes = Files.readAllBytes(Paths.get(filename));
		return new String(bytes, StandardCharsets.UTF_8);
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
			quick3dwrapper.free_shader(data);
			data = 0;
		}
	}

	public void reload() throws IOException {
		if (vertexFilename == null || fragmentFilename == null) {
			return;
		}
		if (display.isDisposed()) {
			throw new IllegalStateException("Display has already been disposed");
		}
		String nextVertex = loadSourceFile(vertexFilename);
		String nextFragment = loadSourceFile(fragmentFilename);
		vertexSource = nextVertex;
		fragmentSource = nextFragment;
		if (quick3dwrapper.shader_source_is_valid(vertexSource, fragmentSource, display.getPointer())) {
			long next = quick3dwrapper.get_shader_from_source(
				vertexSource,
				fragmentSource,
				display.getPointer()
			);
			if (next != 0) {
				if (data != 0) {
					quick3dwrapper.free_shader(data);
				}
				data = next;
			}
		}
	}

	public boolean isValid() {
		if (vertexSource == null || fragmentSource == null) {
			return data != 0;
		}
		if (display.isDisposed()) {
			return false;
		}
		return quick3dwrapper.shader_source_is_valid(vertexSource, fragmentSource, display.getPointer());
	}
}
