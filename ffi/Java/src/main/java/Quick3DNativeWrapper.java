// Copyright (C) 2016-2026 Chris Liebert

public abstract class Quick3DNativeWrapper implements AutoCloseable {

	static {
		try {
			// Load libquick3dwrapper.so on Linux, libquick3dwrapper.dylib on macOS,
			// and quick3dwrapper.dll on Windows.
			System.loadLibrary("quick3dwrapper");
		} catch (UnsatisfiedLinkError e) {
			System.err.println(
				"Native quick3dwrapper library failed to load (java.library.path="
				+ System.getProperty("java.library.path")
				+ "): "
				+ e.getMessage()
			);
			throw e;
		}
	}

	protected final <T> T requireOpen(T handle) {
		if (handle == null) {
			throw new IllegalStateException(getClass().getSimpleName() + " has already been disposed");
		}
		return handle;
	}

	public abstract boolean isDisposed();

	public abstract void dispose();

	@Override
	public void close() {
		dispose();
	}
}
