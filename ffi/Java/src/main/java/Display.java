// Copyright (C) 2016-2026 Chris Liebert

public class Display extends Quick3DNativeWrapper {

	private long data;

	public Display(int screenWidth, int screenHeight, String title) {
		this(screenWidth, screenHeight, title, true);
	}

	public Display(int screenWidth, int screenHeight, String title, boolean visible) {
		if (title == null) {
			throw new IllegalArgumentException("Display title must not be null");
		}
		if (visible) {
			data = quick3dwrapper.create_display(screenWidth, screenHeight, title);
		} else {
			data = quick3dwrapper.create_hidden_display(screenWidth, screenHeight, title);
		}
		if (data == 0) {
			throw new IllegalStateException("Failed to create quick3d Display");
		}
	}

	public static Display createHidden(int screenWidth, int screenHeight, String title) {
		return new Display(screenWidth, screenHeight, title, false);
	}

	private long requireOpen() {
		if (data == 0) {
			throw new IllegalStateException("Display has already been disposed");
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
			quick3dwrapper.free_display(data);
			data = 0;
		}
	}

	public void hide() {
		quick3dwrapper.window_hide(requireOpen());
	}

	public void show() {
		quick3dwrapper.window_show(requireOpen());
	}
}
