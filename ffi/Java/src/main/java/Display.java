// Copyright (C) 2016-2026 Chris Liebert

public class Display extends Quick3DNativeWrapper {

	private SWIGTYPE_p_Display data = null;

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
		if (data == null) {
			throw new IllegalStateException("Failed to create quick3d Display");
		}
	}

	public static Display createHidden(int screenWidth, int screenHeight, String title) {
		return new Display(screenWidth, screenHeight, title, false);
	}

	private SWIGTYPE_p_Display requireOpen() {
		return requireOpen(data);
	}

	public SWIGTYPE_p_Display getPointer() {
		return data;
	}

	public SWIGTYPE_p_void getVoidPointer() {
		return (data == null) ? null : new SWIGTYPE_p_void(SWIGTYPE_p_Display.getCPtr(data), false);
	}

	@Override
	public boolean isDisposed() {
		return data == null;
	}

	@Override
	public void dispose() {
		if (data != null) {
			quick3dwrapper.free_display(data);
			data = null;
		}
	}

	public void hide() {
		quick3dwrapper.window_hide(requireOpen());
	}

	public void show() {
		quick3dwrapper.window_show(requireOpen());
	}
}
