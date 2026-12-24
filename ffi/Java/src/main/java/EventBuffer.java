// Copyright (C) 2016-2026 Chris Liebert

public class EventBuffer extends Quick3DNativeWrapper {

	private long data;

	public static final class MousePosition {
		public final int x;
		public final int y;

		public MousePosition(int x, int y) {
			this.x = x;
			this.y = y;
		}
	}

	public EventBuffer(Display display) {
		if (display == null || display.isDisposed()) {
			throw new IllegalArgumentException("Display must be open");
		}
		data = quick3dwrapper.get_events(display.getPointer());
		if (data == 0) {
			throw new IllegalStateException("Failed to poll EventBuffer from Display");
		}
	}

	private long requireOpen() {
		if (data == 0) {
			throw new IllegalStateException("EventBuffer has already been disposed");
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
			quick3dwrapper.free_events(data);
			data = 0;
		}
	}

	public boolean closed() {
		return quick3dwrapper.display_closed(requireOpen());
	}

	public boolean isEmpty() {
		return quick3dwrapper.events_empty(requireOpen());
	}

	public void printEvents() {
		quick3dwrapper.print_events(requireOpen());
	}

	public boolean key_pressed(KeyCode keycode) {
		return isKeyPressed(keycode);
	}

	public boolean isKeyPressed(KeyCode keycode) {
		if (keycode == null) {
			return false;
		}
		return quick3dwrapper.key_pressed(requireOpen(), keycode.swigValue());
	}

	public boolean key_released(KeyCode keycode) {
		return isKeyReleased(keycode);
	}

	public boolean isKeyReleased(KeyCode keycode) {
		if (keycode == null) {
			return false;
		}
		return quick3dwrapper.key_released(requireOpen(), keycode.swigValue());
	}

	public boolean isMousePressedLeft() {
		return quick3dwrapper.mouse_pressed_left(requireOpen());
	}

	public boolean isMousePressedRight() {
		return quick3dwrapper.mouse_pressed_right(requireOpen());
	}

	public boolean isMouseReleasedLeft() {
		return quick3dwrapper.mouse_released_left(requireOpen());
	}

	public boolean isMouseReleasedRight() {
		return quick3dwrapper.mouse_released_right(requireOpen());
	}

	public MousePosition mouseMoved() {
		long mouse = quick3dwrapper.mouse_moved(requireOpen());
		if (mouse == 0) {
			return null;
		}
		try {
			return new MousePosition(quick3dwrapper.mouse_x(mouse), quick3dwrapper.mouse_y(mouse));
		} finally {
			quick3dwrapper.free_mouse(mouse);
		}
	}
}
