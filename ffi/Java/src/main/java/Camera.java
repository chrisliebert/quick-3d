// Copyright (C) 2016-2026 Chris Liebert

public class Camera extends Quick3DNativeWrapper {

	private long data;

	private Camera(long ptr) {
		if (ptr == 0) {
			throw new IllegalStateException("Failed to create quick3d Camera");
		}
		this.data = ptr;
	}

	public Camera(float screenWidth, float screenHeight) {
		this(quick3dwrapper.create_camera(screenWidth, screenHeight));
	}

	public static Camera lookAt(
		float screenWidth,
		float screenHeight,
		float px,
		float py,
		float pz,
		float tx,
		float ty,
		float tz
	) {
		return new Camera(
			quick3dwrapper.camera_look_at(screenWidth, screenHeight, px, py, pz, tx, ty, tz)
		);
	}

	private long requireOpen() {
		if (data == 0) {
			throw new IllegalStateException("Camera has already been disposed");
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
			quick3dwrapper.free_camera(data);
			data = 0;
		}
	}

	public void moveForward(float amount) {
		data = quick3dwrapper.camera_move_forward(requireOpen(), amount);
	}

	public void moveBackward(float amount) {
		data = quick3dwrapper.camera_move_backward(requireOpen(), amount);
	}

	public void moveLeft(float amount) {
		data = quick3dwrapper.camera_move_left(requireOpen(), amount);
	}

	public void moveRight(float amount) {
		data = quick3dwrapper.camera_move_right(requireOpen(), amount);
	}

	public void aim(double x, double y) {
		data = quick3dwrapper.camera_aim(requireOpen(), x, y);
	}

	public void setAspect(float screenWidth, float screenHeight) {
		data = quick3dwrapper.camera_set_aspect(requireOpen(), screenWidth, screenHeight);
	}
}
