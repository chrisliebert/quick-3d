// Copyright (C) 2016-2026 Chris Liebert

import java.awt.event.WindowEvent;
import java.io.IOException;
import java.util.concurrent.locks.Condition;
import javax.swing.SwingUtilities;

public class Quick3DThread implements Runnable {
	private final int displayWidth = 1280;
	private final int displayHeight = 720;
	private final Thread displayThread;
	private final ShaderDebuggerFrame parent;

	public Quick3DThread(ShaderDebuggerFrame parent) {
		this.parent = parent;
		this.displayThread = new Thread(this, "quick3d-render-thread");
		this.displayThread.start();
	}

	@Override
	public void run() {
		Display display = null;
		Shader shader = null;
		Renderer renderer = null;
		Camera camera = null;

		try {
			String dataPath = parent.getDataFilePath();
			Condition ready = parent.getReadyCondition();
			parent.getReadyLock().lock();
			try {
				ready.await();
			} finally {
				parent.getReadyLock().unlock();
			}

			display = Display.createHidden(displayWidth, displayHeight, "Quick3D Shader Debugger (Vulkan)");
			parent.setLoadButtonText("Loading Data");
			renderer = new Renderer(dataPath, display);
			parent.setLoadButtonText("Data Loaded");
			camera = new Camera((float) displayWidth, (float) displayHeight);
			camera.aim(50.0, -28.0);
			camera.moveBackward(12.5f);

			String vertPath = parent.getVertexShaderFilePath();
			String fragPath = parent.getFragmentShaderFilePath();
			if (vertPath != null && fragPath != null) {
				shader = new Shader(vertPath, fragPath, display);
			} else {
				shader = Shader.createDefault(display);
			}

			display.show();

			boolean running = true;
			boolean keyForward = false;
			boolean keyBackward = false;
			boolean keyLeft = false;
			boolean keyRight = false;
			boolean keySprint = false;
			boolean dragging = false;
			boolean hasLastMouse = false;
			int lastMouseX = 0;
			int lastMouseY = 0;

			final float baseSpeed = 0.08f;
			final double mouseSensitivity = 0.35;

			while (running) {
				shader.reload();
				if (!shader.isValid()) {
					parent.checkValid();
					SwingUtilities.invokeLater(parent::updateShaderStatusColor);
					parent.getReadyLock().lock();
					try {
						ready.await();
					} finally {
						parent.getReadyLock().unlock();
					}
					continue;
				}

				renderer.render(shader, camera);

				try (EventBuffer events = new EventBuffer(display)) {
					if (events.closed() || events.isKeyPressed(KeyCode.ESCAPE)) {
						running = false;
					}

					if (events.isKeyPressed(KeyCode.W) || events.isKeyPressed(KeyCode.UP)) {
						keyForward = true;
					}
					if (events.isKeyReleased(KeyCode.W) || events.isKeyReleased(KeyCode.UP)) {
						keyForward = false;
					}
					if (events.isKeyPressed(KeyCode.S) || events.isKeyPressed(KeyCode.DOWN)) {
						keyBackward = true;
					}
					if (events.isKeyReleased(KeyCode.S) || events.isKeyReleased(KeyCode.DOWN)) {
						keyBackward = false;
					}
					if (events.isKeyPressed(KeyCode.A) || events.isKeyPressed(KeyCode.LEFT)) {
						keyLeft = true;
					}
					if (events.isKeyReleased(KeyCode.A) || events.isKeyReleased(KeyCode.LEFT)) {
						keyLeft = false;
					}
					if (events.isKeyPressed(KeyCode.D) || events.isKeyPressed(KeyCode.RIGHT)) {
						keyRight = true;
					}
					if (events.isKeyReleased(KeyCode.D) || events.isKeyReleased(KeyCode.RIGHT)) {
						keyRight = false;
					}
					if (events.isKeyPressed(KeyCode.LSHIFT) || events.isKeyPressed(KeyCode.RSHIFT)) {
						keySprint = true;
					}
					if (events.isKeyReleased(KeyCode.LSHIFT) || events.isKeyReleased(KeyCode.RSHIFT)) {
						keySprint = false;
					}

					if (events.isMousePressedLeft()) {
						dragging = true;
						hasLastMouse = false;
					}
					if (events.isMouseReleasedLeft()) {
						dragging = false;
						hasLastMouse = false;
					}

					EventBuffer.MousePosition mouse = events.mouseMoved();
					if (mouse != null && (mouse.x != 0 || mouse.y != 0)) {
						if (dragging) {
							if (hasLastMouse) {
								double dx = (double) (lastMouseX - mouse.x) * mouseSensitivity;
								double dy = (double) (lastMouseY - mouse.y) * mouseSensitivity;
								camera.aim(dx, dy);
							}
							hasLastMouse = true;
						}
						lastMouseX = mouse.x;
						lastMouseY = mouse.y;
					}
				}

				float speed = keySprint ? (baseSpeed * 2.5f) : baseSpeed;
				if (keyForward) {
					camera.moveForward(speed);
				}
				if (keyBackward) {
					camera.moveBackward(speed);
				}
				if (keyLeft) {
					camera.moveLeft(speed);
				}
				if (keyRight) {
					camera.moveRight(speed);
				}

				quick3dwrapper.thread_sleep(1);
			}

			SwingUtilities.invokeLater(() ->
				parent.dispatchEvent(new WindowEvent(parent, WindowEvent.WINDOW_CLOSING))
			);
		} catch (InterruptedException e) {
			Thread.currentThread().interrupt();
		} catch (IOException e) {
			e.printStackTrace();
		} finally {
			if (camera != null) {
				camera.dispose();
			}
			if (renderer != null) {
				renderer.dispose();
			}
			if (shader != null) {
				shader.dispose();
			}
			if (display != null) {
				display.dispose();
			}
		}
	}

	public Thread getThread() {
		return displayThread;
	}
}
