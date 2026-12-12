// Copyright (C) 2016-2026 Chris Liebert

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

public class Example {

	private static Path findDefaultScene() {
		String[] candidates = {
			"test.bin.gz",
			"../../test.bin.gz",
			"../../../test.bin.gz",
			"cache/scene.obj.q3d2.bin",
			"../../cache/scene.obj.q3d2.bin",
			"../../../cache/scene.obj.q3d2.bin"
		};
		for (String candidate : candidates) {
			Path path = Paths.get(candidate);
			if (Files.isRegularFile(path)) {
				return path;
			}
		}
		return null;
	}

	private static void printUsage() {
		System.out.println("Usage: Example [--smoke] [<scene.bin.gz | scene.bin | scene.q3d2.bin>]");
		System.out.println("Interactive controls:");
		System.out.println("  W/A/S/D or Arrow keys : Move camera");
		System.out.println("  Left/Right Shift      : Sprint (2.5x speed)");
		System.out.println("  Left Mouse Drag       : Look around");
		System.out.println("  Esc                   : Exit");
	}

	public static int run(String[] args) {
		boolean smokeOnly = false;
		String explicitScene = null;

		for (String arg : args) {
			if ("--help".equals(arg) || "-h".equals(arg)) {
				printUsage();
				return 0;
			} else if ("--smoke".equals(arg)) {
				smokeOnly = true;
			} else if (arg.startsWith("-")) {
				System.err.println("Unknown option: " + arg);
				printUsage();
				return 1;
			} else if (explicitScene == null) {
				explicitScene = arg;
			} else {
				System.err.println("Unexpected extra argument: " + arg);
				printUsage();
				return 1;
			}
		}

		Path scenePath = (explicitScene != null) ? Paths.get(explicitScene) : findDefaultScene();
		if (scenePath == null) {
			printUsage();
			System.err.println("Unable to locate default test.bin.gz or cache/scene.obj.q3d2.bin.");
			return 1;
		}

		String sceneStr = scenePath.toString();
		boolean isCompressed = sceneStr.endsWith(".bin.gz");
		boolean isBinary = !isCompressed && sceneStr.endsWith(".bin");
		if (!isCompressed && !isBinary) {
			System.err.println(
				"Unsupported scene extension for Java FFI: '" + sceneStr + "'\n"
				+ "Pass a .bin.gz or .bin / .q3d2.bin file (see quick3d.h for C FFI exports)."
			);
			return 1;
		}

		if (!Files.isRegularFile(scenePath)) {
			System.err.println("Scene file not found: " + sceneStr);
			return 1;
		}

		final int screenWidth = 1280;
		final int screenHeight = 720;

		// Declaration order ensures reverse cleanup: Camera -> Renderer -> Shader -> Display.
		try (
			Display display = Display.createHidden(screenWidth, screenHeight, "Quick3D Java Example (Vulkan)");
			Shader shader = Shader.createDefault(display);
			Renderer renderer = new Renderer(sceneStr, display);
			Camera camera = new Camera((float) screenWidth, (float) screenHeight)
		) {
			// Position camera in an elevated 3/4 view matching the modernized C/Python/Rust examples.
			camera.aim(50.0, -28.0);
			camera.moveBackward(12.5f);

			if (smokeOnly) {
				renderer.render(shader, camera);
				try (EventBuffer events = new EventBuffer(display)) {
					if (events.closed()) {
						return 1;
					}
				}
				System.out.println("PASS: Java Example smoke render completed for " + sceneStr);
				return 0;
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
		}

		return 0;
	}

	public static void main(String[] args) {
		int exitCode = run(args);
		if (exitCode != 0) {
			System.exit(exitCode);
		}
	}
}
