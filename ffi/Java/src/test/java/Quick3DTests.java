// Copyright (C) 2016-2026 Chris Liebert

import static org.junit.Assert.*;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import org.junit.Test;

public class Quick3DTests {

	private static Path findTestScene() {
		String[] candidates = {
			"test.bin.gz",
			"../../test.bin.gz",
			"../../../test.bin.gz"
		};
		for (String candidate : candidates) {
			Path path = Paths.get(candidate);
			if (Files.isRegularFile(path)) {
				return path;
			}
		}
		return null;
	}

	private static void writeMinimalQ3d2Scene(Path path) throws IOException {
		ByteArrayOutputStream out = new ByteArrayOutputStream();
		out.write("Q3D2".getBytes(StandardCharsets.US_ASCII));
		writeU32(out, 1);
		writeString(out, "q3d2_mat");
		writeF32(out, 0.9f);
		writeF32(out, 0.85f);
		writeF32(out, 0.8f);
		writeString(out, "");
		writeU32(out, 1);
		writeString(out, "q3d2_tri");
		writeU32(out, 0);
		writeF32(out, 1.0f);
		writeF32(out, 0.0f);
		writeF32(out, 0.0f);
		writeF32(out, 0.0f);
		float[] identity = {
			1f, 0f, 0f, 0f,
			0f, 1f, 0f, 0f,
			0f, 0f, 1f, 0f,
			0f, 0f, 0f, 1f
		};
		for (float m : identity) {
			writeF32(out, m);
		}
		float[][] verts = {
			{0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 1.0f},
			{-0.5f, -0.5f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
			{0.5f, -0.5f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f}
		};
		writeU64(out, verts.length);
		for (float[] v : verts) {
			for (float c : v) {
				writeF32(out, c);
			}
		}
		writeU64(out, 3);
		writeU32(out, 0);
		writeU32(out, 1);
		writeU32(out, 2);
		writeU32(out, 0);
		Files.write(path, out.toByteArray());
	}

	private static void writeString(ByteArrayOutputStream out, String value) throws IOException {
		byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
		writeU32(out, bytes.length);
		out.write(bytes);
	}

	private static void writeU32(ByteArrayOutputStream out, int value) throws IOException {
		ByteBuffer buf = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN);
		buf.putInt(value);
		out.write(buf.array());
	}

	private static void writeU64(ByteArrayOutputStream out, long value) throws IOException {
		ByteBuffer buf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
		buf.putLong(value);
		out.write(buf.array());
	}

	private static void writeF32(ByteArrayOutputStream out, float value) throws IOException {
		ByteBuffer buf = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN);
		buf.putFloat(value);
		out.write(buf.array());
	}

	@Test
	public void cameraAndUtilityTest() {
		assertEquals(0, KeyCode.KEY1.swigValue());
		assertEquals(10, KeyCode.A.swigValue());
		assertEquals(35, KeyCode.Z.swigValue());
		assertEquals(36, KeyCode.ESCAPE.swigValue());
		assertEquals(148, KeyCode.YEN.swigValue());

		Mouse mouse = new Mouse();
		try {
			mouse.setX(42);
			mouse.setY(24);
			assertEquals(42, mouse.getX());
			assertEquals(24, mouse.getY());
		} finally {
			mouse.delete();
		}

		try (Camera camera = new Camera(640.0f, 480.0f)) {
			assertFalse(camera.isDisposed());
			assertNotNull(camera.getPointer());
			camera.moveBackward(8.0f);
			camera.moveForward(1.0f);
			camera.moveLeft(0.5f);
			camera.moveRight(0.5f);
			camera.aim(15.0, -10.0);
		}

		quick3dwrapper.thread_sleep(10);
		quick3dwrapper.thread_yield();
	}

	@Test
	public void hiddenDisplayShaderAndEventsTest() {
		try (
			Display display = Display.createHidden(640, 480, "Quick3D Java FFI Test");
			Shader defaultShader = Shader.createDefault(display);
			Shader sourceShader = Shader.fromSource("void main(){}", "void main(){}", display)
		) {
			assertFalse(display.isDisposed());
			assertNotNull(display.getPointer());
			display.hide();

			assertFalse(defaultShader.isDisposed());
			assertTrue(defaultShader.isValid());
			assertFalse(sourceShader.isDisposed());
			assertTrue(Shader.isSourceValid("void main(){}", "void main(){}", display));
			assertFalse(Shader.isSourceValid("", "", display));

			try (EventBuffer events = new EventBuffer(display)) {
				assertFalse(events.closed());
				assertFalse(events.isKeyPressed(KeyCode.ESCAPE));
				assertFalse(events.isKeyReleased(KeyCode.W));
				assertFalse(events.isMousePressedLeft());
				assertFalse(events.isMousePressedRight());
				assertFalse(events.isMouseReleasedLeft());
				assertFalse(events.isMouseReleasedRight());
				EventBuffer.MousePosition mousePos = events.mouseMoved();
				assertNotNull(mousePos);
			}
		}
	}

	@Test
	public void compressedAndQ3d2RendererTest() throws IOException {
		Path scenePath = findTestScene();
		assertNotNull("Expected test.bin.gz in working directory or repo root", scenePath);

		Path q3d2Temp = Files.createTempFile("q3d_java_ffi_", ".q3d2.bin");
		try {
			writeMinimalQ3d2Scene(q3d2Temp);

			try (
				Display display = Display.createHidden(640, 480, "Quick3D Java Renderer Test");
				Shader shader = Shader.createDefault(display);
				Camera camera = new Camera(640.0f, 480.0f)
			) {
				camera.aim(50.0, -28.0);
				camera.moveBackward(12.5f);

				try (Renderer compressedRenderer = Renderer.fromCompressedBinary(scenePath.toString(), display)) {
					assertFalse(compressedRenderer.isDisposed());
					compressedRenderer.render(shader, camera);
				}

				try (Renderer q3d2Renderer = Renderer.fromBinary(q3d2Temp.toString(), display)) {
					assertFalse(q3d2Renderer.isDisposed());
					q3d2Renderer.render(shader, camera);
				}
			}
		} finally {
			Files.deleteIfExists(q3d2Temp);
		}
	}
}
