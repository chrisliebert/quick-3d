// Copyright (C) 2016-2026 Chris Liebert

using System;
using System.IO;
using Quick3D;

internal static class Program
{
    private static string? FindDefaultScene()
    {
        string[] candidates =
        [
            "test.bin.gz",
            "../../test.bin.gz",
            "../../../test.bin.gz",
            "cache/scene.obj.q3d2.bin",
            "../../cache/scene.obj.q3d2.bin",
            "../../../cache/scene.obj.q3d2.bin",
        ];
        foreach (var candidate in candidates)
        {
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }
        return null;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: Example [--smoke] [<scene.bin.gz | scene.bin | scene.q3d2.bin | scene.obj>]");
        Console.WriteLine("Interactive controls:");
        Console.WriteLine("  W/A/S/D or Arrow keys : Move camera");
        Console.WriteLine("  Left/Right Shift      : Sprint (2.5x speed)");
        Console.WriteLine("  Left Mouse Drag       : Look around");
        Console.WriteLine("  Esc                   : Exit");
    }

    // [STAThread] is required on Windows because winit calls OleInitialize().
    [STAThread]
    private static int Main(string[] args)
    {
        var smokeOnly = false;
        string? explicitScene = null;

        foreach (var arg in args)
        {
            if (arg is "--help" or "-h")
            {
                PrintUsage();
                return 0;
            }
            if (arg == "--smoke")
            {
                smokeOnly = true;
            }
            else if (arg.StartsWith('-'))
            {
                Console.Error.WriteLine($"Unknown option: {arg}");
                PrintUsage();
                return 1;
            }
            else if (explicitScene is null)
            {
                explicitScene = arg;
            }
            else
            {
                Console.Error.WriteLine($"Unexpected extra argument: {arg}");
                PrintUsage();
                return 1;
            }
        }

        var scenePath = explicitScene ?? FindDefaultScene();
        if (scenePath is null)
        {
            PrintUsage();
            Console.Error.WriteLine("Unable to locate default test.bin.gz or cache/scene.obj.q3d2.bin.");
            return 1;
        }
        if (!File.Exists(scenePath))
        {
            Console.Error.WriteLine($"Scene file not found: {scenePath}");
            return 1;
        }

        const int width = 1280;
        const int height = 720;

        using var display = Display.CreateHidden(width, height, "Quick3D .NET Example");
        using var shader = Shader.CreateDefault(display);
        using var renderer = Renderer.FromPath(scenePath, display);
        using var camera = Camera.LookAt(width, height, 7.2f, 4.6f, 11.2f, 1.0f, 1.2f, 1.4f);

        if (smokeOnly)
        {
            renderer.Render(shader, camera, display);
            using var events = display.PollEvents();
            if (events.Closed)
            {
                return 1;
            }
            Console.WriteLine($"PASS: .NET Example smoke render completed for {scenePath}");
            return 0;
        }

        display.Show();

        var running = true;
        var keyForward = false;
        var keyBackward = false;
        var keyLeft = false;
        var keyRight = false;
        var keySprint = false;
        var dragging = false;
        var hasLastMouse = false;
        var lastMouseX = 0;
        var lastMouseY = 0;

        const float baseSpeed = 0.08f;
        const double mouseSensitivity = 0.35;

        while (running)
        {
            renderer.Render(shader, camera, display);

            using var events = display.PollEvents();
            if (events.Closed || events.IsKeyPressed(KeyCode.ESCAPE))
            {
                running = false;
            }

            if (events.IsKeyPressed(KeyCode.W) || events.IsKeyPressed(KeyCode.UP)) keyForward = true;
            if (events.IsKeyReleased(KeyCode.W) || events.IsKeyReleased(KeyCode.UP)) keyForward = false;
            if (events.IsKeyPressed(KeyCode.S) || events.IsKeyPressed(KeyCode.DOWN)) keyBackward = true;
            if (events.IsKeyReleased(KeyCode.S) || events.IsKeyReleased(KeyCode.DOWN)) keyBackward = false;
            if (events.IsKeyPressed(KeyCode.A) || events.IsKeyPressed(KeyCode.LEFT)) keyLeft = true;
            if (events.IsKeyReleased(KeyCode.A) || events.IsKeyReleased(KeyCode.LEFT)) keyLeft = false;
            if (events.IsKeyPressed(KeyCode.D) || events.IsKeyPressed(KeyCode.RIGHT)) keyRight = true;
            if (events.IsKeyReleased(KeyCode.D) || events.IsKeyReleased(KeyCode.RIGHT)) keyRight = false;
            if (events.IsKeyPressed(KeyCode.LSHIFT) || events.IsKeyPressed(KeyCode.RSHIFT)) keySprint = true;
            if (events.IsKeyReleased(KeyCode.LSHIFT) || events.IsKeyReleased(KeyCode.RSHIFT)) keySprint = false;

            if (events.IsMousePressedLeft)
            {
                dragging = true;
                hasLastMouse = false;
            }
            if (events.IsMouseReleasedLeft)
            {
                dragging = false;
                hasLastMouse = false;
            }

            var mouse = events.GetMouseMoved();
            if (dragging)
            {
                if (hasLastMouse)
                {
                    var dx = mouse.X - lastMouseX;
                    var dy = mouse.Y - lastMouseY;
                    if (dx != 0 || dy != 0)
                    {
                        camera.Aim(dx * mouseSensitivity, dy * mouseSensitivity);
                    }
                }
                lastMouseX = mouse.X;
                lastMouseY = mouse.Y;
                hasLastMouse = true;
            }

            var speed = keySprint ? baseSpeed * 2.5f : baseSpeed;
            if (keyForward) camera.MoveForward(speed);
            if (keyBackward) camera.MoveBackward(speed);
            if (keyLeft) camera.MoveLeft(speed);
            if (keyRight) camera.MoveRight(speed);
        }

        return 0;
    }
}
