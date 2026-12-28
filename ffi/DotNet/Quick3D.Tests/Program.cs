// Copyright (C) 2016-2026 Chris Liebert

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Quick3D;

internal static class Program
{
    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException($"ASSERTION FAILED: {message}");
        }
    }

    private static string FindRepoRoot()
    {
        foreach (var start in new[] { AppContext.BaseDirectory, Directory.GetCurrentDirectory() })
        {
            var dir = new DirectoryInfo(start);
            for (var i = 0; i < 8 && dir is not null; i++)
            {
                if (File.Exists(Path.Combine(dir.FullName, "quick3d.h"))
                    && File.Exists(Path.Combine(dir.FullName, "Cargo.toml")))
                {
                    return dir.FullName;
                }
                dir = dir.Parent;
            }
        }
        throw new FileNotFoundException("Unable to locate quick-3d repository root containing quick3d.h");
    }

    private static void TestAbiMatchesHeader(string repoRoot)
    {
        var headerPath = Path.Combine(repoRoot, "quick3d.h");
        var header = File.ReadAllText(headerPath);
        // Strip /* ... */ block comments.
        var cleaned = Regex.Replace(header, @"/\*.*?\*/", " ", RegexOptions.Singleline);

        // 1. Verify KeyCode enum names and order (149 variants).
        var enumMatch = Regex.Match(cleaned, @"typedef\s+enum\s+KeyCode\s*\{([^}]+)\}\s*KeyCode\s*;");
        Assert(enumMatch.Success, "KeyCode enum not found in quick3d.h");
        var headerKeys = enumMatch.Groups[1].Value
            .Split(',')
            .Select(s => s.Split('=')[0].Trim())
            .Where(s => s.Length > 0)
            .ToArray();
        var managedKeys = Enum.GetNames<KeyCode>();
        Assert(
            managedKeys.SequenceEqual(headerKeys),
            $"KeyCode mismatch: managed={managedKeys.Length}, header={headerKeys.Length}");
        for (var i = 0; i < headerKeys.Length; i++)
        {
            var val = (int)Enum.Parse<KeyCode>(headerKeys[i]);
            Assert(val == i, $"KeyCode.{headerKeys[i]} expected {i}, got {val}");
        }

        // 2. Verify all extern functions in quick3d.h exist in Quick3D.NativeMethods.
        var externNames = new List<string>();
        foreach (var stmt in cleaned.Split(';'))
        {
            var s = stmt.Trim();
            if (!s.StartsWith("extern ", StringComparison.Ordinal))
            {
                continue;
            }
            var m = Regex.Match(s, @"([A-Za-z_][A-Za-z0-9_]*)\s*\(");
            Assert(m.Success, $"Could not parse function name from: {s}");
            externNames.Add(m.Groups[1].Value);
        }
        Assert(externNames.Count == 118, $"Expected 118 externs in quick3d.h, found {externNames.Count}");

        var nativeMethodsType = typeof(Display).Assembly.GetType("Quick3D.NativeMethods")
            ?? throw new InvalidOperationException("Quick3D.NativeMethods type not found");
        var declaredEntryPoints = nativeMethodsType
            .GetMethods(BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public)
            .Select(m => m.GetCustomAttribute<DllImportAttribute>()?.EntryPoint ?? m.Name)
            .ToHashSet(StringComparer.Ordinal);

        var missing = externNames.Where(n => !declaredEntryPoints.Contains(n)).ToArray();
        Assert(
            missing.Length == 0,
            $"NativeMethods is missing quick3d.h exports: {string.Join(", ", missing)}");

        // 3. Verify the managed mouse value type.
        var mSample = new Mouse(12, -34);
        Assert(mSample.X == 12 && mSample.Y == -34, "Mouse constructor fields mismatch");

        Console.WriteLine($"  [ok] ABI drift check ({externNames.Count} exports, {headerKeys.Length} KeyCode variants, managed Mouse value)");
    }

    private static void TestHeadlessConversions(string repoRoot)
    {
        Quick3DUtil.ThreadSleep(1);
        Quick3DUtil.ThreadYield();

        var handleCamera = Camera.Create(320f, 240f);
        handleCamera.MoveBackward(1f);
        handleCamera.Dispose();
        handleCamera.Dispose();
        Assert(handleCamera.IsDisposed, "Camera handle should be disposed idempotently");

        var objPath = Path.Combine(repoRoot, "ffi", "Lua", "models", "test.obj");
        Assert(File.Exists(objPath), $"Missing fixture {objPath}");

        var tmpDir = Path.Combine(Path.GetTempPath(), $"q3d_dotnet_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var binPath = Path.Combine(tmpDir, "out.bin");
            var gzPath = Path.Combine(tmpDir, "out.bin.gz");
            Quick3DUtil.Obj2Bin(objPath, binPath);
            Quick3DUtil.Obj2Compressed(objPath, gzPath);
            Assert(File.Exists(binPath) && new FileInfo(binPath).Length > 0, "Obj2Bin produced empty/missing file");
            Assert(File.Exists(gzPath) && new FileInfo(gzPath).Length > 0, "Obj2Compressed produced empty/missing file");
            Console.WriteLine("  [ok] Obj2Bin / Obj2Compressed + ThreadSleep / ThreadYield");
        }
        finally
        {
            if (Directory.Exists(tmpDir))
            {
                Directory.Delete(tmpDir, recursive: true);
            }
        }
    }

    private static void TestHiddenGpuRender(string repoRoot)
    {
        using var display = Display.CreateHidden(640, 480, "Quick3D .NET Tests");
        using var camera = Camera.Create(640f, 480f);
        camera.MoveBackward(8f).MoveForward(1f).MoveLeft(0.5f).MoveRight(0.5f).Aim(15.0, -10.0).SetAspect(800f, 600f);

        using var lookAtCam = Camera.LookAt(640f, 480f, 7.2f, 4.6f, 11.2f, 1.0f, 1.2f, 1.4f);

        using var defaultShader = Shader.CreateDefault(display);
        Assert(Shader.IsSourceValid("void main(){}", "void main(){}", display), "Expected valid shader source");
        Assert(!Shader.IsSourceValid("", "", display), "Expected empty shader source to be invalid");
        using var customShader = Shader.FromSource("void main(){}", "void main(){}", display);

        using (var events = display.PollEvents())
        {
            Assert(!events.Closed, "Hidden display reported closed");
            Assert(!events.IsKeyPressed(KeyCode.ESCAPE), "ESCAPE should not be pressed");
            Assert(!events.IsKeyReleased(KeyCode.W), "W should not be released");
            Assert(!events.IsMousePressedLeft && !events.IsMousePressedRight, "Mouse buttons should not be pressed");
            Assert(!events.IsMouseReleasedLeft && !events.IsMouseReleasedRight, "Mouse buttons should not be released");
            _ = events.GetMouseMoved();
        }

        var testBinGz = Path.Combine(repoRoot, "test.bin.gz");
        Assert(File.Exists(testBinGz), $"Missing {testBinGz}");
        using (var gzRenderer = Renderer.FromCompressedBinary(testBinGz, display))
        {
            var initialSky = gzRenderer.SkyboxEnabled;
            gzRenderer.SkyboxEnabled = !initialSky;
            Assert(gzRenderer.SkyboxEnabled == !initialSky, "Skybox toggle did not persist");
            gzRenderer.SkyboxEnabled = initialSky;

            // Exercise v0.2.0+ C ABI: linear/sRGB textures, PBR materials, instancing, ray picking, overlay, render_with_extent.
            var albedo = gzRenderer.UploadTexture("dn_albedo", [255, 128, 64, 255], 1, 1, TextureColorSpace.Srgb);
            var normal = gzRenderer.UploadTexture("dn_normal", [128, 128, 255, 255], 1, 1, TextureColorSpace.Linear);
            Assert(albedo is not null && normal is not null, "UploadTexture failed");
            var matDesc = new MaterialDesc
            {
                Name = "dn_pbr",
                Diffuse = (0.9f, 0.5f, 0.2f),
                MetallicFactor = 1.0f,
                RoughnessFactor = 0.35f,
                AlbedoTexture = albedo,
                NormalTexture = normal,
            };
            var mat = gzRenderer.AddMaterial(matDesc);
            Assert(mat is not null, "AddMaterial failed");
            Assert(gzRenderer.MaterialIdByName("dn_pbr") == mat, "MaterialIdByName mismatch");
            matDesc.RoughnessFactor = 0.6f;
            Assert(gzRenderer.UpdateMaterial(mat!.Value, matDesc), "UpdateMaterial failed");
            var mesh = gzRenderer.MeshIdByName("Torus");
            if (mesh is { } m)
            {
                Assert(gzRenderer.SetMeshMaterial(m, mat), "SetMeshMaterial failed");
                Assert(gzRenderer.MeshInstanceCount(m) == 1, "Expected 1 instance initially");
                float[] twoIdent =
                [
                    1f, 0f, 0f, 0f,  0f, 1f, 0f, 0f,  0f, 0f, 1f, 0f,  0f, 0f, 0f, 1f,
                    1f, 0f, 0f, 0f,  0f, 1f, 0f, 0f,  0f, 0f, 1f, 0f,  0f, 0f, 0f, 1f,
                ];
                Assert(gzRenderer.SetMeshInstances(m, twoIdent), "SetMeshInstances failed");
                Assert(gzRenderer.MeshInstanceCount(m) == 2, "Expected 2 instances");
                Assert(gzRenderer.ClearMeshInstances(m), "ClearMeshInstances failed");
                Assert(gzRenderer.MeshInstanceCount(m) == 1, "Expected 1 instance after clear");
            }
            gzRenderer.ClearOverlay();
            _ = gzRenderer.PickRay(lookAtCam, 0f, 0f);
            Assert(gzRenderer.RenderWithExtent(defaultShader, lookAtCam, 640, 480), "RenderWithExtent failed");
            Assert(gzRenderer.RemoveMaterial(mat.Value), "RemoveMaterial failed");
            Assert(!gzRenderer.RemoveMaterial(mat.Value), "Double RemoveMaterial should return false");
            Assert(gzRenderer.RemoveTexture(normal!.Value), "RemoveTexture(normal) failed");
            Assert(gzRenderer.RemoveTexture(albedo!.Value), "RemoveTexture(albedo) failed");

            gzRenderer.Render(defaultShader, lookAtCam, display);
            gzRenderer.Render(customShader, camera, display);
        }

        var objPath = Path.Combine(repoRoot, "ffi", "Lua", "models", "test.obj");
        using (var objRenderer = Renderer.FromObj(objPath, display))
        {
            objRenderer.Render(defaultShader, lookAtCam, display);
        }

        // Verify double-dispose safety and use-after-dispose exception.
        var tempCam = Camera.Create(320f, 240f);
        Assert(!tempCam.IsDisposed, "Camera should be open");
        tempCam.Dispose();
        Assert(tempCam.IsDisposed, "Camera should be disposed");
        tempCam.Dispose(); // idempotent
        var threw = false;
        try
        {
            tempCam.MoveForward(1f);
        }
        catch (ObjectDisposedException)
        {
            threw = true;
        }
        Assert(threw, "Expected ObjectDisposedException after Dispose()");

        Console.WriteLine("  [ok] Hidden Vulkan display, camera, shaders, events, .bin.gz/.obj render, skybox, disposal");
    }

    // [STAThread] is required on Windows because winit calls OleInitialize().
    [STAThread]
    private static int Main(string[] args)
    {
        var headless = args.Contains("--headless", StringComparer.OrdinalIgnoreCase);
        var repoRoot = FindRepoRoot();

        Console.WriteLine($"Running Quick3D .NET tests (mode={(headless ? "headless" : "full")}, runtime={RuntimeInformation.FrameworkDescription})");
        TestAbiMatchesHeader(repoRoot);
        TestHeadlessConversions(repoRoot);
        if (!headless)
        {
            TestHiddenGpuRender(repoRoot);
        }

        Console.WriteLine($"PASS: Quick3D .NET smoke tests ({(headless ? "headless" : "full")})");
        return 0;
    }
}
