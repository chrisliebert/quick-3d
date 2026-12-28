// Copyright (C) 2016-2026 Chris Liebert

using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Quick3D;

/// <summary>
/// Mouse delta/position copied from the native mouse handle returned by <c>mouse_moved</c>.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public readonly struct Mouse
{
    public readonly int X;
    public readonly int Y;

    public Mouse(int x, int y)
    {
        X = x;
        Y = y;
    }

    public override string ToString() => $"Mouse({X}, {Y})";
}

/// <summary>
/// Source-generated P/Invoke declarations matching all 118 C ABI exports in <c>quick3d.h</c>.
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "quick3d";

    private static readonly object ResolverLock = new();
    private static bool _resolverInstalled;

    static NativeMethods()
    {
        EnsureResolverInstalled();
    }

    internal static void EnsureResolverInstalled()
    {
        lock (ResolverLock)
        {
            if (_resolverInstalled)
            {
                return;
            }
            NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, ResolveLibrary);
            _resolverInstalled = true;
        }
    }

    private static string PlatformLibraryFileName()
    {
        if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
        {
            return "quick3d.dll";
        }
        if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX))
        {
            return "libquick3d.dylib";
        }
        return "libquick3d.so";
    }

    private static IEnumerable<string> CandidateLibraryPaths(string fileName)
    {
        var envDir = Environment.GetEnvironmentVariable("QUICK3D_LIB_DIR");
        if (!string.IsNullOrWhiteSpace(envDir))
        {
            yield return Path.Combine(envDir, fileName);
        }

        // Probe app base directory and walk upward looking for target/{debug,release}/<lib>.
        foreach (var start in new[] { AppContext.BaseDirectory, Directory.GetCurrentDirectory() })
        {
            if (string.IsNullOrWhiteSpace(start))
            {
                continue;
            }
            yield return Path.Combine(start, fileName);
            var dir = new DirectoryInfo(start);
            for (var i = 0; i < 6 && dir is not null; i++)
            {
                yield return Path.Combine(dir.FullName, "target", "debug", fileName);
                yield return Path.Combine(dir.FullName, "target", "release", fileName);
                dir = dir.Parent;
            }
        }
    }

    private static bool IsQuick3DNativeLibrary(IntPtr handle)
        => NativeLibrary.TryGetExport(handle, "create_display", out _);

    private static IntPtr ResolveLibrary(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (!string.Equals(libraryName, LibraryName, StringComparison.Ordinal))
        {
            return IntPtr.Zero;
        }

        var fileName = PlatformLibraryFileName();
        foreach (var candidate in CandidateLibraryPaths(fileName))
        {
            if (File.Exists(candidate) && NativeLibrary.TryLoad(candidate, out var handle))
            {
                if (IsQuick3DNativeLibrary(handle))
                {
                    return handle;
                }
                NativeLibrary.Free(handle);
            }
        }

        if (NativeLibrary.TryLoad(libraryName, assembly, searchPath, out var defaultHandle))
        {
            if (IsQuick3DNativeLibrary(defaultHandle))
            {
                return defaultHandle;
            }
            NativeLibrary.Free(defaultHandle);
        }

        return IntPtr.Zero;
    }

    // ---- Camera (9) ----

    [LibraryImport(LibraryName, EntryPoint = "camera_look_at")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong camera_look_at(
        float screenWidth,
        float screenHeight,
        float px,
        float py,
        float pz,
        float tx,
        float ty,
        float tz);

    [LibraryImport(LibraryName, EntryPoint = "camera_set_aspect")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong camera_set_aspect(ulong camera, float screenWidth, float screenHeight);

    [LibraryImport(LibraryName, EntryPoint = "camera_aim")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong camera_aim(ulong camera, double x, double y);

    [LibraryImport(LibraryName, EntryPoint = "camera_move_forward")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong camera_move_forward(ulong camera, float amount);

    [LibraryImport(LibraryName, EntryPoint = "camera_move_backward")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong camera_move_backward(ulong camera, float amount);

    [LibraryImport(LibraryName, EntryPoint = "camera_move_left")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong camera_move_left(ulong camera, float amount);

    [LibraryImport(LibraryName, EntryPoint = "camera_move_right")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong camera_move_right(ulong camera, float amount);

    [LibraryImport(LibraryName, EntryPoint = "create_camera")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong create_camera(float screenWidth, float screenHeight);

    [LibraryImport(LibraryName, EntryPoint = "free_camera")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_camera(ulong ptr);

    // ---- DBLoader (2) ----

    [LibraryImport(LibraryName, EntryPoint = "free_db_loader")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_db_loader(ulong ptr);

    [LibraryImport(LibraryName, EntryPoint = "create_db_loader", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong create_db_loader(string filename);

    // ---- Events & Input (15) ----

    [LibraryImport(LibraryName, EntryPoint = "display_closed")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool display_closed(ulong buffer);

    [LibraryImport(LibraryName, EntryPoint = "get_events")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong get_events(ulong display);

    [LibraryImport(LibraryName, EntryPoint = "events_empty")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool events_empty(ulong buffer);

    [LibraryImport(LibraryName, EntryPoint = "free_events")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_events(ulong ptr);

    [LibraryImport(LibraryName, EntryPoint = "free_mouse")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_mouse(ulong ptr);

    [LibraryImport(LibraryName, EntryPoint = "mouse_x")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int mouse_x(ulong handle);

    [LibraryImport(LibraryName, EntryPoint = "mouse_y")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int mouse_y(ulong handle);

    [LibraryImport(LibraryName, EntryPoint = "print_events")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void print_events(ulong ptr);

    [LibraryImport(LibraryName, EntryPoint = "key_pressed")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool key_pressed(ulong buffer, int keycode);

    [LibraryImport(LibraryName, EntryPoint = "key_released")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool key_released(ulong buffer, int keycode);

    [LibraryImport(LibraryName, EntryPoint = "mouse_moved")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong mouse_moved(ulong buffer);

    [LibraryImport(LibraryName, EntryPoint = "mouse_pressed_left")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool mouse_pressed_left(ulong buffer);

    [LibraryImport(LibraryName, EntryPoint = "mouse_pressed_right")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool mouse_pressed_right(ulong buffer);

    [LibraryImport(LibraryName, EntryPoint = "mouse_released_left")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool mouse_released_left(ulong buffer);

    [LibraryImport(LibraryName, EntryPoint = "mouse_released_right")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool mouse_released_right(ulong buffer);

    // ---- Console Input (5) ----

    [LibraryImport(LibraryName, EntryPoint = "create_console_reader")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong create_console_reader();

    [LibraryImport(LibraryName, EntryPoint = "console_is_closed")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool console_is_closed(ulong console);

    [LibraryImport(LibraryName, EntryPoint = "read_console_buffer")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr read_console_buffer(ulong console);

    [LibraryImport(LibraryName, EntryPoint = "free_console_buffer")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_console_buffer(IntPtr ptr);

    [LibraryImport(LibraryName, EntryPoint = "wait_console_quit")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void wait_console_quit(ulong handle);

    // ---- Renderer (72) ----

    [LibraryImport(LibraryName, EntryPoint = "create_renderer_from_db_loader")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong create_renderer_from_db_loader(ulong dbloader, ulong display);

    [LibraryImport(LibraryName, EntryPoint = "create_renderer_from_compressed_binary", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong create_renderer_from_compressed_binary(string file, ulong display);

    [LibraryImport(LibraryName, EntryPoint = "create_renderer_from_binary", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong create_renderer_from_binary(string file, ulong display);

    [LibraryImport(LibraryName, EntryPoint = "create_renderer_from_obj", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong create_renderer_from_obj(string file, ulong display);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_skybox_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_skybox_enabled(
        ulong renderer,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_skybox_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_skybox_enabled(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_shadows_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_shadows_enabled(
        ulong renderer,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_shadows_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_shadows_enabled(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_reflections_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_reflections_enabled(
        ulong renderer,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_reflections_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_reflections_enabled(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_ray_tracing_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_ray_tracing_enabled(
        ulong renderer,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_ray_tracing_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_ray_tracing_enabled(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_ray_tracing_supported")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_ray_tracing_supported(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_webgpu_available")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_webgpu_available();

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_preferred_backend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_preferred_backend(int backend);

    [LibraryImport(LibraryName, EntryPoint = "renderer_preferred_backend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_preferred_backend();

    [LibraryImport(LibraryName, EntryPoint = "renderer_backend_kind")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_backend_kind(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_downlevel")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_downlevel(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_device_lost")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_device_lost(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_get_capabilities")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_get_capabilities(
        ulong renderer,
        [MarshalAs(UnmanagedType.U1)] out bool outCompute,
        [MarshalAs(UnmanagedType.U1)] out bool outStorageBuffers,
        [MarshalAs(UnmanagedType.U1)] out bool outFloat16,
        [MarshalAs(UnmanagedType.U1)] out bool outFloat32Filterable,
        [MarshalAs(UnmanagedType.U1)] out bool outMultiDrawIndirect,
        [MarshalAs(UnmanagedType.U1)] out bool outDrawIndirectCount,
        out float outMaxAnisotropy,
        out int outMaxSampleCount,
        out ulong outMaxStorageBufferBindingSize,
        out int outMaxStorageBuffersPerShaderStage,
        out int outMaxTextureDimension2d,
        [MarshalAs(UnmanagedType.U1)] out bool outRayTracingSupported,
        [MarshalAs(UnmanagedType.U1)] out bool outIsDownlevel);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_local_lights_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_local_lights_enabled(
        ulong renderer,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_local_lights_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_local_lights_enabled(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_add_point_light")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_add_point_light(
        ulong renderer,
        float x,
        float y,
        float z,
        float r,
        float g,
        float b,
        float intensity,
        float range);

    [LibraryImport(LibraryName, EntryPoint = "renderer_add_spot_light")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_add_spot_light(
        ulong renderer,
        float x,
        float y,
        float z,
        float r,
        float g,
        float b,
        float intensity,
        float range,
        float dx,
        float dy,
        float dz,
        float innerCone,
        float outerCone);

    [LibraryImport(LibraryName, EntryPoint = "renderer_remove_light")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_remove_light(ulong renderer, int lightId);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_light_transform")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_light_transform(
        ulong renderer,
        int lightId,
        float x,
        float y,
        float z,
        float dx,
        float dy,
        float dz);

    [LibraryImport(LibraryName, EntryPoint = "renderer_light_count")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_light_count(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_shadow_cascades")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_shadow_cascades(ulong renderer, int cascades);

    [LibraryImport(LibraryName, EntryPoint = "renderer_shadow_cascade_count")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_shadow_cascade_count(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_tonemapping_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_tonemapping_enabled(
        ulong renderer,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_tonemapping_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_tonemapping_enabled(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_post_chain", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_post_chain(ulong renderer, string? passes);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_post_pass_enabled", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_post_pass_enabled(
        ulong renderer,
        string pass,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_post_pass_enabled", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_post_pass_enabled(ulong renderer, string pass);

    [LibraryImport(LibraryName, EntryPoint = "renderer_post_pass_count")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_post_pass_count(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_add_reflection_probe")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_add_reflection_probe(
        ulong renderer,
        float x,
        float y,
        float z,
        float radius);

    [LibraryImport(LibraryName, EntryPoint = "renderer_remove_reflection_probe")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_remove_reflection_probe(ulong renderer, int probeId);

    [LibraryImport(LibraryName, EntryPoint = "renderer_bake_reflection_probes")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_bake_reflection_probes(ulong renderer, ulong shader, ulong camera);

    [LibraryImport(LibraryName, EntryPoint = "renderer_reflection_probe_count")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_reflection_probe_count(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_auto_instancing_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_auto_instancing_enabled(
        ulong renderer,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_auto_instancing_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_auto_instancing_enabled(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_forward_plus_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_forward_plus_enabled(
        ulong renderer,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_forward_plus_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_forward_plus_enabled(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_oit_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_oit_enabled(
        ulong renderer,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_oit_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_oit_enabled(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_local_light_shadows_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_local_light_shadows_enabled(
        ulong renderer,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_local_light_shadows_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_local_light_shadows_enabled(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_shader_permutation_cache_stats")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_shader_permutation_cache_stats(
        ulong renderer,
        out ulong outEntries,
        out ulong outHits,
        out ulong outMisses);

    [LibraryImport(LibraryName, EntryPoint = "renderer_upload_texture", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_upload_texture(
        ulong renderer,
        string name,
        IntPtr rgba,
        int width,
        int height,
        [MarshalAs(UnmanagedType.U1)] bool linear,
        out int outGeneration);

    [LibraryImport(LibraryName, EntryPoint = "renderer_remove_texture")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_remove_texture(ulong renderer, int index, int generation);

    [LibraryImport(LibraryName, EntryPoint = "renderer_add_material", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_add_material(
        ulong renderer,
        string name,
        float diffuseR,
        float diffuseG,
        float diffuseB,
        float metallicFactor,
        float roughnessFactor,
        float opacity,
        int alphaMode,
        float alphaCutoff,
        float uvScaleX,
        float uvScaleY,
        float uvOffsetX,
        float uvOffsetY,
        int albedoIdx,
        int albedoGen,
        int normalIdx,
        int normalGen,
        int roughIdx,
        int roughGen,
        int metalIdx,
        int metalGen,
        out int outGeneration);

    [LibraryImport(LibraryName, EntryPoint = "renderer_update_material", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_update_material(
        ulong renderer,
        int idIndex,
        int idGeneration,
        string name,
        float diffuseR,
        float diffuseG,
        float diffuseB,
        float metallicFactor,
        float roughnessFactor,
        float opacity,
        int alphaMode,
        float alphaCutoff,
        float uvScaleX,
        float uvScaleY,
        float uvOffsetX,
        float uvOffsetY,
        int albedoIdx,
        int albedoGen,
        int normalIdx,
        int normalGen,
        int roughIdx,
        int roughGen,
        int metalIdx,
        int metalGen);

    [LibraryImport(LibraryName, EntryPoint = "renderer_remove_material")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_remove_material(ulong renderer, int index, int generation);

    [LibraryImport(LibraryName, EntryPoint = "renderer_material_id_by_name", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_material_id_by_name(ulong renderer, string name, out int outGeneration);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_mesh_material")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_mesh_material(
        ulong renderer,
        int meshIndex,
        int meshGen,
        int matIndex,
        int matGen);

    [LibraryImport(LibraryName, EntryPoint = "renderer_mesh_id_by_name", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_mesh_id_by_name(ulong renderer, string name, out int outGeneration);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_mesh_transform")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_mesh_transform(
        ulong renderer,
        int meshIndex,
        int meshGen,
        float[] matrixColMajor);

    [LibraryImport(LibraryName, EntryPoint = "renderer_remove_mesh")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_remove_mesh(ulong renderer, int meshIndex, int meshGen);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_mesh_instances")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_mesh_instances(
        ulong renderer,
        int meshIndex,
        int meshGen,
        float[]? matricesColMajor,
        int instanceCount);

    [LibraryImport(LibraryName, EntryPoint = "renderer_clear_mesh_instances")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_clear_mesh_instances(ulong renderer, int meshIndex, int meshGen);

    [LibraryImport(LibraryName, EntryPoint = "renderer_mesh_instance_count")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_mesh_instance_count(ulong renderer, int meshIndex, int meshGen);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_mesh_skin_influences")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_mesh_skin_influences(
        ulong renderer,
        int meshIndex,
        int meshGen,
        ushort[]? jointsU16,
        float[]? weightsF32,
        int vertexCount);

    [LibraryImport(LibraryName, EntryPoint = "renderer_clear_mesh_skin_influences")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_clear_mesh_skin_influences(ulong renderer, int meshIndex, int meshGen);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_mesh_skin_index")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_mesh_skin_index(
        ulong renderer,
        int meshIndex,
        int meshGen,
        int skinIndex);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_skin_palette")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_skin_palette(
        ulong renderer,
        int skinIndex,
        float[]? matricesColMajor,
        int jointCount);

    [LibraryImport(LibraryName, EntryPoint = "renderer_clear_skin_palette")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_clear_skin_palette(ulong renderer, int skinIndex);

    [LibraryImport(LibraryName, EntryPoint = "renderer_clear_overlay")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_clear_overlay(ulong renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_pick_ray")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_pick_ray(
        ulong renderer,
        ulong camera,
        float ndcX,
        float ndcY,
        out int outMeshGen,
        out float outDistance);

    [LibraryImport(LibraryName, EntryPoint = "renderer_resize")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_resize(ulong renderer, int width, int height);

    [LibraryImport(LibraryName, EntryPoint = "renderer_render_with_extent")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_render_with_extent(
        ulong renderer,
        ulong shader,
        ulong camera,
        int width,
        int height);

    [LibraryImport(LibraryName, EntryPoint = "free_renderer")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_renderer(ulong ptr);

    [LibraryImport(LibraryName, EntryPoint = "render")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void render(ulong renderer, ulong shader, ulong camera, ulong display);

    // ---- Shader (5) ----

    [LibraryImport(LibraryName, EntryPoint = "shader_default")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong shader_default(ulong display);

    [LibraryImport(LibraryName, EntryPoint = "free_shader")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_shader(ulong ptr);

    [LibraryImport(LibraryName, EntryPoint = "get_shader_from_dbloader", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong get_shader_from_dbloader(string shaderName, ulong dbloader, ulong display);

    [LibraryImport(LibraryName, EntryPoint = "get_shader_from_source", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong get_shader_from_source(string vertexSource, string fragmentSource, ulong display);

    [LibraryImport(LibraryName, EntryPoint = "shader_source_is_valid", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool shader_source_is_valid(string vertexSource, string fragmentSource, ulong display);

    // ---- Conversion (3) ----

    [LibraryImport(LibraryName, EntryPoint = "obj2sqlite", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void obj2sqlite(string wavefrontFile, string databaseFile);

    [LibraryImport(LibraryName, EntryPoint = "obj2bin", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void obj2bin(string wavefrontFile, string binFile);

    [LibraryImport(LibraryName, EntryPoint = "obj2compressed", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void obj2compressed(string wavefrontFile, string binFile);

    // ---- Display & Thread (7) ----

    [LibraryImport(LibraryName, EntryPoint = "create_display", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong create_display(int screenWidth, int screenHeight, string title);

    [LibraryImport(LibraryName, EntryPoint = "create_hidden_display", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong create_hidden_display(int screenWidth, int screenHeight, string title);

    [LibraryImport(LibraryName, EntryPoint = "free_display")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_display(ulong ptr);

    [LibraryImport(LibraryName, EntryPoint = "thread_sleep")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void thread_sleep(int ms);

    [LibraryImport(LibraryName, EntryPoint = "thread_yield")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void thread_yield();

    [LibraryImport(LibraryName, EntryPoint = "window_hide")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void window_hide(ulong display);

    [LibraryImport(LibraryName, EntryPoint = "window_show")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void window_show(ulong display);
}
