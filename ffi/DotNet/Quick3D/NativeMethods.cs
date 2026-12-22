// Copyright (C) 2016-2026 Chris Liebert

using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Quick3D;

/// <summary>
/// Mouse delta/position returned by <c>mouse_moved</c>, matching <c>struct Mouse</c> in <c>quick3d.h</c>.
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
/// Source-generated P/Invoke declarations matching all 52 C ABI exports in <c>quick3d.h</c>.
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
    internal static partial IntPtr camera_look_at(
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
    internal static partial IntPtr camera_set_aspect(IntPtr camera, float screenWidth, float screenHeight);

    [LibraryImport(LibraryName, EntryPoint = "camera_aim")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr camera_aim(IntPtr camera, double x, double y);

    [LibraryImport(LibraryName, EntryPoint = "camera_move_forward")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr camera_move_forward(IntPtr camera, float amount);

    [LibraryImport(LibraryName, EntryPoint = "camera_move_backward")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr camera_move_backward(IntPtr camera, float amount);

    [LibraryImport(LibraryName, EntryPoint = "camera_move_left")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr camera_move_left(IntPtr camera, float amount);

    [LibraryImport(LibraryName, EntryPoint = "camera_move_right")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr camera_move_right(IntPtr camera, float amount);

    [LibraryImport(LibraryName, EntryPoint = "create_camera")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr create_camera(float screenWidth, float screenHeight);

    [LibraryImport(LibraryName, EntryPoint = "free_camera")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_camera(IntPtr ptr);

    // ---- DBLoader (2) ----

    [LibraryImport(LibraryName, EntryPoint = "free_db_loader")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_db_loader(IntPtr ptr);

    [LibraryImport(LibraryName, EntryPoint = "create_db_loader", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr create_db_loader(string filename);

    // ---- Events & Input (13) ----

    [LibraryImport(LibraryName, EntryPoint = "display_closed")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool display_closed(IntPtr buffer);

    [LibraryImport(LibraryName, EntryPoint = "get_events")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr get_events(IntPtr display);

    [LibraryImport(LibraryName, EntryPoint = "events_empty")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool events_empty(IntPtr buffer);

    [LibraryImport(LibraryName, EntryPoint = "free_events")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_events(IntPtr ptr);

    [LibraryImport(LibraryName, EntryPoint = "free_mouse")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_mouse(IntPtr ptr);

    [LibraryImport(LibraryName, EntryPoint = "print_events")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void print_events(IntPtr ptr);

    [LibraryImport(LibraryName, EntryPoint = "key_pressed")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool key_pressed(IntPtr buffer, int keycode);

    [LibraryImport(LibraryName, EntryPoint = "key_released")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool key_released(IntPtr buffer, int keycode);

    [LibraryImport(LibraryName, EntryPoint = "mouse_moved")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr mouse_moved(IntPtr buffer);

    [LibraryImport(LibraryName, EntryPoint = "mouse_pressed_left")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool mouse_pressed_left(IntPtr buffer);

    [LibraryImport(LibraryName, EntryPoint = "mouse_pressed_right")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool mouse_pressed_right(IntPtr buffer);

    [LibraryImport(LibraryName, EntryPoint = "mouse_released_left")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool mouse_released_left(IntPtr buffer);

    [LibraryImport(LibraryName, EntryPoint = "mouse_released_right")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool mouse_released_right(IntPtr buffer);

    // ---- Console Input (5) ----

    [LibraryImport(LibraryName, EntryPoint = "create_console_reader")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr create_console_reader();

    [LibraryImport(LibraryName, EntryPoint = "console_is_closed")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool console_is_closed(IntPtr console);

    [LibraryImport(LibraryName, EntryPoint = "read_console_buffer")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr read_console_buffer(IntPtr console);

    [LibraryImport(LibraryName, EntryPoint = "free_console_buffer")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_console_buffer(IntPtr ptr);

    [LibraryImport(LibraryName, EntryPoint = "wait_console_quit")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void wait_console_quit(IntPtr handle);

    // ---- Renderer (8) ----

    [LibraryImport(LibraryName, EntryPoint = "create_renderer_from_db_loader")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr create_renderer_from_db_loader(IntPtr dbloader, IntPtr display);

    [LibraryImport(LibraryName, EntryPoint = "create_renderer_from_compressed_binary", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr create_renderer_from_compressed_binary(string file, IntPtr display);

    [LibraryImport(LibraryName, EntryPoint = "create_renderer_from_binary", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr create_renderer_from_binary(string file, IntPtr display);

    [LibraryImport(LibraryName, EntryPoint = "create_renderer_from_obj", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr create_renderer_from_obj(string file, IntPtr display);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_skybox_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_set_skybox_enabled(
        IntPtr renderer,
        [MarshalAs(UnmanagedType.U1)] bool enabled);

    [LibraryImport(LibraryName, EntryPoint = "renderer_is_skybox_enabled")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_is_skybox_enabled(IntPtr renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_upload_texture", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_upload_texture(
        IntPtr renderer,
        string name,
        IntPtr rgba,
        int width,
        int height,
        [MarshalAs(UnmanagedType.U1)] bool linear,
        out int outGeneration);

    [LibraryImport(LibraryName, EntryPoint = "renderer_remove_texture")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_remove_texture(IntPtr renderer, int index, int generation);

    [LibraryImport(LibraryName, EntryPoint = "renderer_add_material", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_add_material(
        IntPtr renderer,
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
        IntPtr renderer,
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
    internal static partial bool renderer_remove_material(IntPtr renderer, int index, int generation);

    [LibraryImport(LibraryName, EntryPoint = "renderer_material_id_by_name", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_material_id_by_name(IntPtr renderer, string name, out int outGeneration);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_mesh_material")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_mesh_material(
        IntPtr renderer,
        int meshIndex,
        int meshGen,
        int matIndex,
        int matGen);

    [LibraryImport(LibraryName, EntryPoint = "renderer_mesh_id_by_name", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_mesh_id_by_name(IntPtr renderer, string name, out int outGeneration);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_mesh_transform")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_mesh_transform(
        IntPtr renderer,
        int meshIndex,
        int meshGen,
        float[] matrixColMajor);

    [LibraryImport(LibraryName, EntryPoint = "renderer_remove_mesh")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_remove_mesh(IntPtr renderer, int meshIndex, int meshGen);

    [LibraryImport(LibraryName, EntryPoint = "renderer_set_mesh_instances")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_set_mesh_instances(
        IntPtr renderer,
        int meshIndex,
        int meshGen,
        float[]? matricesColMajor,
        int instanceCount);

    [LibraryImport(LibraryName, EntryPoint = "renderer_clear_mesh_instances")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_clear_mesh_instances(IntPtr renderer, int meshIndex, int meshGen);

    [LibraryImport(LibraryName, EntryPoint = "renderer_mesh_instance_count")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_mesh_instance_count(IntPtr renderer, int meshIndex, int meshGen);

    [LibraryImport(LibraryName, EntryPoint = "renderer_clear_overlay")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void renderer_clear_overlay(IntPtr renderer);

    [LibraryImport(LibraryName, EntryPoint = "renderer_pick_ray")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int renderer_pick_ray(
        IntPtr renderer,
        IntPtr camera,
        float ndcX,
        float ndcY,
        out int outMeshGen,
        out float outDistance);

    [LibraryImport(LibraryName, EntryPoint = "renderer_resize")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_resize(IntPtr renderer, int width, int height);

    [LibraryImport(LibraryName, EntryPoint = "renderer_render_with_extent")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool renderer_render_with_extent(
        IntPtr renderer,
        IntPtr shader,
        IntPtr camera,
        int width,
        int height);

    [LibraryImport(LibraryName, EntryPoint = "free_renderer")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_renderer(IntPtr ptr);

    [LibraryImport(LibraryName, EntryPoint = "render")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void render(IntPtr renderer, IntPtr shader, IntPtr camera, IntPtr display);

    // ---- Shader (5) ----

    [LibraryImport(LibraryName, EntryPoint = "shader_default")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr shader_default(IntPtr display);

    [LibraryImport(LibraryName, EntryPoint = "free_shader")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_shader(IntPtr ptr);

    [LibraryImport(LibraryName, EntryPoint = "get_shader_from_dbloader", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr get_shader_from_dbloader(string shaderName, IntPtr dbloader, IntPtr display);

    [LibraryImport(LibraryName, EntryPoint = "get_shader_from_source", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr get_shader_from_source(string vertexSource, string fragmentSource, IntPtr display);

    [LibraryImport(LibraryName, EntryPoint = "shader_source_is_valid", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool shader_source_is_valid(string vertexSource, string fragmentSource, IntPtr display);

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
    internal static partial IntPtr create_display(int screenWidth, int screenHeight, string title);

    [LibraryImport(LibraryName, EntryPoint = "create_hidden_display", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr create_hidden_display(int screenWidth, int screenHeight, string title);

    [LibraryImport(LibraryName, EntryPoint = "free_display")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void free_display(IntPtr ptr);

    [LibraryImport(LibraryName, EntryPoint = "thread_sleep")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void thread_sleep(int ms);

    [LibraryImport(LibraryName, EntryPoint = "thread_yield")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void thread_yield();

    [LibraryImport(LibraryName, EntryPoint = "window_hide")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void window_hide(IntPtr display);

    [LibraryImport(LibraryName, EntryPoint = "window_show")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void window_show(IntPtr display);
}
