// Copyright (C) 2016-2026 Chris Liebert

using System;
using System.Runtime.InteropServices;

namespace Quick3D;

/// <summary>
/// Utility helpers for OBJ conversion and thread scheduling.
/// </summary>
public static class Quick3DUtil
{
    public static void Obj2Bin(string wavefrontFile, string binFile)
        => NativeMethods.obj2bin(wavefrontFile, binFile);

    public static void Obj2Compressed(string wavefrontFile, string binFile)
        => NativeMethods.obj2compressed(wavefrontFile, binFile);

    /// <summary>Requires the native library to be built with <c>--features sqlite</c>.</summary>
    public static void Obj2Sqlite(string wavefrontFile, string databaseFile)
        => NativeMethods.obj2sqlite(wavefrontFile, databaseFile);

    public static void ThreadSleep(int milliseconds)
        => NativeMethods.thread_sleep(milliseconds);

    public static void ThreadYield()
        => NativeMethods.thread_yield();
}

/// <summary>
/// Managed <see cref="IDisposable"/> wrapper for a native <c>Display*</c>.
/// On Windows, the thread creating a display must be STA (<c>[STAThread]</c>) because <c>winit</c> calls <c>OleInitialize</c>.
/// </summary>
public sealed class Display : IDisposable
{
    private ulong _handle;

    private Display(ulong handle)
    {
        if (handle == 0)
        {
            throw new InvalidOperationException("Failed to create native quick3d Display.");
        }
        _handle = handle;
    }

    public static Display Create(int width, int height, string title)
        => new(NativeMethods.create_display(width, height, title));

    public static Display CreateHidden(int width, int height, string title)
        => new(NativeMethods.create_hidden_display(width, height, title));

    public bool IsDisposed => _handle == 0;

    internal ulong Handle
    {
        get
        {
            ObjectDisposedException.ThrowIf(_handle == 0, this);
            return _handle;
        }
    }

    public void Show() => NativeMethods.window_show(Handle);

    public void Hide() => NativeMethods.window_hide(Handle);

    public EventBuffer PollEvents() => EventBuffer.Get(this);

    public void Dispose()
    {
        var handle = _handle;
        if (handle != 0)
        {
            _handle = 0;
            NativeMethods.free_display(handle);
        }
    }
}

/// <summary>
/// Managed <see cref="IDisposable"/> wrapper for a native <c>Camera*</c>.
/// </summary>
public sealed class Camera : IDisposable
{
    private ulong _handle;

    private Camera(ulong handle)
    {
        if (handle == 0)
        {
            throw new InvalidOperationException("Failed to create native quick3d Camera.");
        }
        _handle = handle;
    }

    public static Camera Create(float width, float height)
        => new(NativeMethods.create_camera(width, height));

    public static Camera LookAt(
        float width,
        float height,
        float px,
        float py,
        float pz,
        float tx,
        float ty,
        float tz)
        => new(NativeMethods.camera_look_at(width, height, px, py, pz, tx, ty, tz));

    public bool IsDisposed => _handle == 0;

    internal ulong Handle
    {
        get
        {
            ObjectDisposedException.ThrowIf(_handle == 0, this);
            return _handle;
        }
    }

    public Camera SetAspect(float width, float height)
    {
        _handle = NativeMethods.camera_set_aspect(Handle, width, height);
        return this;
    }

    public Camera Aim(double dx, double dy)
    {
        _handle = NativeMethods.camera_aim(Handle, dx, dy);
        return this;
    }

    public Camera MoveForward(float amount)
    {
        _handle = NativeMethods.camera_move_forward(Handle, amount);
        return this;
    }

    public Camera MoveBackward(float amount)
    {
        _handle = NativeMethods.camera_move_backward(Handle, amount);
        return this;
    }

    public Camera MoveLeft(float amount)
    {
        _handle = NativeMethods.camera_move_left(Handle, amount);
        return this;
    }

    public Camera MoveRight(float amount)
    {
        _handle = NativeMethods.camera_move_right(Handle, amount);
        return this;
    }

    public void Dispose()
    {
        var handle = _handle;
        if (handle != 0)
        {
            _handle = 0;
            NativeMethods.free_camera(handle);
        }
    }
}

/// <summary>
/// Managed <see cref="IDisposable"/> wrapper for a native <c>DBLoader*</c> (requires <c>--features sqlite</c>).
/// </summary>
public sealed class DbLoader : IDisposable
{
    private ulong _handle;

    private DbLoader(ulong handle)
    {
        if (handle == 0)
        {
            throw new InvalidOperationException("Failed to create native quick3d DBLoader.");
        }
        _handle = handle;
    }

    public static DbLoader Create(string filename)
        => new(NativeMethods.create_db_loader(filename));

    public bool IsDisposed => _handle == 0;

    internal ulong Handle
    {
        get
        {
            ObjectDisposedException.ThrowIf(_handle == 0, this);
            return _handle;
        }
    }

    public void Dispose()
    {
        var handle = _handle;
        if (handle != 0)
        {
            _handle = 0;
            NativeMethods.free_db_loader(handle);
        }
    }
}

/// <summary>
/// Managed <see cref="IDisposable"/> wrapper for a native <c>Shader*</c>.
/// </summary>
public sealed class Shader : IDisposable
{
    private ulong _handle;

    private Shader(ulong handle)
    {
        if (handle == 0)
        {
            throw new InvalidOperationException("Failed to create native quick3d Shader.");
        }
        _handle = handle;
    }

    public static Shader CreateDefault(Display display)
    {
        ArgumentNullException.ThrowIfNull(display);
        return new Shader(NativeMethods.shader_default(display.Handle));
    }

    public static Shader FromSource(string vertexSource, string fragmentSource, Display display)
    {
        ArgumentNullException.ThrowIfNull(display);
        return new Shader(NativeMethods.get_shader_from_source(vertexSource, fragmentSource, display.Handle));
    }

    public static Shader FromDbLoader(string shaderName, DbLoader dbLoader, Display display)
    {
        ArgumentNullException.ThrowIfNull(dbLoader);
        ArgumentNullException.ThrowIfNull(display);
        return new Shader(NativeMethods.get_shader_from_dbloader(shaderName, dbLoader.Handle, display.Handle));
    }

    public static bool IsSourceValid(string vertexSource, string fragmentSource, Display display)
    {
        ArgumentNullException.ThrowIfNull(display);
        return NativeMethods.shader_source_is_valid(vertexSource, fragmentSource, display.Handle);
    }

    public bool IsDisposed => _handle == 0;

    internal ulong Handle
    {
        get
        {
            ObjectDisposedException.ThrowIf(_handle == 0, this);
            return _handle;
        }
    }

    public void Dispose()
    {
        var handle = _handle;
        if (handle != 0)
        {
            _handle = 0;
            NativeMethods.free_shader(handle);
        }
    }
}

/// <summary>
/// Generational handle referencing a GPU texture, PBR material, or mesh registered with <see cref="Renderer"/>.
/// </summary>
public readonly record struct ResourceId(int Index, int Generation);

/// <summary>Color space used when uploading RGBA8 textures.</summary>
public enum TextureColorSpace
{
    Srgb = 0,
    Linear = 1,
}

/// <summary>Alpha mode for runtime PBR materials.</summary>
public enum AlphaMode
{
    Opaque = 0,
    Mask = 1,
    Blend = 2,
}

/// <summary>Runtime PBR material parameters referencing optional <see cref="ResourceId"/> texture handles.</summary>
public sealed class MaterialDesc
{
    public string Name { get; set; } = string.Empty;
    public (float R, float G, float B) Diffuse { get; set; } = (0.8f, 0.8f, 0.8f);
    public float MetallicFactor { get; set; } = 0.0f;
    public float RoughnessFactor { get; set; } = 0.85f;
    public float Opacity { get; set; } = 1.0f;
    public AlphaMode AlphaMode { get; set; } = AlphaMode.Opaque;
    public float AlphaCutoff { get; set; } = 0.5f;
    public (float X, float Y) UvScale { get; set; } = (1.0f, 1.0f);
    public (float X, float Y) UvOffset { get; set; } = (0.0f, 0.0f);
    public ResourceId? AlbedoTexture { get; set; }
    public ResourceId? NormalTexture { get; set; }
    public ResourceId? RoughnessTexture { get; set; }
    public ResourceId? MetallicTexture { get; set; }
}

/// <summary>Rendering backend family identifier for backend selection and queries (<c>B-170</c>).</summary>
public enum BackendKind
{
    Auto = 0,
    Vulkan = 1,
    Metal = 2,
    WebGpu = 3,
}

/// <summary>Portable summary of GPU backend capabilities and limits (<c>B-170</c>).</summary>
public readonly record struct BackendCapabilities(
    bool Compute,
    bool StorageBuffers,
    bool Float16,
    bool Float32Filterable,
    bool MultiDrawIndirect,
    bool DrawIndirectCount,
    float MaxAnisotropy,
    int MaxSampleCount,
    ulong MaxStorageBufferBindingSize,
    int MaxStorageBuffersPerShaderStage,
    int MaxTextureDimension2d,
    bool RayTracingSupported,
    bool IsDownlevel);

/// <summary>Hit returned by <see cref="Renderer.PickRay"/>.</summary>
public readonly record struct RayPickResult(ResourceId MeshId, float Distance);

/// <summary>
/// Managed <see cref="IDisposable"/> wrapper for a native <c>Renderer*</c>.
/// </summary>
public sealed class Renderer : IDisposable
{
    private ulong _handle;

    private Renderer(ulong handle)
    {
        if (handle == 0)
        {
            throw new InvalidOperationException("Failed to create native quick3d Renderer.");
        }
        _handle = handle;
    }

    public static Renderer FromObj(string path, Display display)
    {
        ArgumentNullException.ThrowIfNull(display);
        return new Renderer(NativeMethods.create_renderer_from_obj(path, display.Handle));
    }

    public static Renderer FromBinary(string path, Display display)
    {
        ArgumentNullException.ThrowIfNull(display);
        return new Renderer(NativeMethods.create_renderer_from_binary(path, display.Handle));
    }

    public static Renderer FromCompressedBinary(string path, Display display)
    {
        ArgumentNullException.ThrowIfNull(display);
        return new Renderer(NativeMethods.create_renderer_from_compressed_binary(path, display.Handle));
    }

    public static Renderer FromDbLoader(DbLoader dbLoader, Display display)
    {
        ArgumentNullException.ThrowIfNull(dbLoader);
        ArgumentNullException.ThrowIfNull(display);
        return new Renderer(NativeMethods.create_renderer_from_db_loader(dbLoader.Handle, display.Handle));
    }

    public static Renderer FromPath(string path, Display display)
    {
        if (path.EndsWith(".bin.gz", StringComparison.OrdinalIgnoreCase))
        {
            return FromCompressedBinary(path, display);
        }
        if (path.EndsWith(".bin", StringComparison.OrdinalIgnoreCase))
        {
            return FromBinary(path, display);
        }
        if (path.EndsWith(".obj", StringComparison.OrdinalIgnoreCase))
        {
            return FromObj(path, display);
        }
        throw new ArgumentException(
            $"Unsupported scene extension '{path}'. Expected .bin.gz, .bin / .q3d2.bin, or .obj.",
            nameof(path));
    }

    public bool IsDisposed => _handle == 0;

    internal ulong Handle
    {
        get
        {
            ObjectDisposedException.ThrowIf(_handle == 0, this);
            return _handle;
        }
    }

    public bool SkyboxEnabled
    {
        get => NativeMethods.renderer_is_skybox_enabled(Handle);
        set => NativeMethods.renderer_set_skybox_enabled(Handle, value);
    }

    public bool ShadowsEnabled
    {
        get => NativeMethods.renderer_is_shadows_enabled(Handle);
        set => NativeMethods.renderer_set_shadows_enabled(Handle, value);
    }

    public bool ReflectionsEnabled
    {
        get => NativeMethods.renderer_is_reflections_enabled(Handle);
        set => NativeMethods.renderer_set_reflections_enabled(Handle, value);
    }

    public bool RayTracingEnabled
    {
        get => NativeMethods.renderer_is_ray_tracing_enabled(Handle);
        set => NativeMethods.renderer_set_ray_tracing_enabled(Handle, value);
    }

    public bool RayTracingSupported => NativeMethods.renderer_is_ray_tracing_supported(Handle);

    /// <summary>Returns <c>true</c> when the native library was built with <c>--features webgpu</c>.</summary>
    public static bool IsWebGpuAvailable => NativeMethods.renderer_is_webgpu_available();

    /// <summary>Gets the thread-local preferred backend used by <c>From*</c> constructors.</summary>
    public static BackendKind PreferredBackend => (BackendKind)NativeMethods.renderer_preferred_backend();

    /// <summary>Sets the thread-local preferred backend used by <c>From*</c> constructors.</summary>
    public static bool SetPreferredBackend(BackendKind backend)
        => NativeMethods.renderer_set_preferred_backend((int)backend);

    /// <summary>Returns the active backend family for this renderer instance.</summary>
    public BackendKind BackendKind => (BackendKind)NativeMethods.renderer_backend_kind(Handle);

    /// <summary>Returns <c>true</c> when running on a downlevel adapter lacking compute or storage buffers.</summary>
    public bool IsDownlevel => NativeMethods.renderer_is_downlevel(Handle);

    /// <summary>Returns <c>true</c> when the underlying GPU device has been lost.</summary>
    public bool IsDeviceLost => NativeMethods.renderer_is_device_lost(Handle);

    /// <summary>Queries portable <see cref="BackendCapabilities"/> fields for this renderer instance.</summary>
    public BackendCapabilities? GetCapabilities()
    {
        if (!NativeMethods.renderer_get_capabilities(
                Handle,
                out var compute,
                out var storageBuffers,
                out var float16,
                out var float32Filterable,
                out var multiDrawIndirect,
                out var drawIndirectCount,
                out var maxAnisotropy,
                out var maxSampleCount,
                out var maxStorageBufferBindingSize,
                out var maxStorageBuffersPerShaderStage,
                out var maxTextureDimension2d,
                out var rayTracingSupported,
                out var isDownlevel))
        {
            return null;
        }
        return new BackendCapabilities(
            compute,
            storageBuffers,
            float16,
            float32Filterable,
            multiDrawIndirect,
            drawIndirectCount,
            maxAnisotropy,
            maxSampleCount,
            maxStorageBufferBindingSize,
            maxStorageBuffersPerShaderStage,
            maxTextureDimension2d,
            rayTracingSupported,
            isDownlevel);
    }

    public unsafe ResourceId? UploadTexture(
        string name,
        ReadOnlySpan<byte> rgba,
        int width,
        int height,
        TextureColorSpace colorSpace = TextureColorSpace.Srgb)
    {
        fixed (byte* ptr = rgba)
        {
            var idx = NativeMethods.renderer_upload_texture(
                Handle,
                name,
                (IntPtr)ptr,
                width,
                height,
                colorSpace == TextureColorSpace.Linear,
                out var gen);
            return idx < 0 ? null : new ResourceId(idx, gen);
        }
    }

    public bool RemoveTexture(ResourceId id)
        => NativeMethods.renderer_remove_texture(Handle, id.Index, id.Generation);

    public ResourceId? AddMaterial(MaterialDesc desc)
    {
        ArgumentNullException.ThrowIfNull(desc);
        var (ai, ag) = desc.AlbedoTexture is { } a ? (a.Index, a.Generation) : (-1, -1);
        var (ni, ng) = desc.NormalTexture is { } n ? (n.Index, n.Generation) : (-1, -1);
        var (ri, rg) = desc.RoughnessTexture is { } r ? (r.Index, r.Generation) : (-1, -1);
        var (mi, mg) = desc.MetallicTexture is { } m ? (m.Index, m.Generation) : (-1, -1);
        var idx = NativeMethods.renderer_add_material(
            Handle,
            desc.Name,
            desc.Diffuse.R, desc.Diffuse.G, desc.Diffuse.B,
            desc.MetallicFactor, desc.RoughnessFactor, desc.Opacity,
            (int)desc.AlphaMode, desc.AlphaCutoff,
            desc.UvScale.X, desc.UvScale.Y,
            desc.UvOffset.X, desc.UvOffset.Y,
            ai, ag, ni, ng, ri, rg, mi, mg,
            out var gen);
        return idx < 0 ? null : new ResourceId(idx, gen);
    }

    public bool UpdateMaterial(ResourceId id, MaterialDesc desc)
    {
        ArgumentNullException.ThrowIfNull(desc);
        var (ai, ag) = desc.AlbedoTexture is { } a ? (a.Index, a.Generation) : (-1, -1);
        var (ni, ng) = desc.NormalTexture is { } n ? (n.Index, n.Generation) : (-1, -1);
        var (ri, rg) = desc.RoughnessTexture is { } r ? (r.Index, r.Generation) : (-1, -1);
        var (mi, mg) = desc.MetallicTexture is { } m ? (m.Index, m.Generation) : (-1, -1);
        return NativeMethods.renderer_update_material(
            Handle,
            id.Index, id.Generation,
            desc.Name,
            desc.Diffuse.R, desc.Diffuse.G, desc.Diffuse.B,
            desc.MetallicFactor, desc.RoughnessFactor, desc.Opacity,
            (int)desc.AlphaMode, desc.AlphaCutoff,
            desc.UvScale.X, desc.UvScale.Y,
            desc.UvOffset.X, desc.UvOffset.Y,
            ai, ag, ni, ng, ri, rg, mi, mg);
    }

    public bool RemoveMaterial(ResourceId id)
        => NativeMethods.renderer_remove_material(Handle, id.Index, id.Generation);

    public ResourceId? MaterialIdByName(string name)
    {
        var idx = NativeMethods.renderer_material_id_by_name(Handle, name, out var gen);
        return idx < 0 ? null : new ResourceId(idx, gen);
    }

    public bool SetMeshMaterial(ResourceId meshId, ResourceId? materialId)
    {
        var (mi, mg) = materialId is { } m ? (m.Index, m.Generation) : (-1, -1);
        return NativeMethods.renderer_set_mesh_material(Handle, meshId.Index, meshId.Generation, mi, mg);
    }

    public ResourceId? MeshIdByName(string name)
    {
        var idx = NativeMethods.renderer_mesh_id_by_name(Handle, name, out var gen);
        return idx < 0 ? null : new ResourceId(idx, gen);
    }

    public bool SetMeshTransform(ResourceId meshId, float[] matrixColMajor)
    {
        ArgumentNullException.ThrowIfNull(matrixColMajor);
        if (matrixColMajor.Length != 16)
        {
            throw new ArgumentException("Matrix must contain exactly 16 column-major floats.", nameof(matrixColMajor));
        }
        return NativeMethods.renderer_set_mesh_transform(Handle, meshId.Index, meshId.Generation, matrixColMajor);
    }

    public bool RemoveMesh(ResourceId meshId)
        => NativeMethods.renderer_remove_mesh(Handle, meshId.Index, meshId.Generation);

    public bool SetMeshInstances(ResourceId meshId, float[]? matricesColMajor)
    {
        if (matricesColMajor is null || matricesColMajor.Length == 0)
        {
            return ClearMeshInstances(meshId);
        }
        if (matricesColMajor.Length % 16 != 0)
        {
            throw new ArgumentException("Instance buffer length must be a multiple of 16 floats.", nameof(matricesColMajor));
        }
        return NativeMethods.renderer_set_mesh_instances(
            Handle,
            meshId.Index,
            meshId.Generation,
            matricesColMajor,
            matricesColMajor.Length / 16);
    }

    public bool ClearMeshInstances(ResourceId meshId)
        => NativeMethods.renderer_clear_mesh_instances(Handle, meshId.Index, meshId.Generation);

    public int MeshInstanceCount(ResourceId meshId)
        => NativeMethods.renderer_mesh_instance_count(Handle, meshId.Index, meshId.Generation);

    public void ClearOverlay()
        => NativeMethods.renderer_clear_overlay(Handle);

    public RayPickResult? PickRay(Camera camera, float ndcX, float ndcY)
    {
        ArgumentNullException.ThrowIfNull(camera);
        var idx = NativeMethods.renderer_pick_ray(Handle, camera.Handle, ndcX, ndcY, out var gen, out var dist);
        return idx < 0 ? null : new RayPickResult(new ResourceId(idx, gen), dist);
    }

    public bool Resize(int width, int height)
        => NativeMethods.renderer_resize(Handle, width, height);

    public bool RenderWithExtent(Shader shader, Camera camera, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(shader);
        ArgumentNullException.ThrowIfNull(camera);
        return NativeMethods.renderer_render_with_extent(Handle, shader.Handle, camera.Handle, width, height);
    }

    public void Render(Shader shader, Camera camera, Display display)
    {
        ArgumentNullException.ThrowIfNull(shader);
        ArgumentNullException.ThrowIfNull(camera);
        ArgumentNullException.ThrowIfNull(display);
        NativeMethods.render(Handle, shader.Handle, camera.Handle, display.Handle);
    }

    public void Dispose()
    {
        var handle = _handle;
        if (handle != 0)
        {
            _handle = 0;
            NativeMethods.free_renderer(handle);
        }
    }
}

/// <summary>
/// Managed <see cref="IDisposable"/> wrapper for a native <c>EventBuffer*</c>.
/// </summary>
public sealed class EventBuffer : IDisposable
{
    private ulong _handle;

    private EventBuffer(ulong handle)
    {
        if (handle == 0)
        {
            throw new InvalidOperationException("Failed to poll native quick3d EventBuffer.");
        }
        _handle = handle;
    }

    public static EventBuffer Get(Display display)
    {
        ArgumentNullException.ThrowIfNull(display);
        return new EventBuffer(NativeMethods.get_events(display.Handle));
    }

    public bool IsDisposed => _handle == 0;

    internal ulong Handle
    {
        get
        {
            ObjectDisposedException.ThrowIf(_handle == 0, this);
            return _handle;
        }
    }

    public bool Closed => NativeMethods.display_closed(Handle);

    public bool IsEmpty => NativeMethods.events_empty(Handle);

    public void Print() => NativeMethods.print_events(Handle);

    public bool IsKeyPressed(KeyCode key) => NativeMethods.key_pressed(Handle, (int)key);

    public bool IsKeyReleased(KeyCode key) => NativeMethods.key_released(Handle, (int)key);

    public bool IsMousePressedLeft => NativeMethods.mouse_pressed_left(Handle);

    public bool IsMousePressedRight => NativeMethods.mouse_pressed_right(Handle);

    public bool IsMouseReleasedLeft => NativeMethods.mouse_released_left(Handle);

    public bool IsMouseReleasedRight => NativeMethods.mouse_released_right(Handle);

    public Mouse GetMouseMoved()
    {
        var handle = NativeMethods.mouse_moved(Handle);
        if (handle == 0)
        {
            return new Mouse(0, 0);
        }
        try
        {
            return new Mouse(NativeMethods.mouse_x(handle), NativeMethods.mouse_y(handle));
        }
        finally
        {
            NativeMethods.free_mouse(handle);
        }
    }

    public void Dispose()
    {
        var handle = _handle;
        if (handle != 0)
        {
            _handle = 0;
            NativeMethods.free_events(handle);
        }
    }
}

/// <summary>
/// Managed <see cref="IDisposable"/> wrapper for the asynchronous stdin <c>ConsoleInput*</c> reader.
/// </summary>
public sealed class ConsoleReader : IDisposable
{
    private ulong _handle;

    private ConsoleReader(ulong handle)
    {
        if (handle == 0)
        {
            throw new InvalidOperationException("Failed to create native quick3d ConsoleInput.");
        }
        _handle = handle;
    }

    public static ConsoleReader Create()
        => new(NativeMethods.create_console_reader());

    public bool IsDisposed => _handle == 0;

    internal ulong Handle
    {
        get
        {
            ObjectDisposedException.ThrowIf(_handle == 0, this);
            return _handle;
        }
    }

    public bool IsClosed => NativeMethods.console_is_closed(Handle);

    public string? ReadBuffer()
    {
        var ptr = NativeMethods.read_console_buffer(Handle);
        if (ptr == IntPtr.Zero)
        {
            return null;
        }
        try
        {
            return Marshal.PtrToStringUTF8(ptr);
        }
        finally
        {
            NativeMethods.free_console_buffer(ptr);
        }
    }

    public void WaitQuit()
    {
        var handle = Handle;
        _handle = 0;
        NativeMethods.wait_console_quit(handle);
    }

    public void Dispose()
    {
        if (_handle != 0)
        {
            WaitQuit();
        }
    }
}
