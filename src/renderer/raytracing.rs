// Copyright(C) 2016-2026 Chris Liebert
// Vulkan hardware ray tracing: BLAS/TLAS build + ray-query descriptor resources.

use std::ffi::CStr;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use crate::common::Mesh;
use crate::renderer::RendererError;
use crate::scene::Scene;

const RT_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/vulkan_rt.frag.spv"));

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct RtMeshRecord {
    first_index: u32,
    index_count: u32,
    first_vertex: u32,
    _pad: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct PackedRtScene {
    pub positions: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    meshes: Vec<RtMeshRecord>,
    diffuse: Vec<[f32; 4]>,
    transforms: Vec<[[f32; 4]; 4]>,
    blas: Vec<BlasRange>,
    instances: Vec<TlasInstance>,
}

#[derive(Clone, Copy, Debug)]
struct BlasRange {
    first_index: u32,
    index_count: u32,
    first_vertex: u32,
    vertex_count: u32,
}

#[derive(Clone, Copy, Debug)]
struct TlasInstance {
    blas_index: u32,
    custom_index: u32,
    transform: Mat4,
}

struct GpuBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

struct AccelStruct {
    handle: vk::AccelerationStructureKHR,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

pub(crate) struct VulkanRayTracing {
    pub supported: bool,
    pub enabled: bool,
    pub dirty: bool,
    pub built: bool,
    scratch_align: u32,
    as_loader: Option<ash::khr::acceleration_structure::Device>,
    pub descriptor_set_layout: vk::DescriptorSetLayout,
    pub descriptor_set: vk::DescriptorSet,
    pub pipeline_layout: vk::PipelineLayout,
    pub graphics_pipeline: vk::Pipeline,
    pub graphics_pipeline_double_sided: vk::Pipeline,
    pub blend_pipeline: vk::Pipeline,
    positions: Option<GpuBuffer>,
    indices: Option<GpuBuffer>,
    meshes: Option<GpuBuffer>,
    diffuse: Option<GpuBuffer>,
    transforms: Option<GpuBuffer>,
    instances: Option<GpuBuffer>,
    scratch: Option<GpuBuffer>,
    blas: Vec<AccelStruct>,
    tlas: Option<AccelStruct>,
}

impl Default for VulkanRayTracing {
    fn default() -> Self {
        Self {
            supported: false,
            enabled: false,
            dirty: true,
            built: false,
            scratch_align: 256,
            as_loader: None,
            descriptor_set_layout: vk::DescriptorSetLayout::null(),
            descriptor_set: vk::DescriptorSet::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            graphics_pipeline: vk::Pipeline::null(),
            graphics_pipeline_double_sided: vk::Pipeline::null(),
            blend_pipeline: vk::Pipeline::null(),
            positions: None,
            indices: None,
            meshes: None,
            diffuse: None,
            transforms: None,
            instances: None,
            scratch: None,
            blas: Vec::new(),
            tlas: None,
        }
    }
}

impl VulkanRayTracing {
    pub(crate) fn active(&self) -> bool {
        self.supported && self.enabled && self.built && self.tlas.is_some()
    }

    pub(crate) fn set_enabled(&mut self, enabled: bool) {
        if !self.supported {
            self.enabled = false;
            return;
        }
        if self.enabled != enabled {
            self.enabled = enabled;
            if enabled {
                self.dirty = true;
            }
        }
    }

    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device) {
        self.destroy_accel(device);
        if self.graphics_pipeline != vk::Pipeline::null() {
            device.destroy_pipeline(self.graphics_pipeline, None);
            self.graphics_pipeline = vk::Pipeline::null();
        }
        if self.graphics_pipeline_double_sided != vk::Pipeline::null() {
            device.destroy_pipeline(self.graphics_pipeline_double_sided, None);
            self.graphics_pipeline_double_sided = vk::Pipeline::null();
        }
        if self.blend_pipeline != vk::Pipeline::null() {
            device.destroy_pipeline(self.blend_pipeline, None);
            self.blend_pipeline = vk::Pipeline::null();
        }
        if self.pipeline_layout != vk::PipelineLayout::null() {
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            self.pipeline_layout = vk::PipelineLayout::null();
        }
        if self.descriptor_set_layout != vk::DescriptorSetLayout::null() {
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.descriptor_set_layout = vk::DescriptorSetLayout::null();
        }
        self.as_loader = None;
    }

    unsafe fn destroy_accel(&mut self, device: &ash::Device) {
        if let Some(loader) = self.as_loader.as_ref() {
            for blas in self.blas.drain(..) {
                loader.destroy_acceleration_structure(blas.handle, None);
                device.destroy_buffer(blas.buffer, None);
                device.free_memory(blas.memory, None);
            }
            if let Some(tlas) = self.tlas.take() {
                loader.destroy_acceleration_structure(tlas.handle, None);
                device.destroy_buffer(tlas.buffer, None);
                device.free_memory(tlas.memory, None);
            }
        } else {
            self.blas.clear();
            self.tlas = None;
        }
        for slot in [
            &mut self.positions,
            &mut self.indices,
            &mut self.meshes,
            &mut self.diffuse,
            &mut self.transforms,
            &mut self.instances,
            &mut self.scratch,
        ] {
            if let Some(buf) = slot.take() {
                device.destroy_buffer(buf.buffer, None);
                device.free_memory(buf.memory, None);
            }
        }
        self.built = false;
    }
}

pub(crate) fn rt_fragment_spv_words() -> Result<Vec<u32>, RendererError> {
    if RT_FRAG_SPV.is_empty() || !RT_FRAG_SPV.len().is_multiple_of(4) {
        return Err(RendererError::VulkanError(
            "ray-tracing fragment SPIR-V is missing or truncated".to_string(),
        ));
    }
    Ok(RT_FRAG_SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub(crate) fn query_ray_tracing_support(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> bool {
    let Ok(exts) = (unsafe { instance.enumerate_device_extension_properties(physical_device) })
    else {
        return false;
    };
    let has = |name: &CStr| {
        exts.iter().any(|ext| {
            let ext_name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
            ext_name == name
        })
    };
    if !has(ash::khr::acceleration_structure::NAME)
        || !has(ash::khr::ray_query::NAME)
        || !has(ash::khr::deferred_host_operations::NAME)
    {
        return false;
    }

    let mut as_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut rq_features = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut bda_features = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut as_features)
        .push_next(&mut rq_features)
        .push_next(&mut bda_features);
    unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };
    as_features.acceleration_structure == vk::TRUE
        && rq_features.ray_query == vk::TRUE
        && bda_features.buffer_device_address == vk::TRUE
}

pub(crate) fn query_scratch_alignment(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> u32 {
    let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut as_props);
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
    as_props
        .min_acceleration_structure_scratch_offset_alignment
        .max(1)
}

pub(crate) fn pack_rt_scene(
    scene: &Scene,
    mesh_alive: &[bool],
    mesh_matrices: &[Mat4],
    mesh_instances: &[Option<Vec<Mat4>>],
    mesh_diffuse: &[[f32; 4]],
) -> PackedRtScene {
    let mut packed = PackedRtScene {
        positions: Vec::new(),
        indices: Vec::new(),
        meshes: Vec::new(),
        diffuse: Vec::new(),
        transforms: Vec::new(),
        blas: Vec::new(),
        instances: Vec::new(),
    };

    for (slot, mesh) in scene.meshes.iter().enumerate() {
        if !mesh_alive.get(slot).copied().unwrap_or(false) {
            continue;
        }
        let Some(range) = pack_mesh_geometry(mesh, &mut packed.positions, &mut packed.indices)
        else {
            continue;
        };
        let blas_index = packed.blas.len() as u32;
        packed.blas.push(range);

        let diffuse = mesh_diffuse
            .get(slot)
            .copied()
            .unwrap_or([0.8, 0.8, 0.8, 1.0]);
        let default_matrix = mesh_matrices
            .get(slot)
            .copied()
            .unwrap_or_else(|| *mesh.matrix.borrow());
        let instance_xforms = mesh_instances
            .get(slot)
            .and_then(|opt| opt.as_ref())
            .filter(|v| !v.is_empty());
        if let Some(xforms) = instance_xforms {
            for xform in xforms {
                push_tlas_instance(&mut packed, range, blas_index, *xform, diffuse);
            }
        } else {
            push_tlas_instance(&mut packed, range, blas_index, default_matrix, diffuse);
        }
    }
    packed
}

fn pack_mesh_geometry(
    mesh: &Mesh,
    positions: &mut Vec<[f32; 4]>,
    indices: &mut Vec<u32>,
) -> Option<BlasRange> {
    if mesh.vertices.len() < 3 {
        return None;
    }
    let first_vertex = positions.len() as u32;
    for v in &mesh.vertices {
        positions.push([v.position[0], v.position[1], v.position[2], 1.0]);
    }
    let first_index = indices.len() as u32;
    if mesh.indices.is_empty() {
        let tri_verts = (mesh.vertices.len() / 3) * 3;
        if tri_verts < 3 {
            positions.truncate(first_vertex as usize);
            return None;
        }
        indices.extend(0..tri_verts as u32);
        Some(BlasRange {
            first_index,
            index_count: tri_verts as u32,
            first_vertex,
            vertex_count: mesh.vertices.len() as u32,
        })
    } else {
        let tri_indices = (mesh.indices.len() / 3) * 3;
        if tri_indices < 3 {
            positions.truncate(first_vertex as usize);
            return None;
        }
        indices.extend(mesh.indices.iter().take(tri_indices).copied());
        Some(BlasRange {
            first_index,
            index_count: tri_indices as u32,
            first_vertex,
            vertex_count: mesh.vertices.len() as u32,
        })
    }
}

fn push_tlas_instance(
    packed: &mut PackedRtScene,
    range: BlasRange,
    blas_index: u32,
    transform: Mat4,
    diffuse: [f32; 4],
) {
    let custom_index = packed.meshes.len() as u32;
    packed.meshes.push(RtMeshRecord {
        first_index: range.first_index,
        index_count: range.index_count,
        first_vertex: range.first_vertex,
        _pad: 0,
    });
    packed.diffuse.push(diffuse);
    packed.transforms.push(transform.to_cols_array_2d());
    packed.instances.push(TlasInstance {
        blas_index,
        custom_index,
        transform,
    });
}

fn align_up(value: u64, align: u64) -> u64 {
    if align <= 1 {
        value
    } else {
        (value + align - 1) & !(align - 1)
    }
}

fn to_vk_transform(m: Mat4) -> vk::TransformMatrixKHR {
    let c = m.to_cols_array_2d();
    vk::TransformMatrixKHR {
        matrix: [
            c[0][0], c[1][0], c[2][0], c[3][0], c[0][1], c[1][1], c[2][1], c[3][1], c[0][2],
            c[1][2], c[2][2], c[3][2],
        ],
    }
}

unsafe fn buffer_address(device: &ash::Device, buffer: vk::Buffer) -> vk::DeviceAddress {
    device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
}

fn create_rt_buffer(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    properties: vk::MemoryPropertyFlags,
) -> Result<GpuBuffer, RendererError> {
    let size = size.max(16);
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&info, None)? };
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mem_type = crate::backend::vulkan::find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        properties,
    )?;
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
        alloc = alloc.push_next(&mut flags);
    }
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_buffer_memory(buffer, memory, 0)? };
    Ok(GpuBuffer { buffer, memory })
}

fn upload_rt_buffer(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    bytes: &[u8],
    usage: vk::BufferUsageFlags,
) -> Result<GpuBuffer, RendererError> {
    let size = (bytes.len() as vk::DeviceSize).max(16);
    let staging = create_rt_buffer(
        instance,
        physical_device,
        device,
        size,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    unsafe {
        let ptr =
            device.map_memory(staging.memory, 0, size, vk::MemoryMapFlags::empty())? as *mut u8;
        if !bytes.is_empty() {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        }
        device.unmap_memory(staging.memory);
    }
    let buffer = create_rt_buffer(
        instance,
        physical_device,
        device,
        size,
        vk::BufferUsageFlags::TRANSFER_DST | usage,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    crate::backend::vulkan::copy_buffer(
        device,
        command_pool,
        queue,
        staging.buffer,
        buffer.buffer,
        size,
    )?;
    unsafe {
        device.destroy_buffer(staging.buffer, None);
        device.free_memory(staging.memory, None);
    }
    Ok(buffer)
}

pub(crate) fn create_rt_descriptor_set_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(5)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

impl VulkanRayTracing {
    pub(crate) fn init_supported(
        &mut self,
        instance: &ash::Instance,
        device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        descriptor_pool: vk::DescriptorPool,
    ) -> Result<(), RendererError> {
        self.supported = true;
        self.scratch_align = query_scratch_alignment(instance, physical_device);
        self.as_loader = Some(ash::khr::acceleration_structure::Device::new(
            instance, device,
        ));
        self.descriptor_set_layout = create_rt_descriptor_set_layout(device)?;
        let layouts = [self.descriptor_set_layout];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts);
        self.descriptor_set = unsafe { device.allocate_descriptor_sets(&alloc)?[0] };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rebuild(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        command_pool: vk::CommandPool,
        queue: vk::Queue,
        packed: &PackedRtScene,
    ) -> Result<(), RendererError> {
        unsafe {
            device.device_wait_idle()?;
            self.destroy_accel(device);
        }
        if packed.blas.is_empty() || packed.instances.is_empty() {
            self.dirty = false;
            return Ok(());
        }
        let loader = self
            .as_loader
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("ray tracing loader missing".to_string()))?;

        let storage_as = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        self.positions = Some(upload_rt_buffer(
            instance,
            physical_device,
            device,
            command_pool,
            queue,
            bytemuck::cast_slice(&packed.positions),
            storage_as,
        )?);
        self.indices = Some(upload_rt_buffer(
            instance,
            physical_device,
            device,
            command_pool,
            queue,
            bytemuck::cast_slice(&packed.indices),
            storage_as,
        )?);
        self.meshes = Some(upload_rt_buffer(
            instance,
            physical_device,
            device,
            command_pool,
            queue,
            bytemuck::cast_slice(&packed.meshes),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?);
        self.diffuse = Some(upload_rt_buffer(
            instance,
            physical_device,
            device,
            command_pool,
            queue,
            bytemuck::cast_slice(&packed.diffuse),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?);
        self.transforms = Some(upload_rt_buffer(
            instance,
            physical_device,
            device,
            command_pool,
            queue,
            bytemuck::cast_slice(&packed.transforms),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?);

        let pos_buf = self
            .positions
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("RT positions buffer missing".to_string()))?
            .buffer;
        let idx_buf = self
            .indices
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("RT indices buffer missing".to_string()))?
            .buffer;
        let pos_addr = unsafe { buffer_address(device, pos_buf) };
        let idx_addr = unsafe { buffer_address(device, idx_buf) };

        let mut max_scratch = 0u64;
        let mut blas_sizes = Vec::with_capacity(packed.blas.len());
        for range in &packed.blas {
            let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: pos_addr + (range.first_vertex as u64) * 16,
                })
                .vertex_stride(16)
                .max_vertex(range.vertex_count.saturating_sub(1))
                .index_type(vk::IndexType::UINT32)
                .index_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: idx_addr + (range.first_index as u64) * 4,
                });
            let mut geom_data = vk::AccelerationStructureGeometryDataKHR::default();
            geom_data.triangles = triangles;
            let geometry = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .geometry(geom_data)
                .flags(vk::GeometryFlagsKHR::OPAQUE);
            let geometries = [geometry];
            let primitive_count = range.index_count / 3;
            let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .geometries(&geometries);
            let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            unsafe {
                loader.get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &build_info,
                    &[primitive_count],
                    &mut sizes,
                );
            }
            max_scratch = max_scratch.max(sizes.build_scratch_size);
            blas_sizes.push(sizes);
        }

        let mut blas_handles = Vec::with_capacity(packed.blas.len());
        for (i, range) in packed.blas.iter().enumerate() {
            let sizes = blas_sizes[i];
            let as_buf = create_rt_buffer(
                instance,
                physical_device,
                device,
                sizes.acceleration_structure_size,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let create_info = vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(as_buf.buffer)
                .size(sizes.acceleration_structure_size)
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
            let handle = unsafe { loader.create_acceleration_structure(&create_info, None)? };
            self.blas.push(AccelStruct {
                handle,
                buffer: as_buf.buffer,
                memory: as_buf.memory,
            });
            blas_handles.push(handle);
            let _ = range;
        }

        let mut vk_instances = Vec::with_capacity(packed.instances.len());
        for inst in &packed.instances {
            let blas = self.blas[inst.blas_index as usize].handle;
            let addr_info = vk::AccelerationStructureDeviceAddressInfoKHR::default()
                .acceleration_structure(blas);
            let blas_addr = unsafe { loader.get_acceleration_structure_device_address(&addr_info) };
            vk_instances.push(vk::AccelerationStructureInstanceKHR {
                transform: to_vk_transform(inst.transform),
                instance_custom_index_and_mask: vk::Packed24_8::new(inst.custom_index, 0xFF),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                    device_handle: blas_addr,
                },
            });
        }
        let instance_bytes = unsafe {
            std::slice::from_raw_parts(
                vk_instances.as_ptr() as *const u8,
                vk_instances.len() * std::mem::size_of::<vk::AccelerationStructureInstanceKHR>(),
            )
        };
        self.instances = Some(upload_rt_buffer(
            instance,
            physical_device,
            device,
            command_pool,
            queue,
            instance_bytes,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        )?);
        let inst_buf = self
            .instances
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("RT instances buffer missing".to_string()))?
            .buffer;
        let inst_addr = unsafe { buffer_address(device, inst_buf) };

        let instances_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: inst_addr,
            });
        let mut tlas_geom_data = vk::AccelerationStructureGeometryDataKHR::default();
        tlas_geom_data.instances = instances_data;
        let tlas_geometry = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(tlas_geom_data);
        let tlas_geometries = [tlas_geometry];
        let tlas_build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&tlas_geometries);
        let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            loader.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &tlas_build,
                &[packed.instances.len() as u32],
                &mut tlas_sizes,
            );
        }
        max_scratch = max_scratch.max(tlas_sizes.build_scratch_size);
        let align = self.scratch_align as u64;
        let scratch_size = align_up(max_scratch.saturating_add(align), align).max(256);
        self.scratch = Some(create_rt_buffer(
            instance,
            physical_device,
            device,
            scratch_size,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?);
        let scratch_buf = self
            .scratch
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("RT scratch buffer missing".to_string()))?
            .buffer;
        let scratch_addr = align_up(
            unsafe { buffer_address(device, scratch_buf) },
            self.scratch_align as u64,
        );

        let tlas_buf = create_rt_buffer(
            instance,
            physical_device,
            device,
            tlas_sizes.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let tlas_create = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(tlas_buf.buffer)
            .size(tlas_sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
        let tlas_handle = unsafe { loader.create_acceleration_structure(&tlas_create, None)? };
        self.tlas = Some(AccelStruct {
            handle: tlas_handle,
            buffer: tlas_buf.buffer,
            memory: tlas_buf.memory,
        });

        let cmd = crate::backend::vulkan::begin_single_time_commands(device, command_pool)?;
        for (i, range) in packed.blas.iter().enumerate() {
            let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: pos_addr + (range.first_vertex as u64) * 16,
                })
                .vertex_stride(16)
                .max_vertex(range.vertex_count.saturating_sub(1))
                .index_type(vk::IndexType::UINT32)
                .index_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: idx_addr + (range.first_index as u64) * 4,
                });
            let mut geom_data = vk::AccelerationStructureGeometryDataKHR::default();
            geom_data.triangles = triangles;
            let geometry = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .geometry(geom_data)
                .flags(vk::GeometryFlagsKHR::OPAQUE);
            let geometries = [geometry];
            let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .dst_acceleration_structure(blas_handles[i])
                .geometries(&geometries)
                .scratch_data(vk::DeviceOrHostAddressKHR {
                    device_address: scratch_addr,
                });
            let range_info = vk::AccelerationStructureBuildRangeInfoKHR::default()
                .primitive_count(range.index_count / 3)
                .primitive_offset(0)
                .first_vertex(0)
                .transform_offset(0);
            let ranges = [range_info];
            unsafe {
                loader.cmd_build_acceleration_structures(cmd, &[build_info], &[&ranges]);
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                    .dst_access_mask(
                        vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                            | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                    );
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                    vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
        }

        let tlas_build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .dst_acceleration_structure(tlas_handle)
            .geometries(&tlas_geometries)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_addr,
            });
        let tlas_range = vk::AccelerationStructureBuildRangeInfoKHR::default()
            .primitive_count(packed.instances.len() as u32);
        let tlas_ranges = [tlas_range];
        unsafe {
            loader.cmd_build_acceleration_structures(cmd, &[tlas_build], &[&tlas_ranges]);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        crate::backend::vulkan::end_single_time_commands(device, command_pool, queue, cmd)?;

        self.write_descriptors(device)?;
        self.built = true;
        self.dirty = false;
        Ok(())
    }

    fn write_descriptors(&self, device: &ash::Device) -> Result<(), RendererError> {
        let tlas = self
            .tlas
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("TLAS missing".to_string()))?;
        let positions = self
            .positions
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("RT positions buffer missing".to_string()))?;
        let indices = self
            .indices
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("RT indices buffer missing".to_string()))?;
        let meshes = self
            .meshes
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("RT meshes buffer missing".to_string()))?;
        let diffuse = self
            .diffuse
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("RT diffuse buffer missing".to_string()))?;
        let transforms = self
            .transforms
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("RT transforms buffer missing".to_string()))?;
        let tlas_handles = [tlas.handle];
        let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&tlas_handles);
        let pos_info = [vk::DescriptorBufferInfo::default()
            .buffer(positions.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let idx_info = [vk::DescriptorBufferInfo::default()
            .buffer(indices.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let mesh_info = [vk::DescriptorBufferInfo::default()
            .buffer(meshes.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let diff_info = [vk::DescriptorBufferInfo::default()
            .buffer(diffuse.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let xform_info = [vk::DescriptorBufferInfo::default()
            .buffer(transforms.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .push_next(&mut as_write),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&pos_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&idx_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&mesh_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&diff_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&xform_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::Vertex8f32;
    use std::cell::RefCell;

    fn tri_mesh(name: &str) -> Mesh {
        Mesh {
            name: name.to_string(),
            vertices: vec![
                Vertex8f32 {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    texcoord: [0.0, 0.0],
                },
                Vertex8f32 {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    texcoord: [1.0, 0.0],
                },
                Vertex8f32 {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    texcoord: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
            lods: Vec::new(),
            material_index: 0,
            radius: 1.0,
            center: [0.0, 0.0, 0.0],
            matrix: RefCell::new(Mat4::IDENTITY),
        }
    }

    #[test]
    fn pack_rt_scene_emits_blas_and_instance_records() {
        let scene = Scene {
            materials: Vec::new(),
            meshes: vec![tri_mesh("tri")],
            images: Vec::new(),
        };
        let packed = pack_rt_scene(
            &scene,
            &[true],
            &[Mat4::from_translation(glam::Vec3::X)],
            &[None],
            &[[0.2, 0.4, 0.6, 1.0]],
        );
        assert_eq!(packed.positions.len(), 3);
        assert_eq!(packed.indices, vec![0, 1, 2]);
        assert_eq!(packed.blas.len(), 1);
        assert_eq!(packed.instances.len(), 1);
        assert_eq!(packed.diffuse[0], [0.2, 0.4, 0.6, 1.0]);
    }
}
