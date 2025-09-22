pub mod technique;

use std::{mem::ManuallyDrop, time::Instant};

use ash::{khr, vk};
use color_eyre::{
    Result,
    eyre::{Context, ContextCompat},
};
use glam::{Mat4, Vec3};
use gpu_allocator::{
    MemoryLocation,
    vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc},
};
use winit::{
    raw_window_handle::{HasDisplayHandle, HasWindowHandle},
    window::Window,
};

use crate::{
    RenderTechnique, Ui,
    egui_integration::EguiRenderer,
    model::{self, iterate_vox_tree},
    svo::{self},
};

const MODEL: &str = "./models/medium_dragon.vox";

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct UiBuffer {
    max_march_steps: u32,
    shadows: u32,
    _pad: [u32; 2],
    sun_direction: glam::Vec3,
}

pub struct Model {
    model_image: vk::Image,
    palette_image: vk::Image,
    model_image_view: vk::ImageView,
    palette_image_view: vk::ImageView,
    model_allocation: Allocation,
    palette_allocation: Allocation,
    sampler: vk::Sampler,
    size: glam::IVec3,
}

impl RendererResource for Model {
    fn destroy(self, device: &ash::Device, allocator: &mut Allocator) {
        log::info!("Dropping Model");
        unsafe {
            device.destroy_image_view(self.model_image_view, None);
            device.destroy_image(self.model_image, None);
            allocator.free(self.model_allocation).unwrap();
            device.destroy_image_view(self.palette_image_view, None);
            device.destroy_image(self.palette_image, None);
            allocator.free(self.palette_allocation).unwrap();
            device.destroy_sampler(self.sampler, None);
        }
    }
}

impl Model {
    fn new_world(
        device: &ash::Device,
        allocator: &mut Allocator,
        transfer_queue: &Queue,
    ) -> Result<Self> {
        let model = dot_vox::load(MODEL).unwrap();
        let (min, max) = model::calculate_model_bounds(&model)?;
        let world_size = max - min + glam::IVec3::ONE;
        let mut voxel_data = vec![0u8; (world_size.x * world_size.y * world_size.z) as usize];
        let offset = -min;

        iterate_vox_tree(&model, |model, position, rotation| {
            let position = glam::vec3(position.x as f32, position.y as f32, position.z as f32);

            let model_size = glam::Mat3::from_cols_array_2d(&rotation.to_cols_array_2d())
                * glam::Vec3::new(
                    model.size.x as f32,
                    model.size.y as f32,
                    model.size.z as f32,
                );

            let corner_position = position - (model_size / 2.0);

            let rotation_matrix = glam::Mat3::from_cols_array_2d(&rotation.to_cols_array_2d());
            model.voxels.iter().for_each(|voxel| {
                let local_voxel_pos =
                    glam::Vec3::new(voxel.x as f32, voxel.y as f32, voxel.z as f32);

                let rotated_pos = rotation_matrix * local_voxel_pos;

                let world_pos = glam::IVec3::new(
                    (rotated_pos.x + corner_position.x).ceil() as i32,
                    (rotated_pos.z + corner_position.z).ceil() as i32,
                    -(rotated_pos.y + corner_position.y).ceil() as i32,
                );
                let array_pos = world_pos + offset;

                voxel_data[array_pos.x as usize
                    + (array_pos.y * world_size.x) as usize
                    + (array_pos.z * world_size.x * world_size.y) as usize] = voxel.i;
            })
        })?;

        let palette = model
            .palette
            .iter()
            .flat_map(<[u8; 4]>::from)
            .collect::<Vec<u8>>();

        let model_extent = vk::Extent3D {
            width: world_size.x as u32,
            height: world_size.y as u32,
            depth: world_size.z as u32,
        };
        let palette_extent = vk::Extent3D {
            width: 256,
            height: 1,
            depth: 1,
        };

        let (model_image, palette_image) = unsafe {
            (
                device.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_3D)
                        .format(vk::Format::R8_UINT)
                        .extent(model_extent)
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )?,
                device.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_1D)
                        .format(vk::Format::R8G8B8A8_UNORM)
                        .extent(palette_extent)
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )?,
            )
        };

        let model_allocation = allocator.allocate(&AllocationCreateDesc {
            name: "Voxel Model Image",
            requirements: unsafe { device.get_image_memory_requirements(model_image) },
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;

        let palette_allocation = allocator.allocate(&AllocationCreateDesc {
            name: "Voxel Palette Image",
            requirements: unsafe { device.get_image_memory_requirements(palette_image) },
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;

        unsafe {
            device.bind_image_memory(
                model_image,
                model_allocation.memory(),
                model_allocation.offset(),
            )?;
            device.bind_image_memory(
                palette_image,
                palette_allocation.memory(),
                palette_allocation.offset(),
            )?;
        }

        let mut staging_buffer = Renderer::create_buffer(
            allocator,
            device,
            voxel_data.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            Some("Staging Buffer"),
        )?;
        staging_buffer.allocation.mapped_slice_mut().unwrap()[..voxel_data.len()]
            .copy_from_slice(&voxel_data);

        let mut staging_buffer2 = Renderer::create_buffer(
            allocator,
            device,
            palette.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            Some("Staging Buffer"),
        )?;
        staging_buffer2.allocation.mapped_slice_mut().unwrap()[..palette.len()]
            .copy_from_slice(&palette);

        unsafe {
            let command_buffer = transfer_queue.command_buffers[0];

            device.begin_command_buffer(
                command_buffer,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;

            device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&[
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .image(model_image)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .level_count(1)
                                .layer_count(1),
                        ),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .image(palette_image)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .level_count(1)
                                .layer_count(1),
                        ),
                ]),
            );

            device.cmd_copy_buffer_to_image(
                command_buffer,
                staging_buffer.buffer,
                model_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .image_extent(model_extent)],
            );
            device.cmd_copy_buffer_to_image(
                command_buffer,
                staging_buffer2.buffer,
                palette_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .image_extent(palette_extent)],
            );

            device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&[
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image(model_image)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .level_count(1)
                                .layer_count(1),
                        ),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image(palette_image)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .level_count(1)
                                .layer_count(1),
                        ),
                ]),
            );

            device.end_command_buffer(command_buffer)?;
            device.queue_submit(
                transfer_queue.queue,
                &[vk::SubmitInfo::default().command_buffers(&[command_buffer])],
                vk::Fence::null(),
            )?;
            device.queue_wait_idle(transfer_queue.queue)?;

            allocator.free(staging_buffer.allocation)?;
            allocator.free(staging_buffer2.allocation)?;
            device.destroy_buffer(staging_buffer.buffer, None);
            device.destroy_buffer(staging_buffer2.buffer, None);
        }

        let (model_image_view, palette_image_view) = unsafe {
            (
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(model_image)
                        .view_type(vk::ImageViewType::TYPE_3D)
                        .format(vk::Format::R8_UINT)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .level_count(1)
                                .layer_count(1),
                        ),
                    None,
                )?,
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(palette_image)
                        .view_type(vk::ImageViewType::TYPE_1D)
                        .format(vk::Format::R8G8B8A8_UNORM)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .level_count(1)
                                .layer_count(1),
                        ),
                    None,
                )?,
            )
        };

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .border_color(vk::BorderColor::INT_TRANSPARENT_BLACK),
                None,
            )?
        };
        Ok(Self {
            size: world_size,
            model_image,
            model_image_view,
            model_allocation,
            palette_allocation,
            palette_image,
            palette_image_view,
            sampler,
        })
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CameraUbo {
    view: Mat4,
    proj: Mat4,
}

pub struct Renderer {
    instance: ash::Instance,
    device: ash::Device,

    egui: ManuallyDrop<EguiRenderer>,
    allocator: ManuallyDrop<Allocator>,
    camera_buffer: ManuallyDrop<BufferAllocation>,
    ui_buffer: ManuallyDrop<BufferAllocation>,
    world: ManuallyDrop<Model>,

    surface_loader: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    surface_format: vk::SurfaceFormatKHR,

    uniform_grid_resources: ManuallyDrop<TechniqueResources>,
    svo_resources: ManuallyDrop<TechniqueResources>,

    compute_image: vk::Image,
    compute_image_view: vk::ImageView,
    compute_allocation: ManuallyDrop<Allocation>,

    destroy_call_backs: Box<dyn Fn()>,
    graphics_queue: ManuallyDrop<Queue>,
    compute_queue: ManuallyDrop<Queue>,
    transfer_queue: ManuallyDrop<Queue>,

    surface_resolution: vk::Extent2D,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    image_views: Vec<vk::ImageView>,
    egui_image_views: Vec<vk::ImageView>,

    draw_sampler: vk::Sampler,
    draw_descriptor_set_layout: vk::DescriptorSetLayout,
    draw_pipeline_layout: vk::PipelineLayout,
    draw_pipeline: vk::Pipeline,
    draw_descriptor_sets: Vec<vk::DescriptorSet>,
    draw_descriptor_pool: vk::DescriptorPool,

    swapchain_loader: khr::swapchain::Device,
    current_frame: usize,

    timeline_semaphore: vk::Semaphore,
    frame_timeline_values: Vec<u64>,
    pub current_timeline_value: u64,

    image_available_semaphores: Vec<vk::Semaphore>,
    render_finished_semaphores: Vec<vk::Semaphore>,

    query_pools: Vec<vk::QueryPool>,
    timestamp_period: f32,
}

pub struct FrameTimings {
    pub gpu_wait_ms: f32,
    pub gpu_exec_ms: f32,
    pub cpu_record_ms: f32,
}

struct TechniqueResources {
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_sets: Vec<vk::DescriptorSet>,
    descriptor_pool: vk::DescriptorPool,
    buffers: Vec<BufferAllocation>,
    pc: Vec<u8>,
}

impl RendererResource for TechniqueResources {
    fn destroy(self, device: &ash::Device, allocator: &mut Allocator) {
        unsafe {
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);

            self.buffers.into_iter().for_each(|buffer| {
                allocator.free(buffer.allocation).unwrap();
                device.destroy_buffer(buffer.buffer, None);
            });
        }
    }
}

impl TechniqueResources {
    fn resize(&mut self, device: &ash::Device, image_view: vk::ImageView) {
        unsafe {
            device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_binding(0)
                    .dst_set(self.descriptor_sets[0])
                    .descriptor_count(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&[vk::DescriptorImageInfo::default()
                        .image_layout(vk::ImageLayout::GENERAL)
                        .image_view(image_view)])],
                &self
                    .descriptor_sets
                    .iter()
                    .skip(1)
                    .map(|descriptor_set| {
                        vk::CopyDescriptorSet::default()
                            .src_set(self.descriptor_sets[0])
                            .src_binding(0)
                            .src_array_element(0)
                            .dst_set(*descriptor_set)
                            .dst_binding(0)
                            .dst_array_element(0)
                            .descriptor_count(1)
                    })
                    .collect::<Vec<_>>(),
            );
        }
    }

    fn create_uniform_grid_resources(
        device: &ash::Device,
        images_count: u32,
        compute_image_view: vk::ImageView,
        camera_buffer_address: u64,
        ui_buffer_address: u64,
        world: &Model,
    ) -> Result<TechniqueResources> {
        unsafe {
            let descriptor_pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(images_count)
                    .pool_sizes(
                        &[
                            vk::DescriptorType::STORAGE_IMAGE,
                            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                        ]
                        .map(|kind| {
                            vk::DescriptorPoolSize::default()
                                .ty(kind)
                                .descriptor_count(images_count)
                        }),
                    ),
                None,
            )?;
            let descriptor_set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_count(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE),
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(1)
                        .descriptor_count(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE),
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(2)
                        .descriptor_count(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE),
                ]),
                None,
            )?;

            let layouts = vec![descriptor_set_layout; images_count as usize];

            let descriptor_sets = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&layouts),
            )?;

            device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .dst_set(descriptor_sets[0])
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&[vk::DescriptorImageInfo::default()
                            .image_layout(vk::ImageLayout::GENERAL)
                            .image_view(compute_image_view)]),
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_sets[0])
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[vk::DescriptorImageInfo::default()
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image_view(world.model_image_view)
                            .sampler(world.sampler)]),
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_sets[0])
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[vk::DescriptorImageInfo::default()
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image_view(world.palette_image_view)
                            .sampler(world.sampler)]),
                ],
                &descriptor_sets
                    .iter()
                    .skip(1)
                    .flat_map(|descriptor_set| {
                        (0..3).map(|binding| {
                            vk::CopyDescriptorSet::default()
                                .src_set(descriptor_sets[0])
                                .src_binding(binding)
                                .src_array_element(0)
                                .dst_set(*descriptor_set)
                                .dst_binding(binding)
                                .dst_array_element(0)
                                .descriptor_count(1)
                        })
                    })
                    .collect::<Vec<_>>(),
            );

            let (pipeline_layout, pipeline) = Renderer::create_compute_pipeline(
                device,
                &layouts,
                (size_of::<technique::uniform_grid::PushConstant>()) as u32,
                include_bytes!("../../target/shaders/raymarch.comp.spv"),
            )?;

            let pc = bytemuck::bytes_of(&technique::uniform_grid::PushConstant {
                camera_buffer: camera_buffer_address,
                ui_buffer: ui_buffer_address,
                world_size: world.size,
                _pad: [0; 4],
            })
            .to_vec();

            Ok(TechniqueResources {
                pipeline_layout,
                pipeline,
                descriptor_sets,
                descriptor_set_layout,
                descriptor_pool,
                buffers: vec![],
                pc,
            })
        }
    }

    fn create_svo_resources(
        device: &ash::Device,
        mut allocator: &mut Allocator,
        images_count: u32,
        compute_image_view: vk::ImageView,
        camera_buffer_address: u64,
        ui_buffer_address: u64,
        world: &Model, //Only useful for the palette and sampler
    ) -> Result<TechniqueResources> {
        unsafe {
            let (nodes_buffer, attachments_buffer, leaves_indices_buffer, world_size) = {
                let (svo, world_size) = {
                    let model = dot_vox::load(MODEL).unwrap();
                    let (min, max) = model::calculate_model_bounds(&model)?;
                    let world_size = max - min + glam::IVec3::ONE;
                    let mut voxel_data =
                        vec![0u8; (world_size.x * world_size.y * world_size.z) as usize];
                    let offset = -min;

                    iterate_vox_tree(&model, |model, position, rotation| {
                        let position =
                            glam::vec3(position.x as f32, position.y as f32, position.z as f32);

                        let model_size =
                            glam::Mat3::from_cols_array_2d(&rotation.to_cols_array_2d())
                                * glam::Vec3::new(
                                    model.size.x as f32,
                                    model.size.y as f32,
                                    model.size.z as f32,
                                );

                        let corner_position = position - (model_size / 2.0);

                        let rotation_matrix =
                            glam::Mat3::from_cols_array_2d(&rotation.to_cols_array_2d());
                        model.voxels.iter().for_each(|voxel| {
                            let local_voxel_pos =
                                glam::Vec3::new(voxel.x as f32, voxel.y as f32, voxel.z as f32);

                            let rotated_pos = rotation_matrix * local_voxel_pos;

                            let world_pos = glam::IVec3::new(
                                (rotated_pos.x + corner_position.x).ceil() as i32,
                                (rotated_pos.z + corner_position.z).ceil() as i32,
                                -(rotated_pos.y + corner_position.y).ceil() as i32,
                            );
                            let array_pos = world_pos + offset;

                            voxel_data[array_pos.x as usize
                                + (array_pos.y * world_size.x) as usize
                                + (array_pos.z * world_size.x * world_size.y) as usize] = voxel.i;
                        })
                    })?;

                    (
                        svo::SvoBuilder::build(
                            voxel_data,
                            (
                                world_size.x as u32,
                                world_size.y as u32,
                                world_size.z as u32,
                            ),
                        ),
                        glam::Vec3::ONE
                            * (world_size.max_element() as u32).next_power_of_two() as f32,
                    )
                };

                let nodes_size = size_of_val(svo.nodes.as_slice());
                let mut nodes_buffer = Renderer::create_buffer(
                    &mut allocator,
                    &device,
                    nodes_size as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    Some("Svo Buffer"),
                )?;

                let attachments_size = size_of_val(svo.attachments.as_slice());
                let mut attachments_buffer = Renderer::create_buffer(
                    &mut allocator,
                    &device,
                    attachments_size as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    Some("Attachments Buffer"),
                )?;

                let leaves_indices_size = size_of_val(svo.leaves_indices.as_slice());
                let mut leaves_indices_buffer = Renderer::create_buffer(
                    &mut allocator,
                    &device,
                    leaves_indices_size as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    Some("Leaves Indices Buffer"),
                )?;

                nodes_buffer.allocation.mapped_slice_mut().unwrap()[..nodes_size]
                    .copy_from_slice(bytemuck::cast_slice(&svo.nodes));
                attachments_buffer.allocation.mapped_slice_mut().unwrap()[..attachments_size]
                    .copy_from_slice(bytemuck::cast_slice(&svo.attachments));
                leaves_indices_buffer.allocation.mapped_slice_mut().unwrap()[..leaves_indices_size]
                    .copy_from_slice(bytemuck::cast_slice(&svo.leaves_indices));

                (
                    nodes_buffer,
                    attachments_buffer,
                    leaves_indices_buffer,
                    world_size,
                )
            };

            let descriptor_pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(images_count)
                    .pool_sizes(
                        &[
                            vk::DescriptorType::STORAGE_IMAGE,
                            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                        ]
                        .map(|kind| {
                            vk::DescriptorPoolSize::default()
                                .ty(kind)
                                .descriptor_count(images_count)
                        }),
                    ),
                None,
            )?;
            let descriptor_set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_count(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE),
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(2)
                        .descriptor_count(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE),
                ]),
                None,
            )?;

            let layouts = vec![descriptor_set_layout; images_count as usize];

            let descriptor_sets = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&layouts),
            )?;

            device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .dst_set(descriptor_sets[0])
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&[vk::DescriptorImageInfo::default()
                            .image_layout(vk::ImageLayout::GENERAL)
                            .image_view(compute_image_view)]),
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_sets[0])
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[vk::DescriptorImageInfo::default()
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image_view(world.palette_image_view)
                            .sampler(world.sampler)]),
                ],
                &descriptor_sets
                    .iter()
                    .skip(1)
                    .flat_map(|descriptor_set| {
                        [0, 2].map(|binding| {
                            vk::CopyDescriptorSet::default()
                                .src_set(descriptor_sets[0])
                                .src_binding(binding)
                                .src_array_element(0)
                                .dst_set(*descriptor_set)
                                .dst_binding(binding)
                                .dst_array_element(0)
                                .descriptor_count(1)
                        })
                    })
                    .collect::<Vec<_>>(),
            );

            let (pipeline_layout, pipeline) = Renderer::create_compute_pipeline(
                device,
                &layouts,
                (size_of::<technique::svo::PushConstant>()) as u32,
                include_bytes!("../../target/shaders/svo.comp.spv"),
            )?;

            let pc = std::mem::transmute::<_, [u8; 60]>(technique::svo::PushConstant {
                node_buffer: device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(nodes_buffer.buffer),
                ),
                attachment_buffer: device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(attachments_buffer.buffer),
                ),
                leaves_indices_buffer: device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(leaves_indices_buffer.buffer),
                ),
                ui_buffer: ui_buffer_address,
                camera_buffer: camera_buffer_address,
                _pad: [0; 8],
                world_size,
            })
            .to_vec();

            let buffers = vec![nodes_buffer, attachments_buffer, leaves_indices_buffer];

            Ok(TechniqueResources {
                pipeline_layout,
                pipeline,
                descriptor_sets,
                descriptor_set_layout,
                descriptor_pool,
                buffers,
                pc,
            })
        }
    }
}

#[allow(unused)]
struct Queue {
    queue: vk::Queue,
    family_index: u32,
    queue_index: u32,
    command_pool: vk::CommandPool,
    command_buffers: Box<[vk::CommandBuffer]>,
}

pub trait RendererResource {
    fn destroy(self, device: &ash::Device, allocator: &mut Allocator);
}

impl RendererResource for Queue {
    fn destroy(self, device: &ash::Device, _allocator: &mut Allocator) {
        unsafe {
            device.destroy_command_pool(self.command_pool, None);
        }
    }
}

impl Renderer {
    fn create_command_buffers(
        device: &ash::Device,
        command_pool: vk::CommandPool,
        buffer_count: u32,
    ) -> Result<Box<[vk::CommandBuffer]>> {
        let command_buffer_allocate_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(buffer_count);
        Ok(unsafe {
            device
                .allocate_command_buffers(&command_buffer_allocate_info)?
                .into_boxed_slice()
        })
    }

    fn create_command_pools(
        device: &ash::Device,
        queue_family_index: u32,
    ) -> Result<vk::CommandPool> {
        let command_pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

        Ok(unsafe { device.create_command_pool(&command_pool_info, None)? })
    }

    fn create_device_and_queues<const N: usize>(
        instance: &ash::Instance,
        surface: vk::SurfaceKHR,
        surface_loader: &khr::surface::Instance,
        physical_device: vk::PhysicalDevice,
        flags: &[(vk::QueueFlags, u32); N],
    ) -> Option<(ash::Device, [Queue; N])> {
        let family_props =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };

        let mut res = flags.map(|(_, buffer_count)| (0, 0, buffer_count));
        let mut queue_prio = vec![0; family_props.len()];

        flags
            .iter()
            .map(|flag| {
                family_props.iter().enumerate().find_map(|(index, &queue)| {
                    match &flag.0 {
                        //Graphics need to support presentation too
                        &vk::QueueFlags::GRAPHICS => {
                            let supports_presentation = unsafe {
                                surface_loader
                                    .get_physical_device_surface_support(
                                        physical_device,
                                        index as u32,
                                        surface,
                                    )
                                    .is_ok_and(|t| t)
                            };
                            supports_presentation
                                && queue.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                        }
                        _ => queue.queue_flags.contains(flag.0),
                    }
                    .then_some(index as u32)
                })
            })
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .enumerate()
            .for_each(|(index, queue)| {
                (res[index].0, res[index].1) = (queue, queue_prio[queue as usize]);
                queue_prio[queue as usize] += 1;
            });

        let queue_prio = queue_prio
            .into_iter()
            .map(|fam| vec![1.0; fam as usize])
            .collect::<Vec<_>>();

        let queue_create_infos = queue_prio
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .map(|(index, fam)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(index as u32)
                    .queue_priorities(fam)
            })
            .collect::<Vec<_>>();

        let device = unsafe {
            let features13 = &mut vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(true)
                .synchronization2(true);

            let features12 = &mut vk::PhysicalDeviceVulkan12Features::default()
                .timeline_semaphore(true)
                .buffer_device_address(true);

            let extensions = &[
                ash::khr::swapchain::NAME.as_ptr(),
                ash::khr::swapchain_mutable_format::NAME.as_ptr(),
            ];
            let device_create_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_create_infos)
                .enabled_extension_names(extensions)
                .push_next(features13)
                .push_next(features12);

            instance
                .create_device(physical_device, &device_create_info, None)
                .unwrap()
        };

        let res = res.map(|(family_index, queue_index, buffer_count)| unsafe {
            let queue = device.get_device_queue(family_index, queue_index);

            let command_pool = Self::create_command_pools(&device, family_index)
                .expect("couldn't create command pools!");
            Queue {
                queue,
                family_index,
                queue_index,
                command_pool,
                command_buffers: Self::create_command_buffers(&device, command_pool, buffer_count)
                    .expect("couldn't create command buffers!"),
            }
        });
        Some((device, res))
    }

    pub fn new(window: &Window, font_image: &egui::FontImage) -> Result<Self> {
        let entry = ash::Entry::linked();

        let extensions = &[
            ash_window::enumerate_required_extensions(window.display_handle()?.as_raw())?,
            &[ash::ext::debug_utils::NAME.as_ptr()],
        ]
        .concat();

        //SAFETY: Entry is linked statically
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(
                        &vk::ApplicationInfo::default()
                            .application_name(c"Vulkan App")
                            .engine_name(c"Vulkan Engine")
                            .api_version(vk::API_VERSION_1_3),
                    )
                    .enabled_extension_names(extensions)
                    .enabled_layer_names(&[
                        #[cfg(debug_assertions)]
                        c"VK_LAYER_KHRONOS_validation".as_ptr(),
                    ])
                    .push_next(
                        &mut vk::ValidationFeaturesEXT::default().enabled_validation_features(&[
                            vk::ValidationFeatureEnableEXT::BEST_PRACTICES,
                            vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION,
                            vk::ValidationFeatureEnableEXT::DEBUG_PRINTF,
                        ]),
                    ),
                None,
            )?
        };

        let debug_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::INFO
                    | vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(vulkan_debug_callback));

        let debug_utils_loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
        let debug_call_back =
            unsafe { debug_utils_loader.create_debug_utils_messenger(&debug_info, None)? };

        let surface = unsafe {
            ash_window::create_surface(
                &entry,
                &instance,
                window.display_handle()?.as_raw(),
                window.window_handle()?.as_raw(),
                None,
            )?
        };

        let physical_device = unsafe { instance.enumerate_physical_devices()?[0] };

        let surface_loader = khr::surface::Instance::new(&entry, &instance);

        let surface_format = unsafe {
            (surface_loader.get_physical_device_surface_formats(physical_device, surface)?)[0]
        };

        let capabilities = unsafe {
            surface_loader.get_physical_device_surface_capabilities(physical_device, surface)?
        };
        unsafe {
            // Necessary so that validation layers do not complain
            _ = surface_loader
                .get_physical_device_surface_present_modes(physical_device, surface)?
        }

        let min_images = capabilities.min_image_count + 1;

        let (device, [graphics_queue, compute_queue, transfer_queue]) =
            Self::create_device_and_queues(
                &instance,
                surface,
                &surface_loader,
                physical_device,
                &[
                    (vk::QueueFlags::GRAPHICS, min_images),
                    (vk::QueueFlags::COMPUTE, min_images),
                    (vk::QueueFlags::TRANSFER, 1),
                ],
            )
            .expect("couldn't create queues");

        let mut allocator = {
            Allocator::new(&AllocatorCreateDesc {
                instance: instance.clone(),
                device: device.clone(),
                physical_device,
                debug_settings: Default::default(),
                buffer_device_address: true,
                allocation_sizes: Default::default(),
            })?
        };

        let surface_resolution = match capabilities.current_extent.width {
            u32::MAX => vk::Extent2D {
                width: window.inner_size().width,
                height: window.inner_size().height,
            },
            _ => capabilities.current_extent,
        };
        let swapchain_loader = khr::swapchain::Device::new(&instance, &device);

        let (swapchain, images, image_views, egui_image_views) = Self::create_swapchain_resources(
            &device,
            surface,
            surface_resolution,
            surface_format,
            &swapchain_loader,
            min_images,
            vk::SwapchainKHR::null(),
        )?;

        //COMPUTE
        let (compute_image, compute_image_view, compute_allocation) =
            Self::create_compute_resources(&device, &mut allocator, surface_resolution)?;

        let world = Model::new_world(&device, &mut allocator, &transfer_queue)?;

        let camera_buffer = Self::create_buffer(
            &mut allocator,
            &device,
            (size_of::<CameraUbo>()) as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            Some("Camera Buffer"),
        )?;
        let camera_buffer_address = unsafe {
            device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(camera_buffer.buffer),
            )
        };
        let ui_buffer = Self::create_buffer(
            &mut allocator,
            &device,
            size_of::<UiBuffer>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            Some("Ui Buffer"),
        )?;
        let ui_buffer_address = unsafe {
            device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(ui_buffer.buffer),
            )
        };

        let uniform_grid_resources = TechniqueResources::create_uniform_grid_resources(
            &device,
            images.len() as u32,
            compute_image_view,
            camera_buffer_address,
            ui_buffer_address,
            &world,
        )?;

        //GRAPHICS
        let draw_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .anisotropy_enable(false)
                    .border_color(vk::BorderColor::INT_OPAQUE_BLACK)
                    .unnormalized_coordinates(false)
                    .compare_enable(false)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR),
                None,
            )?
        };

        let draw_descriptor_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                ]),
                None,
            )?
        };

        let (draw_descriptor_sets, draw_descriptor_pool) = {
            let descriptor_pool = unsafe {
                device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(images.len() as u32)
                        .pool_sizes(&[vk::DescriptorPoolSize::default()
                            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .descriptor_count(images.len() as u32)]),
                    None,
                )?
            };

            let layouts = vec![draw_descriptor_set_layout; images.len()];
            let sets = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(descriptor_pool)
                        .set_layouts(&layouts),
                )?
            };

            for &set in &sets {
                unsafe {
                    device.update_descriptor_sets(
                        &[vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&[vk::DescriptorImageInfo::default()
                                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                                .image_view(compute_image_view)
                                .sampler(draw_sampler)])],
                        &[],
                    );
                }
            }
            (sets, descriptor_pool)
        };

        // Create the pipeline layout and the graphics pipeline for the draw pass
        let (draw_pipeline_layout, draw_pipeline) =
            Self::create_draw_pipeline(&device, draw_descriptor_set_layout, surface_format.format)?;

        let mut timeline_semaphore_type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);

        let timeline_semaphore_info =
            vk::SemaphoreCreateInfo::default().push_next(&mut timeline_semaphore_type_info);

        let timeline_semaphore =
            unsafe { device.create_semaphore(&timeline_semaphore_info, None)? };

        let (present_semaphores, render_semaphores) = (0..images.len())
            .map(|_| unsafe {
                Ok((
                    device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
                    device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();

        log::info!("Number of frames in flight: {}", images.len());

        let mut egui = EguiRenderer::new(&device, &mut allocator, images.len() as u32)?;

        unsafe {
            let command_buffer = transfer_queue.command_buffers[0];
            device
                .begin_command_buffer(
                    command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();

            let staging_buffer = egui
                .upload_font_texture(&device, &mut allocator, command_buffer, font_image)
                .unwrap();

            device.end_command_buffer(command_buffer).unwrap();
            device
                .queue_submit(
                    transfer_queue.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[command_buffer])],
                    vk::Fence::null(),
                )
                .unwrap();
            device.queue_wait_idle(transfer_queue.queue).unwrap();

            allocator.free(staging_buffer.allocation)?;
            device.destroy_buffer(staging_buffer.buffer, None);
        }

        //Query pools
        let pdevice_props = unsafe { instance.get_physical_device_properties(physical_device) };
        let timestamp_period = pdevice_props.limits.timestamp_period;

        let query_pools = (0..images.len())
            .map(|_| unsafe {
                device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;

        let svo_resources = TechniqueResources::create_svo_resources(
            &device,
            &mut allocator,
            images.len() as u32,
            compute_image_view,
            camera_buffer_address,
            ui_buffer_address,
            &world,
        )?;

        Ok(Self {
            egui_image_views,
            svo_resources: ManuallyDrop::new(svo_resources),
            uniform_grid_resources: ManuallyDrop::new(uniform_grid_resources),
            egui: ManuallyDrop::new(egui),
            world: ManuallyDrop::new(world),
            instance,
            camera_buffer: ManuallyDrop::new(camera_buffer),
            ui_buffer: ManuallyDrop::new(ui_buffer),
            device,
            surface,
            allocator: ManuallyDrop::new(allocator),
            surface_loader,
            surface_format,
            destroy_call_backs: Box::new(move || unsafe {
                debug_utils_loader.destroy_debug_utils_messenger(debug_call_back, None);
            }),
            graphics_queue: ManuallyDrop::new(graphics_queue),
            compute_queue: ManuallyDrop::new(compute_queue),
            transfer_queue: ManuallyDrop::new(transfer_queue),
            surface_resolution,
            swapchain,
            frame_timeline_values: vec![0; images.len()],
            images,
            image_views,
            draw_descriptor_set_layout,
            draw_descriptor_sets,
            draw_pipeline,
            draw_pipeline_layout,
            draw_sampler,
            draw_descriptor_pool,
            compute_allocation,
            compute_image,
            compute_image_view,
            swapchain_loader,
            current_frame: 0,
            timeline_semaphore,
            current_timeline_value: 0,
            image_available_semaphores: present_semaphores,
            render_finished_semaphores: render_semaphores,

            query_pools,
            timestamp_period,
        })
    }

    fn create_compute_pipeline(
        device: &ash::Device,
        descriptor_set_layouts: &[vk::DescriptorSetLayout],
        push_constant_size: u32,
        shader_spv_bytes: &[u8],
    ) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(descriptor_set_layouts)
                    .push_constant_ranges(&[vk::PushConstantRange::default()
                        .size(push_constant_size)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)]),
                None,
            )?
        };

        let compute_code_aligned = &shader_spv_bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect::<Vec<_>>();
        let compute_shader_module = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(compute_code_aligned),
                None,
            )?
        };

        let pipeline = unsafe {
            device
                .create_compute_pipelines(
                    vk::PipelineCache::default(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .layout(pipeline_layout)
                        .stage(
                            vk::PipelineShaderStageCreateInfo::default()
                                .stage(vk::ShaderStageFlags::COMPUTE)
                                .module(compute_shader_module)
                                .name(c"main"),
                        )],
                    None,
                )
                .map_err(|(_, err)| err)?[0]
        };

        unsafe { device.destroy_shader_module(compute_shader_module, None) };

        Ok((pipeline_layout, pipeline))
    }

    pub fn update_egui_textures(&mut self, textures_delta: &egui::TexturesDelta) {
        unsafe {
            let command_buffer = self.transfer_queue.command_buffers[0];

            self.device
                .begin_command_buffer(
                    command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();

            for (id, delta) in &textures_delta.set {
                // We only care about the main font texture for now
                if id == &egui::TextureId::default() {
                    if let egui::ImageData::Font(_font_image) = &delta.image {
                        todo!("need to handle texture updates");
                    }
                }
            }

            self.device.end_command_buffer(command_buffer).unwrap();
            self.device
                .queue_submit(
                    self.transfer_queue.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[command_buffer])],
                    vk::Fence::null(),
                )
                .unwrap();
            self.device
                .queue_wait_idle(self.transfer_queue.queue)
                .unwrap();
        }
    }

    fn draw_compute(
        &mut self,
        command_buffer: vk::CommandBuffer,
        swapchain_image: vk::Image,
        swapchain_image_view: vk::ImageView,
        egui_image_view: vk::ImageView,
        clipped_primitives: &[egui::ClippedPrimitive],
        current_technique: &RenderTechnique,
    ) {
        let resources = match current_technique {
            RenderTechnique::UniformGridRayMarching => &self.uniform_grid_resources,
            RenderTechnique::SvoRayMarching => &self.svo_resources,
        };

        //Query pool
        unsafe {
            self.device.cmd_reset_query_pool(
                command_buffer,
                self.query_pools[self.current_frame],
                0,
                2,
            );

            self.device.cmd_write_timestamp2(
                command_buffer,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                self.query_pools[self.current_frame],
                0,
            );
        }

        let subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(1);

        unsafe {
            let barriers = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(self.compute_image)
                .subresource_range(subresource_range)];
            self.device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
        }

        unsafe {
            self.device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                resources.pipeline,
            );

            self.device.cmd_push_constants(
                command_buffer,
                resources.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                resources.pc.as_slice(),
            );

            self.device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                resources.pipeline_layout,
                0,
                &[resources.descriptor_sets[self.current_frame]],
                &[],
            );
            self.device.cmd_dispatch(
                command_buffer,
                self.surface_resolution.width.div_ceil(16),
                self.surface_resolution.height.div_ceil(16),
                1,
            );
        }

        unsafe {
            let barriers = [
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(self.compute_image)
                    .subresource_range(subresource_range),
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(swapchain_image)
                    .subresource_range(subresource_range),
            ];
            self.device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
        }

        unsafe {
            let color_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(swapchain_image_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                });

            self.device.cmd_begin_rendering(
                command_buffer,
                &vk::RenderingInfo::default()
                    .render_area(self.surface_resolution.into())
                    .layer_count(1)
                    .color_attachments(&[color_attachment]),
            );

            self.device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.draw_pipeline,
            );

            self.device.cmd_set_viewport(
                command_buffer,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: self.surface_resolution.width as f32,
                    height: self.surface_resolution.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );

            self.device
                .cmd_set_scissor(command_buffer, 0, &[self.surface_resolution.into()]);

            self.device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.draw_pipeline_layout,
                0,
                &[self.draw_descriptor_sets[self.current_frame]],
                &[],
            );
            self.device.cmd_draw(command_buffer, 3, 1, 0, 0);
            self.device.cmd_end_rendering(command_buffer);

            let color_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(egui_image_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);

            self.device.cmd_begin_rendering(
                command_buffer,
                &vk::RenderingInfo::default()
                    .render_area(self.surface_resolution.into())
                    .layer_count(1)
                    .color_attachments(&[color_attachment]),
            );
            self.egui
                .draw(
                    &self.device,
                    &mut self.allocator,
                    command_buffer,
                    [
                        self.surface_resolution.width as f32,
                        self.surface_resolution.height as f32,
                    ],
                    self.current_frame,
                    clipped_primitives,
                )
                .unwrap();
            self.device.cmd_end_rendering(command_buffer);
        }

        //Query pool
        unsafe {
            self.device.cmd_write_timestamp2(
                command_buffer,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                self.query_pools[self.current_frame],
                1,
            );
        }

        unsafe {
            let barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags2::NONE)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(swapchain_image)
                .subresource_range(subresource_range);
            self.device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&[barrier]),
            );
        }
    }

    pub fn render_compute(
        &mut self,
        clipped_primitives: &[egui::ClippedPrimitive],
        camera_pos: glam::Vec3,
        camera_forwards: glam::Vec3,
        ui: &Ui,
    ) -> Result<FrameTimings> {
        let frame_index = self.current_frame % self.image_available_semaphores.len();
        let look_at = camera_pos + camera_forwards;

        let view = glam::Mat4::look_at_rh(camera_pos, look_at, glam::Vec3::Y);
        let proj = glam::Mat4::perspective_rh(
            (45.0f32).to_radians(),
            self.surface_resolution.width as f32 / self.surface_resolution.height as f32,
            0.1,
            1000.0,
        );

        let ubo_data = CameraUbo {
            view: view.inverse(),
            proj: proj.inverse(),
        };

        let wait_start = Instant::now();
        unsafe {
            self.device.wait_semaphores(
                &vk::SemaphoreWaitInfo::default()
                    .semaphores(&[self.timeline_semaphore])
                    .values(&[self.frame_timeline_values[frame_index]]),
                u64::MAX,
            )?;
        }
        let gpu_wait_duration = wait_start.elapsed();

        //Update Camera Buffer
        {
            let arr = bytemuck::bytes_of(&ubo_data);
            self.camera_buffer
                .allocation
                .mapped_slice_mut()
                .context("camera buffer is not host visible!")?[..arr.len()]
                .copy_from_slice(arr);
        }

        //Update UI Buffer
        {
            let pitch = ui.sun_direction_pitch.to_radians();
            let yaw = ui.sun_direction_yaw.to_radians();
            let pitch_cos = pitch.to_radians().cos();

            let arr = unsafe {
                std::mem::transmute::<_, [u8; 28]>(UiBuffer {
                    sun_direction: Vec3::new(
                        yaw.cos() * pitch_cos,
                        pitch.sin(),
                        yaw.sin() * pitch_cos,
                    ),
                    max_march_steps: ui.ray_march_steps,
                    //Necessary because Rust bool is a single byte
                    shadows: if ui.shadows_enabled { 1 } else { 0 },
                    _pad: [0; 2],
                })
            };

            self.ui_buffer
                .allocation
                .mapped_slice_mut()
                .context("ui buffer is not host visible!")?[..arr.len()]
                .copy_from_slice(&arr);
        }

        let (image_index, _suboptimal) = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available_semaphores[frame_index],
                vk::Fence::null(),
            )?
        };

        let record_start = Instant::now();
        let command_buffer = self.graphics_queue.command_buffers[frame_index];
        unsafe {
            self.device
                .reset_command_buffer(command_buffer, vk::CommandBufferResetFlags::empty())
                .unwrap();
            self.device
                .begin_command_buffer(
                    command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
            self.draw_compute(
                command_buffer,
                self.images[image_index as usize],
                self.image_views[image_index as usize],
                self.egui_image_views[image_index as usize],
                clipped_primitives,
                &ui.current_technique,
            );

            self.device.end_command_buffer(command_buffer).unwrap();
        }
        let cpu_record_duration = record_start.elapsed();

        let wait_semaphores = [self.image_available_semaphores[frame_index]];
        let wait_stages = [vk::PipelineStageFlags::TOP_OF_PIPE];

        let signal_semaphores = [
            self.render_finished_semaphores[image_index as usize],
            self.timeline_semaphore,
        ];

        self.current_timeline_value += 1;
        let signal_value = self.current_timeline_value;
        let signal_values = [0, signal_value];

        let mut timeline_info =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_values);

        let binding = [command_buffer];
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&binding)
            .signal_semaphores(&signal_semaphores)
            .push_next(&mut timeline_info);

        unsafe {
            self.device
                .queue_submit(self.graphics_queue.queue, &[submit_info], vk::Fence::null())
                .unwrap();
        }

        let wait_sems = &[self.render_finished_semaphores[image_index as usize]];
        let binding = [self.swapchain];
        let indices = [image_index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(wait_sems)
            .swapchains(&binding)
            .image_indices(&indices);

        unsafe {
            match self
                .swapchain_loader
                .queue_present(self.graphics_queue.queue, &present_info)
            {
                Ok(_)
                | Err(vk::Result::SUBOPTIMAL_KHR)
                | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {}
                Err(e) => log::error!("Failed to present swapchain image: {e:?}"),
            }
        }

        let gpu_exec_ms = unsafe {
            let mut query_results = [0u64; 2];

            self.device.get_query_pool_results(
                self.query_pools[frame_index],
                0,
                &mut query_results,
                vk::QueryResultFlags::WAIT | vk::QueryResultFlags::TYPE_64,
            )?;

            let start_time = query_results[0];
            let end_time = query_results[1];
            let duration_ns = end_time.saturating_sub(start_time) as f32 * self.timestamp_period;
            duration_ns / 1_000_000.0
        };

        self.frame_timeline_values[frame_index] = signal_value;
        self.current_frame = (self.current_frame + 1) % self.image_available_semaphores.len();
        Ok(FrameTimings {
            gpu_exec_ms,
            gpu_wait_ms: gpu_wait_duration.as_secs_f32() * 1_000_f32,
            cpu_record_ms: cpu_record_duration.as_secs_f32() * 1_000_f32,
        })
    }

    fn create_compute_resources(
        device: &ash::Device,
        allocator: &mut Allocator,
        surface_resolution: vk::Extent2D,
    ) -> Result<(vk::Image, vk::ImageView, ManuallyDrop<Allocation>)> {
        let compute_target_image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(surface_resolution.into())
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };

        let requirements = unsafe { device.get_image_memory_requirements(compute_target_image) };

        let compute_target_allocation = allocator.allocate(&AllocationCreateDesc {
            name: "Compute Target Image",
            requirements,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;

        unsafe {
            device.bind_image_memory(
                compute_target_image,
                compute_target_allocation.memory(),
                compute_target_allocation.offset(),
            )?;
        }

        let compute_target_image_view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(compute_target_image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )?
        };
        Ok((
            compute_target_image,
            compute_target_image_view,
            ManuallyDrop::new(compute_target_allocation),
        ))
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        unsafe {
            self.device.device_wait_idle().unwrap();
        }

        self.surface_resolution.width = width;
        self.surface_resolution.height = height;

        //Compute
        unsafe {
            self.device
                .destroy_image_view(self.compute_image_view, None);
            self.device.destroy_image(self.compute_image, None);
            let allocation_to_free = ManuallyDrop::take(&mut self.compute_allocation);
            self.allocator.free(allocation_to_free)?;
        }
        let (compute_image, compute_image_view, compute_target_allocation) =
            Self::create_compute_resources(
                &self.device,
                &mut self.allocator,
                self.surface_resolution,
            )?;
        self.compute_image = compute_image;
        self.compute_image_view = compute_image_view;
        self.compute_allocation = compute_target_allocation;

        //Descriptor sets
        unsafe {
            self.uniform_grid_resources
                .resize(&self.device, self.compute_image_view);
            self.svo_resources
                .resize(&self.device, self.compute_image_view);

            for &descriptor_set in &self.draw_descriptor_sets {
                self.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .dst_set(descriptor_set)
                        .descriptor_count(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[vk::DescriptorImageInfo::default()
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image_view(self.compute_image_view)
                            .sampler(self.draw_sampler)])],
                    &[],
                );
            }
        }

        self.image_views
            .iter()
            .chain(self.egui_image_views.iter())
            .for_each(|image_view| unsafe {
                self.device.destroy_image_view(*image_view, None);
            });

        let (swapchain, images, image_views, egui_image_views) = Self::create_swapchain_resources(
            &self.device,
            self.surface,
            self.surface_resolution,
            self.surface_format,
            &self.swapchain_loader,
            self.images.len() as u32,
            self.swapchain,
        )?;
        self.swapchain = swapchain;
        self.images = images;
        self.image_views = image_views;
        self.egui_image_views = egui_image_views;

        self.current_frame = 0;
        Ok(())
    }

    pub fn create_buffer(
        allocator: &mut Allocator,
        device: &ash::Device,
        size: u64,
        usage: vk::BufferUsageFlags,
        name: Option<&str>,
    ) -> Result<BufferAllocation> {
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )
        }?;
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };

        let allocation = allocator
            .allocate(&AllocationCreateDesc {
                name: name.unwrap_or("Buffer Allocation"),
                requirements,
                location: MemoryLocation::CpuToGpu,
                linear: true, // Buffers are always linear
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .context(format!("failed to allocate for buffer {:?}", name))?;
        unsafe {
            device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())?;
        }

        Ok(BufferAllocation { buffer, allocation })
    }

    fn create_draw_pipeline(
        device: &ash::Device,
        layout: vk::DescriptorSetLayout,
        color_format: vk::Format,
    ) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[layout]),
                None,
            )?
        };

        let vertex_code = &include_bytes!("../../target/shaders/fullscreen.vert.spv")
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect::<Vec<_>>();
        let frag_code = &include_bytes!("../../target/shaders/texture.frag.spv")
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect::<Vec<_>>();

        let vertex_shader_module = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(vertex_code),
                None,
            )?
        };
        let frag_shader_module = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(frag_code),
                None,
            )?
        };

        let shader_stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vertex_shader_module)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_shader_module)
                .name(c"main"),
        ];

        // This pipeline has no vertex input because the vertex shader generates the data
        let vertex_input_state = vk::PipelineVertexInputStateCreateInfo::default();

        // Standard pipeline state for drawing a triangle
        let input_assembly_state = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterization_state = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let multisample_state = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default();
        let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let binding = [color_blend_attachment];
        let color_blend_state =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&binding);
        let dynamic_state = vk::PipelineDynamicStateCreateInfo::default()
            .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);

        let pipeline = unsafe {
            device
                .create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::GraphicsPipelineCreateInfo::default()
                        .stages(&shader_stages)
                        .vertex_input_state(&vertex_input_state)
                        .input_assembly_state(&input_assembly_state)
                        .viewport_state(&viewport_state)
                        .rasterization_state(&rasterization_state)
                        .multisample_state(&multisample_state)
                        .depth_stencil_state(&depth_stencil_state)
                        .color_blend_state(&color_blend_state)
                        .dynamic_state(&dynamic_state)
                        .layout(pipeline_layout)
                        .push_next(
                            &mut vk::PipelineRenderingCreateInfo::default()
                                .color_attachment_formats(&[color_format]),
                        )],
                    None,
                )
                .unwrap()[0]
        };

        unsafe {
            device.destroy_shader_module(vertex_shader_module, None);
            device.destroy_shader_module(frag_shader_module, None);
        }

        Ok((pipeline_layout, pipeline))
    }

    fn create_swapchain_resources(
        device: &ash::Device,
        surface: vk::SurfaceKHR,
        surface_resolution: vk::Extent2D,
        surface_format: vk::SurfaceFormatKHR,
        swapchain_loader: &khr::swapchain::Device,
        image_count: u32,
        old_swapchain: vk::SwapchainKHR,
    ) -> Result<(
        vk::SwapchainKHR,
        Vec<vk::Image>,
        Vec<vk::ImageView>,
        Vec<vk::ImageView>,
    )> {
        let swapchain = unsafe {
            swapchain_loader.create_swapchain(
                &vk::SwapchainCreateInfoKHR::default()
                    .surface(surface)
                    .min_image_count(image_count)
                    .image_color_space(surface_format.color_space)
                    .image_format(surface_format.format)
                    .image_extent(surface_resolution)
                    .image_usage(
                        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
                    )
                    .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
                    .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                    .present_mode(vk::PresentModeKHR::MAILBOX)
                    .clipped(true)
                    .flags(vk::SwapchainCreateFlagsKHR::MUTABLE_FORMAT)
                    .image_array_layers(1)
                    .old_swapchain(old_swapchain)
                    .push_next(
                        &mut vk::ImageFormatListCreateInfo::default()
                            .view_formats(&[vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM]), //Egui requires a different layout for the image_view
                    ),
                None,
            )?
        };

        unsafe {
            swapchain_loader.destroy_swapchain(old_swapchain, None);
        }

        let images = unsafe { swapchain_loader.get_swapchain_images(swapchain).unwrap() };

        let image_views = unsafe {
            images
                .iter()
                .map(|&image| {
                    device
                        .create_image_view(
                            &vk::ImageViewCreateInfo::default()
                                .image(image)
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(surface_format.format)
                                .subresource_range(
                                    vk::ImageSubresourceRange::default()
                                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                                        .level_count(1)
                                        .layer_count(1),
                                ),
                            None,
                        )
                        .unwrap()
                })
                .collect()
        };

        let egui_image_views = unsafe {
            images
                .iter()
                .map(|&image| {
                    device
                        .create_image_view(
                            &vk::ImageViewCreateInfo::default()
                                .image(image)
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(vk::Format::R8G8B8A8_UNORM)
                                .subresource_range(
                                    vk::ImageSubresourceRange::default()
                                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                                        .level_count(1)
                                        .layer_count(1),
                                ),
                            None,
                        )
                        .unwrap()
                })
                .collect()
        };

        Ok((swapchain, images, image_views, egui_image_views))
    }
}

#[derive(Debug)]
pub struct BufferAllocation {
    pub buffer: vk::Buffer,
    pub allocation: Allocation,
}

impl Default for BufferAllocation {
    fn default() -> Self {
        Self {
            buffer: vk::Buffer::null(),
            allocation: Allocation::default(),
        }
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            log::info!("Dropping vulkan resources");

            self.device.device_wait_idle().unwrap();

            //Resources
            ManuallyDrop::take(&mut self.world).destroy(&self.device, &mut self.allocator);
            ManuallyDrop::take(&mut self.egui).destroy(&self.device, &mut self.allocator);
            ManuallyDrop::take(&mut self.uniform_grid_resources)
                .destroy(&self.device, &mut self.allocator);
            ManuallyDrop::take(&mut self.svo_resources).destroy(&self.device, &mut self.allocator);

            self.device.destroy_semaphore(self.timeline_semaphore, None);
            self.image_available_semaphores
                .iter()
                .for_each(|&semaphore| {
                    self.device.destroy_semaphore(semaphore, None);
                });

            self.render_finished_semaphores
                .iter()
                .for_each(|&semaphore| {
                    self.device.destroy_semaphore(semaphore, None);
                });

            self.image_views
                .iter()
                .chain(self.egui_image_views.iter())
                .for_each(|image_view| {
                    self.device.destroy_image_view(*image_view, None);
                });

            self.swapchain_loader
                .destroy_swapchain(self.swapchain, None);

            self.device
                .destroy_descriptor_pool(self.draw_descriptor_pool, None);

            self.device.destroy_pipeline(self.draw_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.draw_pipeline_layout, None);

            ManuallyDrop::take(&mut self.graphics_queue).destroy(&self.device, &mut self.allocator);
            ManuallyDrop::take(&mut self.compute_queue).destroy(&self.device, &mut self.allocator);
            ManuallyDrop::take(&mut self.transfer_queue).destroy(&self.device, &mut self.allocator);

            let buffer = ManuallyDrop::take(&mut self.camera_buffer);
            self.allocator.free(buffer.allocation).unwrap();
            self.device.destroy_buffer(buffer.buffer, None);

            let buffer = ManuallyDrop::take(&mut self.ui_buffer);
            self.allocator.free(buffer.allocation).unwrap();
            self.device.destroy_buffer(buffer.buffer, None);

            //Compute
            {
                self.device.destroy_sampler(self.draw_sampler, None);
                self.device
                    .destroy_descriptor_set_layout(self.draw_descriptor_set_layout, None);

                self.device
                    .destroy_image_view(self.compute_image_view, None);
                self.device.destroy_image(self.compute_image, None);
                let allocation_to_free = ManuallyDrop::take(&mut self.compute_allocation);
                self.allocator.free(allocation_to_free).unwrap();
            }

            //QueryPools
            self.query_pools.iter().for_each(|&pool| {
                self.device.destroy_query_pool(pool, None);
            });

            ManuallyDrop::drop(&mut self.allocator);
            self.surface_loader.destroy_surface(self.surface, None);

            self.device.destroy_device(None);

            (self.destroy_call_backs)();
            self.instance.destroy_instance(None);
        }
    }
}

unsafe extern "system" fn vulkan_debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_types: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _p_user_data: *mut std::ffi::c_void,
) -> vk::Bool32 {
    unsafe {
        let data = *p_callback_data;
        let message_id_name = std::ffi::CStr::from_ptr(data.p_message_id_name);
        let message = std::ffi::CStr::from_ptr(data.p_message);

        let message = format!(
            "[{:?}]: {} | {}",
            message_types,
            message_id_name.to_string_lossy(),
            message.to_string_lossy()
        );
        log::log!(
            match message_severity {
                vk::DebugUtilsMessageSeverityFlagsEXT::INFO => log::Level::Info,
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR => log::Level::Error,
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING => log::Level::Warn,
                vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE => log::Level::Trace,
                _ => unreachable!(),
            },
            "{message}"
        )
    }
    vk::FALSE
}

#[cfg(test)]
mod tests {

    #[test]
    fn load_spv() {
        let shader_spv_bytes = include_bytes!("../../target/shaders/svo.comp.spv");

        println!("Length: {}", shader_spv_bytes.len());
        println!(
            "Pointer alignment: {}",
            shader_spv_bytes.as_ptr() as usize % 4
        );
        println!("Length mod 4: {}", shader_spv_bytes.len() % 4);

        let compute_code_aligned: &[u32] = bytemuck::cast_slice(shader_spv_bytes);
        dbg!(compute_code_aligned.len());
    }
}
