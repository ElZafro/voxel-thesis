//! Color space issue solved based on: <https://github.com/hakolao/egui_winit_vulkano.git>
use ash::vk;
use color_eyre::Result;
use gpu_allocator::{
    MemoryLocation,
    vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator},
};

use crate::renderer::{BufferAllocation, Renderer, RendererResource};

pub struct EguiRenderer {
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,

    font_image_view: vk::ImageView,
    font_image: vk::Image,
    font_image_allocation: Allocation,
    font_sampler: vk::Sampler,

    // We need each resource per frame in flight
    descriptor_sets: Vec<vk::DescriptorSet>,
    vertex_buffers: Vec<BufferAllocation>,
    index_buffers: Vec<BufferAllocation>,
}

impl RendererResource for EguiRenderer {
    fn destroy(self, device: &ash::Device, allocator: &mut Allocator) {
        log::info!("Dropping EguiRenderer");
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            device.destroy_image_view(self.font_image_view, None);
            device.destroy_sampler(self.font_sampler, None);
            device.destroy_image(self.font_image, None);
            allocator.free(self.font_image_allocation).unwrap();
            self.vertex_buffers.into_iter().for_each(|buf| {
                allocator.free(buf.allocation).unwrap();
                device.destroy_buffer(buf.buffer, None);
            });
            self.index_buffers.into_iter().for_each(|buf| {
                allocator.free(buf.allocation).unwrap();
                device.destroy_buffer(buf.buffer, None);
            });
        }
    }
}

impl EguiRenderer {
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        frames_in_flight: u32,
    ) -> Result<Self> {
        let descriptor_set_layout = unsafe {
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

        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(frames_in_flight)
                    .pool_sizes(&[vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(frames_in_flight)]),
                None,
            )?
        };

        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[descriptor_set_layout])
                    .push_constant_ranges(&[vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::VERTEX)
                        .size(std::mem::size_of::<[f32; 2]>() as u32)]),
                None,
            )?
        };

        let pipeline = Self::create_pipeline(device, pipeline_layout)?;

        let layouts = vec![descriptor_set_layout; frames_in_flight as usize];
        let descriptor_sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&layouts),
            )?
        };

        let (vertex_buffers, index_buffers) = (0..frames_in_flight)
            .map(|_| {
                Ok((
                    Renderer::create_buffer(
                        allocator,
                        device,
                        1024 * 4,
                        vk::BufferUsageFlags::VERTEX_BUFFER,
                        Some("Egui Vertex Buffer"),
                    )?,
                    Renderer::create_buffer(
                        allocator,
                        device,
                        1024 * 4,
                        vk::BufferUsageFlags::INDEX_BUFFER,
                        Some("Egui Index Buffer"),
                    )?,
                ))
            })
            .collect::<Result<(Vec<_>, Vec<_>)>>()?;

        let font_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };

        Ok(Self {
            pipeline,
            pipeline_layout,
            descriptor_set_layout,
            descriptor_pool,
            descriptor_sets,
            font_image: vk::Image::null(),
            font_image_view: vk::ImageView::null(), // Will be created when the font texture is ready
            font_image_allocation: Allocation::default(),
            font_sampler,
            vertex_buffers,
            index_buffers,
        })
    }

    /// Uploads font data from egui to the GPU.
    /// It should only be called once at startup.
    #[must_use = "The staging buffer needs to be freed"]
    pub fn upload_font_texture(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        command_buffer: vk::CommandBuffer,
        font_data: &egui::FontImage,
    ) -> Result<BufferAllocation> {
        let image_size = vk::Extent3D {
            width: font_data.width() as u32,
            height: font_data.height() as u32,
            depth: 1,
        };

        let image_create_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_SRGB)
            .extent(image_size)
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let font_image = unsafe { device.create_image(&image_create_info, None)? };
        let requirements = unsafe { device.get_image_memory_requirements(font_image) };
        let font_image_allocation = allocator.allocate(&AllocationCreateDesc {
            name: "Egui Font Texture",
            requirements,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        unsafe {
            device.bind_image_memory(
                font_image,
                font_image_allocation.memory(),
                font_image_allocation.offset(),
            )?
        };

        let font_image_view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(font_image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_SRGB)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )?
        };

        for &set in &self.descriptor_sets {
            unsafe {
                device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[vk::DescriptorImageInfo::default()
                            .sampler(self.font_sampler)
                            .image_view(font_image_view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)])],
                    &[],
                );
            }
        }

        let pixels: Vec<u8> = font_data
            .srgba_pixels(None)
            .flat_map(|color| color.to_array())
            .collect();
        let mut staging_buffer = Renderer::create_buffer(
            allocator,
            device,
            pixels.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            Some("Staging Buffer"),
        )?;
        staging_buffer
            .allocation
            .mapped_slice_mut()
            .unwrap()
            .copy_from_slice(&pixels);

        unsafe {
            let barrier_to_transfer = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(font_image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                );
            device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&[barrier_to_transfer]),
            );

            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(image_size);
            device.cmd_copy_buffer_to_image(
                command_buffer,
                staging_buffer.buffer,
                font_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );

            let barrier_to_read = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(font_image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                );
            device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&[barrier_to_read]),
            );
        }

        self.font_image = font_image;
        self.font_image_allocation = font_image_allocation;
        self.font_image_view = font_image_view;

        Ok(staging_buffer)
    }

    pub fn draw(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        command_buffer: vk::CommandBuffer,
        screen_size: [f32; 2],
        frame_index: usize,
        clipped_primitives: &[egui::ClippedPrimitive],
    ) -> Result<()> {
        let vertex_bytes = &clipped_primitives
            .iter()
            .filter_map(|p| match &p.primitive {
                egui::epaint::Primitive::Mesh(m) => Some(m.vertices.as_slice()),
                _ => None,
            })
            .flat_map(bytemuck::cast_slice)
            .copied()
            .collect::<Vec<u8>>();

        let index_bytes = &clipped_primitives
            .iter()
            .filter_map(|p| match &p.primitive {
                egui::epaint::Primitive::Mesh(m) => Some(m.indices.as_slice()),
                _ => None,
            })
            .flat_map(bytemuck::cast_slice)
            .copied()
            .collect::<Vec<u8>>();

        if vertex_bytes.len() as u64 > self.vertex_buffers[frame_index].allocation.size() {
            let old_buffer = std::mem::take(&mut self.vertex_buffers[frame_index]);

            unsafe {
                allocator.free(old_buffer.allocation)?;
                device.destroy_buffer(old_buffer.buffer, None);
            }

            let new_size = (vertex_bytes.len() as f32 * 1.5) as u64;
            self.vertex_buffers[frame_index] = Renderer::create_buffer(
                allocator,
                device,
                new_size,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                Some("Egui Vertex Buffer"),
            )?;
        }

        if index_bytes.len() as u64 > self.index_buffers[frame_index].allocation.size() {
            let old_buffer = std::mem::replace(
                &mut self.index_buffers[frame_index],
                BufferAllocation {
                    buffer: vk::Buffer::null(),
                    allocation: Allocation::default(),
                },
            );
            unsafe {
                allocator.free(old_buffer.allocation)?;
                device.destroy_buffer(old_buffer.buffer, None);
            }

            let new_size = (index_bytes.len() as f32 * 1.5) as u64;
            self.index_buffers[frame_index] = Renderer::create_buffer(
                allocator,
                device,
                new_size,
                vk::BufferUsageFlags::INDEX_BUFFER,
                Some("Egui Index Buffer"),
            )?;
        }

        self.vertex_buffers[frame_index]
            .allocation
            .mapped_slice_mut()
            .unwrap()[..vertex_bytes.len()]
            .copy_from_slice(vertex_bytes);
        self.index_buffers[frame_index]
            .allocation
            .mapped_slice_mut()
            .unwrap()[..index_bytes.len()]
            .copy_from_slice(index_bytes);

        let vertex_buffer = &self.vertex_buffers[frame_index];
        let index_buffer = &self.index_buffers[frame_index];

        unsafe {
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline,
            );
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[self.descriptor_sets[frame_index]],
                &[],
            );
            device.cmd_bind_vertex_buffers(command_buffer, 0, &[vertex_buffer.buffer], &[0]);
            device.cmd_bind_index_buffer(
                command_buffer,
                index_buffer.buffer,
                0,
                vk::IndexType::UINT32,
            );

            let push_constants = bytemuck::bytes_of(&screen_size);
            device.cmd_push_constants(
                command_buffer,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                push_constants,
            );
        }

        clipped_primitives
            .iter()
            .filter_map(|primitive| match &primitive.primitive {
                egui::epaint::Primitive::Mesh(mesh) => Some((mesh, primitive.clip_rect)),
                _ => None,
            })
            .scan(
                (0i32, 0u32),
                |(vertex_offset, index_offset), (mesh, clip_rect)| {
                    let current_vertex_offset = *vertex_offset;
                    let current_index_offset = *index_offset;

                    *vertex_offset += mesh.vertices.len() as i32;
                    *index_offset += mesh.indices.len() as u32;

                    Some((mesh, clip_rect, current_vertex_offset, current_index_offset))
                },
            )
            .for_each(|(mesh, clip_rect, vertex_offset, index_offset)| unsafe {
                device.cmd_set_scissor(
                    command_buffer,
                    0,
                    &[vk::Rect2D::default()
                        .offset(
                            vk::Offset2D::default()
                                .x(clip_rect.min.x as i32)
                                .y(clip_rect.min.y as i32),
                        )
                        .extent(
                            vk::Extent2D::default()
                                .width(clip_rect.width() as u32)
                                .height(clip_rect.height() as u32),
                        )],
                );

                device.cmd_draw_indexed(
                    command_buffer,
                    mesh.indices.len() as u32,
                    1,
                    index_offset,
                    vertex_offset,
                    0,
                );
            });
        Ok(())
    }

    fn create_pipeline(
        device: &ash::Device,
        pipeline_layout: vk::PipelineLayout,
    ) -> Result<vk::Pipeline> {
        let vertex_code = &include_bytes!("../target/shaders/egui.vert.spv")
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect::<Vec<_>>();
        let frag_code = &include_bytes!("../target/shaders/egui.frag.spv")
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

        let vertex_binding = vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<egui::epaint::Vertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX);

        let vertex_attribs = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(0), // pos
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(8), // uv
            vk::VertexInputAttributeDescription::default()
                .location(2)
                .binding(0)
                .format(vk::Format::R8G8B8A8_UNORM)
                .offset(16), // color
        ];
        let binding = [vertex_binding];
        let vertex_input_state = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&vertex_attribs);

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

        let color_blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_DST_ALPHA)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let color_blend_state =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_attachments);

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
                        .color_blend_state(&color_blend_state)
                        .dynamic_state(&dynamic_state)
                        .layout(pipeline_layout)
                        .push_next(
                            &mut vk::PipelineRenderingCreateInfo::default()
                                .color_attachment_formats(&[vk::Format::R8G8B8A8_UNORM]),
                        )],
                    None,
                )
                .unwrap()[0]
        };

        unsafe {
            device.destroy_shader_module(vertex_shader_module, None);
            device.destroy_shader_module(frag_shader_module, None);
        }
        Ok(pipeline)
    }
}
