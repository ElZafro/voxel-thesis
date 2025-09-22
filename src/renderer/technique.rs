pub mod uniform_grid {
    use bytemuck::{Pod, Zeroable};

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct PushConstant {
        pub ui_buffer: u64,
        pub camera_buffer: u64,
        pub world_size: glam::IVec3,
        pub _pad: [u8; 4],
    }
}

pub mod svo {
    #[repr(C, packed)]
    #[derive(Debug, Clone, Copy)]
    pub struct PushConstant {
        pub node_buffer: u64,
        pub attachment_buffer: u64,
        pub leaves_indices_buffer: u64,
        pub ui_buffer: u64,
        pub camera_buffer: u64,
        pub _pad: [u8; 8],
        pub world_size: glam::Vec3,
    }
}
