//! Based on [*Efficient Sparse Voxel Octrees* - Laine & Karras](https://research.nvidia.com/sites/default/files/pubs/2010-02_Efficient-Sparse-Voxel/laine2010i3d_paper.pdf)
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub struct SvoNode {
    pub child_ptr: u32,
    pub child_mask: u8,
    pub leaf_mask: u8,
    _pad: [u8; 2],
}

#[derive(Debug)]
pub struct Svo {
    pub nodes: Vec<SvoNode>,
    pub leaves_indices: Vec<u32>,
    pub attachments: Vec<Attachment>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Attachment {
    palette_index: u32,
}

#[derive(Debug, Default, Clone, Copy)]
struct TopologyNode {
    valid_mask: u8,
    leaf_mask: u8,
    children: [Option<ChildType>; 8],
    total_non_leaves: u32,
    total_leaves: u32,
}

#[derive(Debug, Clone, Copy)]
enum ChildType {
    Node(u32),
    Leaf(u8),
}

pub struct SvoBuilder {
    source_voxels: Vec<u8>,
    source_dim_x: u32,
    source_dim_y: u32,
    source_dim_z: u32,
    topology: Vec<TopologyNode>,
}

impl SvoBuilder {
    fn check_if_homogeneous(&self, min_corner: (u32, u32, u32), size: u32) -> Option<u8> {
        let first_voxel_id = self.voxel_at(min_corner.0, min_corner.1, min_corner.2);

        for z in min_corner.2..(min_corner.2 + size) {
            for y in min_corner.1..(min_corner.1 + size) {
                for x in min_corner.0..(min_corner.0 + size) {
                    if self.voxel_at(x, y, z) != first_voxel_id {
                        return None;
                    }
                }
            }
        }

        Some(first_voxel_id)
    }

    fn voxel_at(&self, x: u32, y: u32, z: u32) -> u8 {
        if x >= self.source_dim_x || y >= self.source_dim_y || z >= self.source_dim_z {
            return 0;
        }
        let index = (z * self.source_dim_y * self.source_dim_x) + (y * self.source_dim_x) + x;
        self.source_voxels[index as usize]
    }

    pub fn build(source_voxels: Vec<u8>, dims: (u32, u32, u32)) -> Svo {
        let max_dim = dims.0.max(dims.1).max(dims.2).next_power_of_two();
        let mut builder = Self {
            source_voxels,
            source_dim_x: dims.0,
            source_dim_y: dims.1,
            source_dim_z: dims.2,
            topology: Vec::new(),
        };

        let root_topo_idx = builder.build_topology_node((0, 0, 0), max_dim);

        let root_topology = &builder.topology[root_topo_idx as usize];
        let mut nodes = Vec::with_capacity(root_topology.total_non_leaves as usize);
        let mut leaves_indices = Vec::with_capacity(nodes.capacity());
        let mut attachments = Vec::with_capacity(root_topology.total_leaves as usize);

        nodes.push(SvoNode::default());
        leaves_indices.push(0);
        builder.write_layout_node(
            root_topo_idx as usize,
            0,
            &mut nodes,
            &mut leaves_indices,
            &mut attachments,
        );

        Svo {
            nodes,
            attachments,
            leaves_indices,
        }
    }

    fn build_topology_node(&mut self, min_corner: (u32, u32, u32), size: u32) -> u32 {
        if let Some(voxel_id) = self.check_if_homogeneous(min_corner, size) {
            let topo_idx = self.topology.len() as u32;
            self.topology.push(TopologyNode {
                valid_mask: 0,
                leaf_mask: 0,
                children: [None; 8],
                total_non_leaves: 0,
                total_leaves: if voxel_id == 0 { 0 } else { 1 },
            });
            self.topology[topo_idx as usize].children[0] = Some(ChildType::Leaf(voxel_id));
            return topo_idx;
        }

        debug_assert_ne!(size, 1);

        let current_node_idx = self.topology.len();
        self.topology.push(TopologyNode::default());

        let half_size = size / 2;
        let mut total_child_non_leaves = 0;
        let mut total_child_leaves = 0;
        let mut valid_mask = 0u8;
        let mut leaf_mask = 0u8;

        for i in 0..8 {
            let child_min_corner = (
                min_corner.0 + (if (i & 1) != 0 { half_size } else { 0 }),
                min_corner.1 + (if (i & 2) != 0 { half_size } else { 0 }),
                min_corner.2 + (if (i & 4) != 0 { half_size } else { 0 }),
            );

            let child_topo_idx = self.build_topology_node(child_min_corner, half_size);
            let child_topo = &self.topology[child_topo_idx as usize];

            if child_topo.total_leaves > 0 || child_topo.total_non_leaves > 0 {
                valid_mask |= 1 << i;
                total_child_leaves += child_topo.total_leaves;
                total_child_non_leaves += child_topo.total_non_leaves;

                if child_topo.total_non_leaves == 0 {
                    leaf_mask |= 1 << i;
                    self.topology[current_node_idx].children[i] = child_topo.children[0];
                } else {
                    self.topology[current_node_idx].children[i] =
                        Some(ChildType::Node(child_topo_idx));
                }
            }
        }

        self.topology[current_node_idx].valid_mask = valid_mask;
        self.topology[current_node_idx].leaf_mask = leaf_mask;
        self.topology[current_node_idx].total_leaves = total_child_leaves;
        self.topology[current_node_idx].total_non_leaves = total_child_non_leaves + 1;

        current_node_idx as u32
    }

    fn write_layout_node(
        &self,
        topo_idx: usize,
        node_write_idx: usize,
        nodes: &mut Vec<SvoNode>,
        leaves_indices: &mut Vec<u32>,
        attachments: &mut Vec<Attachment>,
    ) {
        let topology_node = &self.topology[topo_idx];
        let child_ptr = u32::try_from(nodes.len() - node_write_idx).unwrap();
        let leaf_offset = attachments.len() as u32;

        leaves_indices[node_write_idx] = leaf_offset;
        nodes[node_write_idx] = SvoNode {
            child_ptr,
            child_mask: topology_node.valid_mask,
            leaf_mask: topology_node.leaf_mask,
            _pad: [0, 0],
        };

        let mut children = vec![];
        for i in 0..8 {
            match topology_node.children[i] {
                Some(ChildType::Leaf(palette_index)) => {
                    if palette_index != 0 {
                        attachments.push(Attachment {
                            palette_index: palette_index.into(),
                        });
                    }
                }
                Some(ChildType::Node(child_topo_idx)) => {
                    let child_write_idx = nodes.len();
                    nodes.push(SvoNode::default());
                    leaves_indices.push(0);
                    children.push((child_topo_idx, child_write_idx));
                }
                None => {}
            }
        }

        for (child_topo_idx, child_write_idx) in children {
            self.write_layout_node(
                child_topo_idx as usize,
                child_write_idx,
                nodes,
                leaves_indices,
                attachments,
            );
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    const fn size() {
        const {
            assert!(size_of::<SvoNode>() == 8);
        }
    }

    #[test]
    fn create_svo() {
        let svo = SvoBuilder::build(
            vec![1, 0, 3, 4, 5, 6, 0, 0, 1, 1, 0, 3, 4, 5, 6, 0, 0, 1],
            (3, 3, 2),
        );
        dbg!(svo);
    }
}
