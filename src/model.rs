use color_eyre::{
    Result,
    eyre::{ContextCompat, eyre},
};
use dot_vox::{DotVoxData, Model, Rotation, SceneNode};
use glam::IVec3;

pub fn iterate_vox_tree(
    vox_tree: &DotVoxData,
    mut fun: impl FnMut(&Model, &IVec3, &Rotation),
) -> Result<()> {
    if let Some(SceneNode::Transform { child, .. }) = vox_tree.scenes.first() {
        iterate_vox_tree_inner(
            vox_tree,
            *child as usize,
            IVec3::ZERO,
            Rotation::IDENTITY,
            &mut fun,
        )
    } else {
        Err(eyre!(
            "root node for Magica Voxel DAG must be Transform node!"
        ))
    }
}

pub fn calculate_model_bounds(
    vox_data: &dot_vox::DotVoxData,
) -> color_eyre::Result<(glam::IVec3, glam::IVec3)> {
    let mut min_pos = glam::IVec3::new(i32::MAX, i32::MAX, i32::MAX);
    let mut max_pos = glam::IVec3::new(i32::MIN, i32::MIN, i32::MIN);

    iterate_vox_tree(vox_data, |model, position, rotation| {
        let model_size = glam::Mat3::from_cols_array_2d(&rotation.to_cols_array_2d())
            * glam::Vec3::new(
                model.size.x as f32,
                model.size.y as f32,
                model.size.z as f32,
            );

        let position = glam::vec3(position.x as f32, position.y as f32, position.z as f32);
        let corner_position = position - (model_size / 2.0);

        let rotation_matrix = glam::Mat3::from_cols_array_2d(&rotation.to_cols_array_2d());
        for voxel in &model.voxels {
            let local_voxel_pos = glam::Vec3::new(voxel.x as f32, voxel.y as f32, voxel.z as f32);
            let rotated_pos = rotation_matrix * local_voxel_pos;

            let world_pos = glam::IVec3::new(
                (rotated_pos.x + corner_position.x).ceil() as i32,
                (rotated_pos.z + corner_position.z).ceil() as i32,
                -(rotated_pos.y + corner_position.y).ceil() as i32,
            );

            min_pos = min_pos.min(world_pos);
            max_pos = max_pos.max(world_pos);
        }
    })?;

    Ok((min_pos, max_pos))
}

fn iterate_vox_tree_inner(
    vox_tree: &DotVoxData,
    current_node: usize,
    translation: IVec3,
    rotation: Rotation,
    fun: &mut impl FnMut(&Model, &IVec3, &Rotation),
) -> Result<()> {
    match vox_tree.scenes.get(current_node) {
        Some(SceneNode::Transform { frames, child, .. }) => {
            let translation = frames
                .first()
                .and_then(|x| x.attributes.get("_t"))
                .map(|x| {
                    let mut delta = x.splitn(3, " ").map(|x| {
                        x.parse::<i32>()
                            .expect("translation delta in vox model is not an integer!")
                    });
                    translation
                        + IVec3::new(
                            delta.next().unwrap(),
                            delta.next().unwrap(),
                            delta.next().unwrap(),
                        )
                })
                .unwrap_or(translation);

            let rotation = frames
                .first()
                .and_then(|x| x.attributes.get("_r"))
                .and_then(|x| x.parse().ok())
                .map(|byte| Rotation::from_byte(byte) * rotation)
                .unwrap_or(rotation);
            iterate_vox_tree_inner(vox_tree, *child as usize, translation, rotation, fun)
        }
        Some(SceneNode::Group { children, .. }) => {
            for child in children {
                iterate_vox_tree_inner(vox_tree, *child as usize, translation, rotation, fun)?;
            }
            Ok(())
        }
        Some(SceneNode::Shape { models, .. }) => {
            for model in models {
                fun(
                    vox_tree
                        .models
                        .get(model.model_id as usize)
                        .context("model id does not correspond to any model!")?,
                    &translation,
                    &rotation,
                )
            }
            Ok(())
        }
        None => Err(color_eyre::eyre::eyre!(
            "reference node not included in scenes list!"
        )),
    }
}
