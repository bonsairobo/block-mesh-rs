use crate::{
    bounds::assert_in_bounds, IdentityVoxel, OrientedBlockFace, UnitQuadBuffer, UnorientedUnitQuad, Voxel, VoxelVisibility,
};

use ilattice::glam::UVec3;
use ilattice::prelude::Extent;
use ndshape::Shape;


/// A fast and simple meshing algorithm that produces a single quad for every visible face of a block.
///
/// This is faster than [`greedy_quads`](crate::greedy_quads) but it produces many more quads.
pub fn visible_block_faces<T, S>(
    voxels: &[T],
    voxels_shape: &S,
    min: [u32; 3],
    max: [u32; 3],
    faces: &[OrientedBlockFace; 6],
    output: &mut UnitQuadBuffer,
) where
    T: Voxel,
    S: Shape<3, Coord = u32>,
{
    visible_block_faces_with_voxel_view::<_, IdentityVoxel<T>, _>(
        voxels,
        voxels_shape,
        min,
        max,
        faces,
        output,
    )
}

/// Same as [`visible_block_faces`](visible_block_faces),
/// with the additional ability to interpret the array as some other type.
/// Use this if you want to mesh the same array multiple times
/// with different sets of voxels being visible.
pub fn visible_block_faces_with_voxel_view<'a, T, V, S>(
    voxels: &'a [T],
    voxels_shape: &S,
    min: [u32; 3],
    max: [u32; 3],
    faces: &[OrientedBlockFace; 6],
    output: &mut UnitQuadBuffer,
) where
    V: Voxel + From<&'a T>,
    S: Shape<3, Coord = u32>,
{
    assert_in_bounds(voxels, voxels_shape, min, max);

    let min = UVec3::from(min).as_ivec3();
    let max = UVec3::from(max).as_ivec3();
    let extent = Extent::from_min_and_max(min, max);
    let interior = extent.padded(-1); // Avoid accessing out of bounds with a 3x3x3 kernel.
    if interior.shape.x <= 0 || interior.shape.y <= 0 || interior.shape.z <= 0 {
        return;
    }
    let interior_min = interior.minimum.as_uvec3().to_array();
    let interior_shape = interior.shape.as_uvec3().to_array();

    let origin = voxels_shape.linearize([0, 0, 0]);
    let x_stride = voxels_shape.linearize([1, 0, 0]).wrapping_sub(origin);
    let y_stride = voxels_shape.linearize([0, 1, 0]).wrapping_sub(origin);
    let z_stride = voxels_shape.linearize([0, 0, 1]).wrapping_sub(origin);
    let kernel_strides = faces.map(|face| {
        voxels_shape
            .linearize(face.signed_normal().as_uvec3().to_array())
            .wrapping_sub(origin)
    });

    let mut z_index = voxels_shape.linearize(interior_min);
    let x_start = interior_min[0];
    let y_start = interior_min[1];
    let z_start = interior_min[2];

    for dz in 0..interior_shape[2] {
        let z = z_start + dz;
        let mut y_index = z_index;
        for dy in 0..interior_shape[1] {
            let y = y_start + dy;
            let mut p_index = y_index;
            for dx in 0..interior_shape[0] {
                let p_voxel = V::from(unsafe { voxels.get_unchecked(p_index as usize) });
                let p_vis = p_voxel.get_visibility();

                if p_vis != VoxelVisibility::Empty {
                    let p_array = [x_start + dx, y, z];
                    let p_is_opaque = p_vis == VoxelVisibility::Opaque;

                    for (face_index, face_stride) in kernel_strides.into_iter().enumerate() {
                        let neighbor_index = p_index.wrapping_add(face_stride);
                        let neighbor_voxel =
                            V::from(unsafe { voxels.get_unchecked(neighbor_index as usize) });

                        // TODO: If the face lies between two transparent voxels, we choose not to mesh it. We might need to extend the
                        // IsOpaque trait with different levels of transparency to support this.
                        let face_needs_mesh = match neighbor_voxel.get_visibility() {
                            VoxelVisibility::Empty => true,
                            VoxelVisibility::Translucent => p_is_opaque,
                            VoxelVisibility::Opaque => false,
                        };

                        if face_needs_mesh {
                            output.groups[face_index].push(UnorientedUnitQuad { minimum: p_array });
                        }
                    }
                }

                p_index = p_index.wrapping_add(x_stride);
            }
            y_index = y_index.wrapping_add(y_stride);
        }
        z_index = z_index.wrapping_add(z_stride);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RIGHT_HANDED_Y_UP_CONFIG;
    use ndshape::{ConstShape, ConstShape3u32};

    #[test]
    #[should_panic]
    fn panics_with_max_out_of_bounds_access() {
        let samples = [EMPTY; SampleShape::SIZE as usize];
        let mut buffer = UnitQuadBuffer::new();
        visible_block_faces(
            &samples,
            &SampleShape {},
            [0; 3],
            [34, 33, 33],
            &RIGHT_HANDED_Y_UP_CONFIG.faces,
            &mut buffer,
        );
    }

    #[test]
    #[should_panic]
    fn panics_with_min_out_of_bounds_access() {
        let samples = [EMPTY; SampleShape::SIZE as usize];
        let mut buffer = UnitQuadBuffer::new();
        visible_block_faces(
            &samples,
            &SampleShape {},
            [0, 34, 0],
            [33; 3],
            &RIGHT_HANDED_Y_UP_CONFIG.faces,
            &mut buffer,
        );
    }

    type SampleShape = ConstShape3u32<34, 34, 34>;

    /// Basic voxel type with one byte of texture layers
    #[derive(Default, Clone, Copy, Eq, PartialEq)]
    struct BoolVoxel(bool);

    const EMPTY: BoolVoxel = BoolVoxel(false);

    impl Voxel for BoolVoxel {
        fn get_visibility(&self) -> VoxelVisibility {
            if *self == EMPTY {
                VoxelVisibility::Empty
            } else {
                VoxelVisibility::Opaque
            }
        }
    }

}
