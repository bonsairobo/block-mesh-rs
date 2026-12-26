use crate::{
    bounds::{assert_in_bounds, strided_indices_in_bounds},
    IdentityVoxel, OrientedBlockFace, UnitQuadBuffer, UnorientedUnitQuad, Voxel, VoxelVisibility,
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
    let axis_strides = [x_stride, y_stride, z_stride];
    let kernel_strides = faces.map(|face| {
        let [n_axis, _, _] = face.permutation.axes();
        let stride = axis_strides[n_axis.index()];
        if face.n_sign > 0 {
            stride
        } else {
            0u32.wrapping_sub(stride)
        }
    });

    let mut z_index = voxels_shape.linearize(interior_min);
    assert!(
        strided_indices_in_bounds(
            z_index,
            [
                (interior_shape[0], x_stride),
                (interior_shape[1], y_stride),
                (interior_shape[2], z_stride),
            ],
            &kernel_strides,
            voxels.len(),
        ),
        "shape strides exceed voxel buffer bounds"
    );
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
                // SAFETY: `strided_indices_in_bounds` verified all visited indices and
                // `kernel_strides` neighbors stay within `0..voxels.len()`.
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

    #[test]
    fn visible_block_faces_handles_reversed_shape_and_empty_interior() {
        struct ReversedXShape([u32; 3]);
        impl Shape<3> for ReversedXShape {
            type Coord = u32;
            fn size(&self) -> u32 {
                self.0[0] * self.0[1] * self.0[2]
            }
            fn usize(&self) -> usize {
                self.size() as usize
            }
            fn as_array(&self) -> [u32; 3] {
                self.0
            }
            fn linearize(&self, [x, y, z]: [u32; 3]) -> u32 {
                let [sx, sy, _] = self.0;
                (sx - 1)
                    .wrapping_sub(x)
                    .wrapping_add(sx.wrapping_mul(y))
                    .wrapping_add(sx.wrapping_mul(sy).wrapping_mul(z))
            }
            fn delinearize(&self, i: u32) -> [u32; 3] {
                let [sx, sy, _] = self.0;
                let z = i / (sx * sy);
                let rem = i % (sx * sy);
                let y = rem / sx;
                let x = (sx - 1) - (rem % sx);
                [x, y, z]
            }
        }

        type Shape6 = ConstShape3u32<6, 6, 6>;
        let rev = ReversedXShape([6, 6, 6]);
        let mut ref_voxels = [EMPTY; Shape6::SIZE as usize];
        let mut rev_voxels = [EMPTY; Shape6::SIZE as usize];
        for z in 2..=3 {
            for y in 2..=3 {
                for x in 2..=3 {
                    ref_voxels[<Shape6 as ConstShape<3>>::linearize([x, y, z]) as usize] =
                        BoolVoxel(true);
                    rev_voxels[rev.linearize([x, y, z]) as usize] = BoolVoxel(true);
                }
            }
        }

        let faces = &RIGHT_HANDED_Y_UP_CONFIG.faces;
        let mut ref_buf = UnitQuadBuffer::new();
        let mut rev_buf = UnitQuadBuffer::new();
        visible_block_faces(&ref_voxels, &Shape6 {}, [0; 3], [5; 3], faces, &mut ref_buf);
        visible_block_faces(&rev_voxels, &rev, [0; 3], [5; 3], faces, &mut rev_buf);
        assert_eq!(rev_buf.groups, ref_buf.groups);
        assert_eq!(rev_buf.num_quads(), 24);

        rev_buf.reset();
        visible_block_faces(&rev_voxels, &rev, [1; 3], [2; 3], faces, &mut rev_buf);
        assert_eq!(rev_buf.num_quads(), 0);
    }
}
