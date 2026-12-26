mod merge_strategy;

pub use merge_strategy::*;

use crate::{
    bounds::{assert_in_bounds, strided_indices_in_bounds},
    OrientedBlockFace, QuadBuffer, UnorientedQuad, Voxel, VoxelVisibility,
};

use ilattice::glam::UVec3;
use ilattice::prelude::Extent;
use ndshape::Shape;

pub trait MergeVoxel: Voxel {
    type MergeValue: Eq;
    type MergeValueFacingNeighbour: Eq;

    /// The value used to determine if this voxel can join a given quad in the mesh. This value will be constant for all voxels
    /// in the same quad. Often this is some material identifier so that the same texture can be used for a full quad.
    fn merge_value(&self) -> Self::MergeValue;

    fn merge_value_facing_neighbour(&self) -> Self::MergeValueFacingNeighbour;
}

/// Contains the output from the [`greedy_quads`] algorithm. The quads can be used to generate a mesh. See the methods on
/// [`OrientedBlockFace`] and [`UnorientedQuad`] for details.
///
/// This buffer can be reused between multiple calls of [`greedy_quads`] in order to avoid reallocations.
pub struct GreedyQuadsBuffer {
    pub quads: QuadBuffer,

    // A single array is used for the visited mask because it allows us to index by the same strides as the voxels array. It
    // also only requires a single allocation.
    visited: Vec<bool>,
    visited_dirty: bool,
}

impl GreedyQuadsBuffer {
    pub fn new(size: usize) -> Self {
        Self {
            quads: QuadBuffer::new(),
            visited: vec![false; size],
            visited_dirty: false,
        }
    }

    pub fn reset(&mut self, size: usize) {
        self.quads.reset();

        if size != self.visited.len() {
            self.visited = vec![false; size];
            self.visited_dirty = false;
        }
    }
}

/// The "Greedy Meshing" algorithm described by Mikola Lysenko in the [0fps
/// article](https://0fps.net/2012/06/30/meshing-in-a-minecraft-game/).
///
/// All visible faces of voxels on the interior of `[min, max]` will be part of some [`UnorientedQuad`] returned via the
/// `output` buffer. A 3x3x3 kernel will be applied to each point on the interior, hence the extra padding required on the
/// boundary. `voxels` only needs to contain the set of points in `[min, max]`.
///
/// All quads created will have the same "merge value" as defined by the [`MergeVoxel`] trait. The quads can be post-processed
/// into meshes as the user sees fit.
pub fn greedy_quads<T, S>(
    voxels: &[T],
    voxels_shape: &S,
    min: [u32; 3],
    max: [u32; 3],
    faces: &[OrientedBlockFace; 6],
    output: &mut GreedyQuadsBuffer,
) where
    T: MergeVoxel,
    S: Shape<3, Coord = u32>,
{
    greedy_quads_with_merge_strategy::<_, _, VoxelMerger<T>>(
        voxels,
        voxels_shape,
        min,
        max,
        faces,
        output,
    )
}

/// Run the greedy meshing algorithm with a custom quad merging strategy using the [`MergeStrategy`] trait.
pub fn greedy_quads_with_merge_strategy<T, S, Merger>(
    voxels: &[T],
    voxels_shape: &S,
    min: [u32; 3],
    max: [u32; 3],
    faces: &[OrientedBlockFace; 6],
    output: &mut GreedyQuadsBuffer,
) where
    T: Voxel,
    S: Shape<3, Coord = u32>,
    Merger: MergeStrategy<Voxel = T>,
{
    assert_in_bounds(voxels, voxels_shape, min, max);

    let min = UVec3::from(min).as_ivec3();
    let max = UVec3::from(max).as_ivec3();
    let extent = Extent::from_min_and_max(min, max);

    output.reset(voxels.len());
    let GreedyQuadsBuffer {
        visited,
        visited_dirty,
        quads: QuadBuffer { groups },
    } = output;

    let interior = extent.padded(-1); // Avoid accessing out of bounds with a 3x3x3 kernel.
    if interior.shape.x <= 0 || interior.shape.y <= 0 || interior.shape.z <= 0 {
        return;
    }
    let interior =
        Extent::from_min_and_shape(interior.minimum.as_uvec3(), interior.shape.as_uvec3());

    for (group, face) in groups.iter_mut().zip(faces.iter()) {
        greedy_quads_for_face::<_, _, Merger>(
            voxels,
            voxels_shape,
            interior,
            face,
            visited,
            visited_dirty,
            group,
        );
    }
}

fn greedy_quads_for_face<T, S, Merger>(
    voxels: &[T],
    voxels_shape: &S,
    interior: Extent<UVec3>,
    face: &OrientedBlockFace,
    visited: &mut [bool],
    visited_dirty: &mut bool,
    quads: &mut Vec<UnorientedQuad>,
) where
    T: Voxel,
    S: Shape<3, Coord = u32>,
    Merger: MergeStrategy<Voxel = T>,
{
    if *visited_dirty {
        visited.fill(false);
        *visited_dirty = false;
    }

    let OrientedBlockFace {
        n_sign,
        permutation,
        n,
        u,
        v,
        ..
    } = face;

    let [n_axis, u_axis, v_axis] = permutation.axes();
    let i_n = n_axis.index();
    let i_u = u_axis.index();
    let i_v = v_axis.index();

    let interior_min = interior.minimum.to_array();
    let interior_shape = interior.shape.to_array();
    let num_slices = interior_shape[i_n];

    let origin = voxels_shape.linearize([0, 0, 0]);
    let n_stride = voxels_shape.linearize(n.to_array()).wrapping_sub(origin);
    let u_stride = voxels_shape.linearize(u.to_array()).wrapping_sub(origin);
    let v_stride = voxels_shape.linearize(v.to_array()).wrapping_sub(origin);
    let face_strides = FaceStrides {
        n_stride,
        u_stride,
        v_stride,
        // The offset to the voxel sharing this cube face.
        visibility_offset: if *n_sign > 0 {
            n_stride
        } else {
            0u32.wrapping_sub(n_stride)
        },
    };

    // Match Extent::iter3 traversal order (x innermost, then y, then z) so emitted quads stay identical.
    let (inner_axis, outer_axis, inner_stride, outer_stride) = if i_u < i_v {
        (i_u, i_v, u_stride, v_stride)
    } else {
        (i_v, i_u, v_stride, u_stride)
    };
    let inner_len = interior_shape[inner_axis];
    let outer_len = interior_shape[outer_axis];
    let u_ub = interior_min[i_u] + interior_shape[i_u];
    let v_ub = interior_min[i_v] + interior_shape[i_v];

    let mut slice_base_index = voxels_shape.linearize(interior_min);
    assert!(
        visited.len() == voxels.len()
            && strided_indices_in_bounds(
                slice_base_index,
                [
                    (num_slices, n_stride),
                    (outer_len, outer_stride),
                    (inner_len, inner_stride),
                ],
                &[face_strides.visibility_offset],
                voxels.len(),
            ),
        "shape strides exceed voxel buffer bounds"
    );
    let mut emitted_any = false;

    for n_step in 0..num_slices {
        let mut p = interior_min;
        p[i_n] += n_step;
        let mut row_index = slice_base_index;

        for outer_step in 0..outer_len {
            p[outer_axis] = interior_min[outer_axis] + outer_step;
            let mut quad_min_index = row_index;

            for inner_step in 0..inner_len {
                // SAFETY: `strided_indices_in_bounds` verified all visited indices and
                // `visibility_offset` neighbors stay within `0..voxels.len() == visited.len()`.
                let quad_min_voxel = unsafe { voxels.get_unchecked(quad_min_index as usize) };
                if unsafe {
                    face_needs_mesh(
                        quad_min_voxel,
                        quad_min_index,
                        face_strides.visibility_offset,
                        voxels,
                        visited,
                    )
                } {
                    p[inner_axis] = interior_min[inner_axis] + inner_step;
                    let max_width = u_ub - p[i_u];
                    let max_height = v_ub - p[i_v];

                    let (quad_width, quad_height) = unsafe {
                        Merger::find_quad(
                            quad_min_index,
                            max_width,
                            max_height,
                            &face_strides,
                            voxels,
                            visited,
                        )
                    };
                    debug_assert!(quad_width >= 1);
                    debug_assert!(quad_width <= max_width);
                    debug_assert!(quad_height >= 1);
                    debug_assert!(quad_height <= max_height);

                    // Mark the quad as visited directly along face strides using checked indexing
                    // and u32 modular arithmetic so arbitrary shapes cannot write out of bounds.
                    if u_stride == 1 {
                        let width = quad_width as usize;
                        let mut mark_row = quad_min_index;
                        for _ in 0..quad_height {
                            visited[mark_row as usize..][..width].fill(true);
                            mark_row = mark_row.wrapping_add(v_stride);
                        }
                    } else if v_stride == 1 {
                        let height = quad_height as usize;
                        let mut mark_col = quad_min_index;
                        for _ in 0..quad_width {
                            visited[mark_col as usize..][..height].fill(true);
                            mark_col = mark_col.wrapping_add(u_stride);
                        }
                    } else {
                        let mut mark_row = quad_min_index;
                        for _ in 0..quad_height {
                            let mut mark_idx = mark_row;
                            for _ in 0..quad_width {
                                visited[mark_idx as usize] = true;
                                mark_idx = mark_idx.wrapping_add(u_stride);
                            }
                            mark_row = mark_row.wrapping_add(v_stride);
                        }
                    }
                    emitted_any = true;

                    quads.push(UnorientedQuad {
                        minimum: p,
                        width: quad_width,
                        height: quad_height,
                    });
                }

                quad_min_index = quad_min_index.wrapping_add(inner_stride);
            }

            row_index = row_index.wrapping_add(outer_stride);
        }

        slice_base_index = slice_base_index.wrapping_add(n_stride);
    }

    if emitted_any {
        *visited_dirty = true;
    }
}

/// Returns true iff the given `voxel` face needs to be meshed. This means that we haven't already meshed it, it is non-empty,
/// and it's visible (not completely occluded by an adjacent voxel).
#[inline]
pub(crate) unsafe fn face_needs_mesh<T>(
    voxel: &T,
    voxel_stride: u32,
    visibility_offset: u32,
    voxels: &[T],
    visited: &[bool],
) -> bool
where
    T: Voxel,
{
    let vis = voxel.get_visibility();
    if vis == VoxelVisibility::Empty || *visited.get_unchecked(voxel_stride as usize) {
        return false;
    }

    let adjacent_voxel =
        voxels.get_unchecked(voxel_stride.wrapping_add(visibility_offset) as usize);

    // TODO: If the face lies between two transparent voxels, we choose not to mesh it. We might need to extend the IsOpaque
    // trait with different levels of transparency to support this.
    match adjacent_voxel.get_visibility() {
        VoxelVisibility::Empty => true,
        VoxelVisibility::Translucent => vis == VoxelVisibility::Opaque,
        VoxelVisibility::Opaque => false,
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
        let mut buffer = GreedyQuadsBuffer::new(samples.len());
        greedy_quads(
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
        let mut buffer = GreedyQuadsBuffer::new(samples.len());
        greedy_quads(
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

    impl MergeVoxel for BoolVoxel {
        type MergeValue = Self;
        type MergeValueFacingNeighbour = bool;

        fn merge_value(&self) -> Self::MergeValue {
            *self
        }

        fn merge_value_facing_neighbour(&self) -> Self::MergeValueFacingNeighbour {
            true
        }
    }

    #[derive(Clone, Copy, Eq, PartialEq)]
    struct MatVoxel(u8);

    impl Voxel for MatVoxel {
        fn get_visibility(&self) -> VoxelVisibility {
            match self.0 {
                0 => VoxelVisibility::Empty,
                255 => VoxelVisibility::Translucent,
                _ => VoxelVisibility::Opaque,
            }
        }
    }

    impl MergeVoxel for MatVoxel {
        type MergeValue = u8;
        type MergeValueFacingNeighbour = u8;

        fn merge_value(&self) -> u8 {
            self.0
        }

        fn merge_value_facing_neighbour(&self) -> u8 {
            self.0
        }
    }

    #[test]
    fn greedy_quads_covers_visible_faces_and_reuses_buffer() {
        type Shape10 = ConstShape3u32<10, 10, 10>;
        let mut voxels = [MatVoxel(0); Shape10::SIZE as usize];
        for i in 0..Shape10::SIZE {
            let [x, y, z] = <Shape10 as ConstShape<3>>::delinearize(i);
            voxels[i as usize] = if (2..=6).contains(&x) && (2..=5).contains(&y) && (3..=7).contains(&z) {
                MatVoxel(((x + y) % 3 + 1) as u8)
            } else if x == 7 && (3..=4).contains(&y) && (4..=6).contains(&z) {
                MatVoxel(255)
            } else {
                MatVoxel(0)
            };
        }

        let faces = &RIGHT_HANDED_Y_UP_CONFIG.faces;
        let mut greedy_buf = GreedyQuadsBuffer::new(voxels.len());
        greedy_quads(&voxels, &Shape10 {}, [0; 3], [9; 3], faces, &mut greedy_buf);

        let mut simple_buf = crate::UnitQuadBuffer::new();
        crate::visible_block_faces(&voxels, &Shape10 {}, [0; 3], [9; 3], faces, &mut simple_buf);

        // Total area of merged quads on each face must equal the count of visible unit faces.
        for face_idx in 0..6 {
            let merged_area: u32 = greedy_buf.quads.groups[face_idx]
                .iter()
                .map(|q| q.width * q.height)
                .sum();
            assert_eq!(merged_area as usize, simple_buf.groups[face_idx].len());
        }

        // Reusing the buffer on an empty chunk, then back on the non-empty chunk, stays exact.
        let empty = [MatVoxel(0); Shape10::SIZE as usize];
        greedy_quads(&empty, &Shape10 {}, [0; 3], [9; 3], faces, &mut greedy_buf);
        assert_eq!(greedy_buf.quads.num_quads(), 0);

        let mut fresh_buf = GreedyQuadsBuffer::new(voxels.len());
        greedy_quads(&voxels, &Shape10 {}, [0; 3], [9; 3], faces, &mut greedy_buf);
        greedy_quads(&voxels, &Shape10 {}, [0; 3], [9; 3], faces, &mut fresh_buf);
        assert_eq!(greedy_buf.quads.groups, fresh_buf.quads.groups);

        // Minimal 2x2x2 query extent has an empty interior and must produce zero quads without panicking.
        greedy_quads(&voxels, &Shape10 {}, [1; 3], [2; 3], faces, &mut greedy_buf);
        assert_eq!(greedy_buf.quads.num_quads(), 0);
    }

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

    struct ColMajorShape([u32; 3]);

    impl Shape<3> for ColMajorShape {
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
            let [_, sy, sz] = self.0;
            z.wrapping_add(sz.wrapping_mul(y))
                .wrapping_add(sz.wrapping_mul(sy).wrapping_mul(x))
        }
        fn delinearize(&self, i: u32) -> [u32; 3] {
            let [_, sy, sz] = self.0;
            let x = i / (sy * sz);
            let rem = i % (sy * sz);
            let y = rem / sz;
            let z = rem % sz;
            [x, y, z]
        }
    }

    struct OffsetShape {
        dims: [u32; 3],
        offset: u32,
    }

    impl Shape<3> for OffsetShape {
        type Coord = u32;
        fn size(&self) -> u32 {
            self.offset + self.dims[0] * self.dims[1] * self.dims[2]
        }
        fn usize(&self) -> usize {
            self.size() as usize
        }
        fn as_array(&self) -> [u32; 3] {
            self.dims
        }
        fn linearize(&self, [x, y, z]: [u32; 3]) -> u32 {
            let [sx, sy, _] = self.dims;
            self.offset
                .wrapping_add(x)
                .wrapping_add(sx.wrapping_mul(y))
                .wrapping_add(sx.wrapping_mul(sy).wrapping_mul(z))
        }
        fn delinearize(&self, i: u32) -> [u32; 3] {
            let [sx, sy, _] = self.dims;
            let j = i - self.offset;
            let z = j / (sx * sy);
            let rem = j % (sx * sy);
            let y = rem / sx;
            let x = rem % sx;
            [x, y, z]
        }
    }

    #[test]
    fn greedy_quads_matches_across_custom_linear_shapes() {
        type Shape8 = ConstShape3u32<8, 8, 8>;
        let faces = &RIGHT_HANDED_Y_UP_CONFIG.faces;

        let voxel_at = |[x, y, z]: [u32; 3]| {
            if (2..=5).contains(&x) && (2..=4).contains(&y) && (2..=5).contains(&z) {
                MatVoxel(((x + z) % 2 + 1) as u8)
            } else if x == 6 && (2..=4).contains(&y) && (3..=5).contains(&z) {
                MatVoxel(255)
            } else {
                MatVoxel(0)
            }
        };

        let mut ref_voxels = [MatVoxel(0); Shape8::SIZE as usize];
        for i in 0..Shape8::SIZE {
            let p = <Shape8 as ConstShape<3>>::delinearize(i);
            ref_voxels[i as usize] = voxel_at(p);
        }
        let mut ref_buf = GreedyQuadsBuffer::new(ref_voxels.len());
        greedy_quads(&ref_voxels, &Shape8 {}, [0; 3], [7; 3], faces, &mut ref_buf);

        let check_shape = |shape: &dyn Shape<3, Coord = u32>| {
            let mut voxels = vec![MatVoxel(0); shape.usize()];
            for z in 0..8 {
                for y in 0..8 {
                    for x in 0..8 {
                        voxels[shape.linearize([x, y, z]) as usize] = voxel_at([x, y, z]);
                    }
                }
            }
            voxels
        };

        let rev = ReversedXShape([8, 8, 8]);
        let rev_voxels = check_shape(&rev);
        let mut rev_buf = GreedyQuadsBuffer::new(rev_voxels.len());
        greedy_quads(&rev_voxels, &rev, [0; 3], [7; 3], faces, &mut rev_buf);
        assert_eq!(rev_buf.quads.groups, ref_buf.quads.groups);

        let col = ColMajorShape([8, 8, 8]);
        let col_voxels = check_shape(&col);
        let mut col_buf = GreedyQuadsBuffer::new(col_voxels.len());
        greedy_quads(&col_voxels, &col, [0; 3], [7; 3], faces, &mut col_buf);
        assert_eq!(col_buf.quads.groups, ref_buf.quads.groups);

        let off = OffsetShape {
            dims: [8, 8, 8],
            offset: 13,
        };
        let off_voxels = check_shape(&off);
        let mut off_buf = GreedyQuadsBuffer::new(off_voxels.len());
        greedy_quads(&off_voxels, &off, [0; 3], [7; 3], faces, &mut off_buf);
        assert_eq!(off_buf.quads.groups, ref_buf.quads.groups);
    }

    struct BadNonLinearShape;

    impl Shape<3> for BadNonLinearShape {
        type Coord = u32;
        fn size(&self) -> u32 {
            64
        }
        fn usize(&self) -> usize {
            64
        }
        fn as_array(&self) -> [u32; 3] {
            [4, 4, 4]
        }
        fn linearize(&self, p: [u32; 3]) -> u32 {
            match p {
                [0, 0, 0] => 0,
                [1, 0, 0] => 1,
                [0, 1, 0] => 4,
                [0, 0, 1] => 16,
                // Non-linear jump to the very last slot so stepping along u_stride=1 exits the slice.
                _ => 63,
            }
        }
        fn delinearize(&self, _i: u32) -> [u32; 3] {
            [0, 0, 0]
        }
    }

    #[test]
    #[should_panic]
    fn greedy_quads_panics_safely_on_non_linear_out_of_bounds_shape() {
        let voxels = [MatVoxel(1); 64];
        let mut buf = GreedyQuadsBuffer::new(voxels.len());
        greedy_quads(
            &voxels,
            &BadNonLinearShape,
            [0; 3],
            [3; 3],
            &RIGHT_HANDED_Y_UP_CONFIG.faces,
            &mut buf,
        );
    }

    struct OversizedMerger;

    impl MergeStrategy for OversizedMerger {
        type Voxel = MatVoxel;

        unsafe fn find_quad(
            _min_index: u32,
            _max_width: u32,
            _max_height: u32,
            _face_strides: &FaceStrides,
            _voxels: &[Self::Voxel],
            _visited: &[bool],
        ) -> (u32, u32) {
            // Deliberately exceed `max_width` to verify visited writes are bounds-checked.
            (10_000, 1)
        }
    }

    #[test]
    #[should_panic]
    fn greedy_quads_panics_safely_on_oversized_merge_strategy() {
        type Shape4 = ConstShape3u32<4, 4, 4>;
        let mut voxels = [MatVoxel(0); Shape4::SIZE as usize];
        voxels[<Shape4 as ConstShape<3>>::linearize([1, 1, 1]) as usize] = MatVoxel(1);
        let mut buf = GreedyQuadsBuffer::new(voxels.len());
        greedy_quads_with_merge_strategy::<_, _, OversizedMerger>(
            &voxels,
            &Shape4 {},
            [0; 3],
            [3; 3],
            &RIGHT_HANDED_Y_UP_CONFIG.faces,
            &mut buf,
        );
    }
}
