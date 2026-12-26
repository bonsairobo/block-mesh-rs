use ilattice::glam::UVec3;
use ilattice::prelude::Extent;
use ndshape::Shape;

pub fn assert_in_bounds<T, S>(voxels: &[T], voxels_shape: &S, min: [u32; 3], max: [u32; 3])
where
    S: Shape<3, Coord = u32>,
{
    assert!(
        voxels_shape.size() as usize <= voxels.len(),
        "voxel buffer size {:?} is less than the shape size {:?}; would cause access out of bounds",
        voxels.len(),
        voxels_shape.size()
    );
    let shape = voxels_shape.as_array();
    let local_extent = Extent::from_min_and_shape(UVec3::ZERO, UVec3::from(shape));
    local_extent
        .check_positive_shape()
        .unwrap_or_else(|| panic!("Invalid shape={shape:?}"));
    let query_extent = Extent::from_min_and_max(UVec3::from(min), UVec3::from(max));
    query_extent.check_positive_shape().unwrap_or_else(|| {
        panic!("Invalid extent min={min:?} max={max:?}; has non-positive shape")
    });
    assert!(
        query_extent.is_subset_of(&local_extent),
        "min={min:?} max={max:?} would access out of bounds"
    );
}

/// Verifies in O(1) that every index reachable by stepping `extents` (`(len, stride)`)
/// from `base` using `u32` modular arithmetic, plus every offset in `extra_offsets`,
/// stays strictly within `0..slice_len` without wrapping `u32`.
#[inline]
pub fn strided_indices_in_bounds(
    base: u32,
    extents: [(u32, u32); 3],
    extra_offsets: &[u32],
    slice_len: usize,
) -> bool {
    let limit = (slice_len as u128).min(u32::MAX as u128 + 1) as i128;
    let mut min_idx = base as i128;
    let mut max_idx = base as i128;
    for (len, stride_u32) in extents {
        if len == 0 {
            return true;
        }
        let span = (len - 1) as i128 * (stride_u32 as i32 as i128);
        if span < 0 {
            min_idx += span;
        } else {
            max_idx += span;
        }
    }
    if min_idx < 0 || max_idx >= limit {
        return false;
    }
    for &offset_u32 in extra_offsets {
        let off = offset_u32 as i32 as i128;
        if min_idx + off < 0 || max_idx + off >= limit {
            return false;
        }
    }
    true
}
