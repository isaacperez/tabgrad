use crate::abi::{
    STATUS_INVALID_GEOMETRY, STATUS_OK, STATUS_OUT_OF_BOUNDS, STATUS_OUTPUT_OVERLAP, TYPE_BF16,
    TYPE_BOOL, TYPE_F16, TYPE_F32, TYPE_I32, TYPE_I64, checked_typed_range, overlaps,
};

const INVALID_COUNT: u32 = u32::MAX;

fn memory_bytes() -> u64 {
    (core::arch::wasm32::memory_size(0) as u64) * 65_536
}

fn count<T: Copy + Into<u64>, const MASK: u64>(input: u32, length: u32) -> u32 {
    if checked_typed_range(input, length, size_of::<T>() as u32, memory_bytes()).is_none() {
        return INVALID_COUNT;
    }
    // SAFETY: the aligned input span is within the owned Wasm arena.
    let values = unsafe { core::slice::from_raw_parts(input as *const T, length as usize) };
    values
        .iter()
        .map(|&word| u32::from(word.into() & MASK != 0))
        .sum()
}

#[unsafe(no_mangle)]
pub extern "C" fn tabgrad_coordinate_count(input: u32, length: u32, dtype: u32) -> u32 {
    match dtype {
        TYPE_BOOL => count::<u8, 0xff>(input, length),
        TYPE_F16 | TYPE_BF16 => count::<u16, 0x7fff>(input, length),
        TYPE_F32 => count::<u32, 0x7fff_ffff>(input, length),
        TYPE_I32 => count::<u32, 0xffff_ffff>(input, length),
        TYPE_I64 => count::<u64, { u64::MAX }>(input, length),
        _ => INVALID_COUNT,
    }
}

fn scatter<T: Copy + Into<u64>, const MASK: u64>(
    input: u32,
    length: u32,
    count: u32,
    table: u32,
    axes: u32,
) -> u32 {
    if count > length || count == 0 || axes == 0 {
        return STATUS_INVALID_GEOMETRY;
    }
    let bytes = memory_bytes();
    let Some(source) = checked_typed_range(input, length, size_of::<T>() as u32, bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    let Some(words) = axes.checked_mul(2) else {
        return STATUS_INVALID_GEOMETRY;
    };
    let Some(table_range) = checked_typed_range(table, words, 4, bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    // SAFETY: the input and table ranges and their alignments have been checked.
    let geometry = unsafe { core::slice::from_raw_parts(table as *const [u32; 2], axes as usize) };
    let values = unsafe { core::slice::from_raw_parts(input as *const T, length as usize) };
    let mut previous_end = 0;
    let mut extent = 1u32;
    for &[output, dimension] in geometry {
        let Some(next) = extent.checked_mul(dimension) else {
            return STATUS_INVALID_GEOMETRY;
        };
        extent = next;
        let Some(range) = checked_typed_range(output, count, 8, bytes) else {
            return STATUS_OUT_OF_BOUNDS;
        };
        // The allocator supplies the table in increasing destination order.
        if range.0 < previous_end || overlaps(range, table_range) || overlaps(range, source) {
            return STATUS_OUTPUT_OVERLAP;
        }
        previous_end = range.1;
    }
    if extent != length {
        return STATUS_INVALID_GEOMETRY;
    }
    let mut position = 0;
    for (flat, &word) in values.iter().enumerate() {
        if word.into() & MASK == 0 {
            continue;
        }
        if position == count {
            return STATUS_INVALID_GEOMETRY;
        }
        let mut remaining = flat as u32;
        for &[output, dimension] in geometry.iter().rev() {
            // SAFETY: destination spans are checked and disjoint, and position < count.
            unsafe {
                (output as *mut u64)
                    .add(position as usize)
                    .write(u64::from(remaining % dimension));
            }
            remaining /= dimension;
        }
        position += 1;
    }
    if position == count {
        STATUS_OK
    } else {
        STATUS_INVALID_GEOMETRY
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn tabgrad_coordinate_scatter(
    input: u32,
    length: u32,
    dtype: u32,
    count: u32,
    table: u32,
    axes: u32,
) -> u32 {
    match dtype {
        TYPE_BOOL => scatter::<u8, 0xff>(input, length, count, table, axes),
        TYPE_F16 | TYPE_BF16 => scatter::<u16, 0x7fff>(input, length, count, table, axes),
        TYPE_F32 => scatter::<u32, 0x7fff_ffff>(input, length, count, table, axes),
        TYPE_I32 => scatter::<u32, 0xffff_ffff>(input, length, count, table, axes),
        TYPE_I64 => scatter::<u64, { u64::MAX }>(input, length, count, table, axes),
        _ => STATUS_INVALID_GEOMETRY,
    }
}
