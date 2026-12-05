use crate::abi::{
    STATUS_INVALID_GEOMETRY, STATUS_OK, STATUS_OUT_OF_BOUNDS, STATUS_OUTPUT_OVERLAP,
    STATUS_UNALIGNED, checked_typed_range, overlaps,
};
use crate::packed_float::{Bfloat16, Binary16};
use crate::typed_conversion::{Float32, Format};
use core::{arch::wasm32, mem::size_of, ptr};

const INDEX_ERROR: u32 = 0x8000_0000;

trait SignedIndex: Copy {
    fn number(self) -> i64;
}

impl SignedIndex for i32 {
    #[inline]
    fn number(self) -> i64 {
        i64::from(self)
    }
}

impl SignedIndex for i64 {
    #[inline]
    fn number(self) -> i64 {
        self
    }
}

fn index_select<T: Copy, I: SignedIndex>(
    source: u32,
    indices: u32,
    output: u32,
    bound: u64,
    count: u32,
    inner: u32,
    elements: u32,
) -> u32 {
    let data_width = size_of::<T>() as u32;
    let index_width = size_of::<I>() as u32;
    if !source.is_multiple_of(data_width)
        || !output.is_multiple_of(data_width)
        || !indices.is_multiple_of(index_width)
    {
        return STATUS_UNALIGNED;
    }
    let memory_bytes = (wasm32::memory_size(0) as u64) * 65536;
    let Some(index_span) = checked_typed_range(indices, count, index_width, memory_bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    // One status bit distinguishes payload bounds errors from ABI faults.
    if count >= INDEX_ERROR {
        return STATUS_INVALID_GEOMETRY;
    }

    let (outer, source_elements) = if elements == 0 {
        (0, 0)
    } else {
        let Ok(axis) = u32::try_from(bound) else {
            return STATUS_INVALID_GEOMETRY;
        };
        let Some(output_block) = count.checked_mul(inner).filter(|block| *block != 0) else {
            return STATUS_INVALID_GEOMETRY;
        };
        if axis == 0 || !elements.is_multiple_of(output_block) {
            return STATUS_INVALID_GEOMETRY;
        }
        let outer = elements / output_block;
        let Some(source_elements) = outer
            .checked_mul(axis)
            .and_then(|size| size.checked_mul(inner))
        else {
            return STATUS_INVALID_GEOMETRY;
        };
        (outer, source_elements)
    };
    let Some(source_span) = checked_typed_range(source, source_elements, data_width, memory_bytes)
    else {
        return STATUS_OUT_OF_BOUNDS;
    };
    let Some(output_span) = checked_typed_range(output, elements, data_width, memory_bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    if elements != 0 && (overlaps(output_span, source_span) || overlaps(output_span, index_span)) {
        return STATUS_OUTPUT_OVERLAP;
    }

    let index_values = indices as *const I;
    // SAFETY: the ABI checked every storage span and disjoint writable output.
    // Check all indices before deriving any address or modifying output.
    unsafe {
        for position in 0..count {
            let index = index_values.add(position as usize).read().number();
            if index < 0 || index as u64 >= bound {
                return INDEX_ERROR | position;
            }
        }
        let source_values = source as *const T;
        let output_values = output as *mut T;
        let axis = bound as u32;
        for block in 0..outer {
            for position in 0..count {
                let index = index_values.add(position as usize).read().number() as u32;
                let from = ((block * axis + index) * inner) as usize;
                let to = ((block * count + position) * inner) as usize;
                ptr::copy_nonoverlapping(
                    source_values.add(from),
                    output_values.add(to),
                    inner as usize,
                );
            }
        }
    }
    STATUS_OK
}

macro_rules! select_words {
    ($name:ident, $data:ty, $index:ty) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(
            source: u32,
            indices: u32,
            output: u32,
            bound_low: u32,
            bound_high: u32,
            count: u32,
            inner: u32,
            elements: u32,
        ) -> u32 {
            let bound = u64::from(bound_high) << 32 | u64::from(bound_low);
            index_select::<$data, $index>(source, indices, output, bound, count, inner, elements)
        }
    };
}

select_words!(tabgrad_index_select_u32_i32, u32, i32);
select_words!(tabgrad_index_select_u32_i64, u32, i64);
select_words!(tabgrad_index_select_u64_i32, u64, i32);
select_words!(tabgrad_index_select_u64_i64, u64, i64);
select_words!(tabgrad_index_select_u8_i32, u8, i32);
select_words!(tabgrad_index_select_u8_i64, u8, i64);
select_words!(tabgrad_index_select_u16_i32, u16, i32);
select_words!(tabgrad_index_select_u16_i64, u16, i64);

#[allow(clippy::too_many_arguments)] // The raw spans and their extents are validated together.
fn ordered_gradient<F: Format<Value = f32>, I: SignedIndex>(
    seed: u32,
    indices: u32,
    output: u32,
    bound: u64,
    count: u32,
    inner: u32,
    elements: u32,
    scratch: u32,
) -> u32 {
    let index_width = size_of::<I>() as u32;
    let data_width = size_of::<F::Word>() as u32;
    if !seed.is_multiple_of(data_width)
        || !output.is_multiple_of(data_width)
        || !indices.is_multiple_of(index_width)
        || !scratch.is_multiple_of(4)
    {
        return STATUS_UNALIGNED;
    }
    let memory_bytes = (wasm32::memory_size(0) as u64) * 65536;
    let Some(index_span) = checked_typed_range(indices, count, index_width, memory_bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    if count >= INDEX_ERROR {
        return STATUS_INVALID_GEOMETRY;
    }
    let (outer, seed_elements) = if elements == 0 || count == 0 {
        (0, 0)
    } else {
        let Ok(axis) = u32::try_from(bound) else {
            return STATUS_INVALID_GEOMETRY;
        };
        let Some(block) = axis.checked_mul(inner).filter(|block| *block != 0) else {
            return STATUS_INVALID_GEOMETRY;
        };
        if !elements.is_multiple_of(block) {
            return STATUS_INVALID_GEOMETRY;
        }
        let outer = elements / block;
        let Some(seed_elements) = outer
            .checked_mul(count)
            .and_then(|size| size.checked_mul(inner))
        else {
            return STATUS_INVALID_GEOMETRY;
        };
        (outer, seed_elements)
    };
    let Some(seed_span) = checked_typed_range(seed, seed_elements, data_width, memory_bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    let Some(output_span) = checked_typed_range(output, elements, data_width, memory_bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    if elements != 0 && (overlaps(output_span, seed_span) || overlaps(output_span, index_span)) {
        return STATUS_OUTPUT_OVERLAP;
    }
    if scratch != 0 {
        let Some(scratch_span) = checked_typed_range(scratch, count, 4, memory_bytes) else {
            return STATUS_OUT_OF_BOUNDS;
        };
        if overlaps(scratch_span, seed_span)
            || overlaps(scratch_span, output_span)
            || overlaps(scratch_span, index_span)
        {
            return STATUS_OUTPUT_OVERLAP;
        }
    }

    let index_values = indices as *const I;
    // SAFETY: all spans are in the arena, and the writable output is disjoint.
    // Validate all signed indices before forming addresses or clearing output.
    unsafe {
        for position in 0..count {
            let index = index_values.add(position as usize).read().number();
            if index < 0 || index as u64 >= bound {
                return INDEX_ERROR | position;
            }
        }
        let seeds = seed as *const F::Word;
        let destination = output as *mut F::Word;
        ptr::write_bytes(destination, 0, elements as usize);
        let axis = bound as u32;
        if scratch != 0 && outer != 0 {
            let ordinals = core::slice::from_raw_parts_mut(scratch as *mut u32, count as usize);
            for (position, slot) in ordinals.iter_mut().enumerate() {
                *slot = position as u32;
            }
            let key = |position: u32| index_values.add(position as usize).read().number() as u32;
            // The original ordinal fixes the association within each target run.
            ordinals.sort_unstable_by_key(|&position| (key(position), position));
            let mut start = 0;
            while start < ordinals.len() {
                let target = key(ordinals[start]);
                let mut end = start + 1;
                while end < ordinals.len() && key(ordinals[end]) == target {
                    end += 1;
                }
                for block in 0..outer {
                    let output_start = (block * axis + target) * inner;
                    for lane in 0..inner {
                        let mut total = 0.0;
                        for &position in &ordinals[start..end] {
                            let index = (block * count + position) * inner + lane;
                            total += F::decode(seeds.add(index as usize).read());
                        }
                        destination
                            .add((output_start + lane) as usize)
                            .write(F::encode(total));
                    }
                }
                start = end;
            }
            return STATUS_OK;
        }
        for block in 0..outer {
            // Ordered scatter visits each receiving group in original index
            // order without a scratch array. Each inner lane is independent.
            for position in 0..count {
                let key = index_values.add(position as usize).read().number() as u32;
                let from = (block * count + position) * inner;
                let to = (block * axis + key) * inner;
                for lane in 0..inner {
                    let target = destination.add((to + lane) as usize);
                    let value = F::decode(target.read())
                        + F::decode(seeds.add((from + lane) as usize).read());
                    target.write(F::encode(value));
                }
            }
        }
    }
    STATUS_OK
}

macro_rules! select_gradient {
    ($name:ident, $index:ty) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(
            seed: u32,
            indices: u32,
            output: u32,
            bound_low: u32,
            bound_high: u32,
            count: u32,
            inner: u32,
            elements: u32,
        ) -> u32 {
            let bound = u64::from(bound_high) << 32 | u64::from(bound_low);
            ordered_gradient::<Float32, $index>(
                seed, indices, output, bound, count, inner, elements, 0,
            )
        }
    };
}

select_gradient!(tabgrad_index_select_grad_i32, i32);
select_gradient!(tabgrad_index_select_grad_i64, i64);

macro_rules! select_compact_gradient {
    ($name:ident, $format:ty, $index:ty) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(
            seed: u32,
            indices: u32,
            output: u32,
            bound_low: u32,
            bound_high: u32,
            count: u32,
            inner: u32,
            elements: u32,
            scratch: u32,
        ) -> u32 {
            let bound = u64::from(bound_high) << 32 | u64::from(bound_low);
            ordered_gradient::<$format, $index>(
                seed, indices, output, bound, count, inner, elements, scratch,
            )
        }
    };
}

select_compact_gradient!(tabgrad_index_select_grad_f16_i32, Binary16, i32);
select_compact_gradient!(tabgrad_index_select_grad_f16_i64, Binary16, i64);
select_compact_gradient!(tabgrad_index_select_grad_bf16_i32, Bfloat16, i32);
select_compact_gradient!(tabgrad_index_select_grad_bf16_i64, Bfloat16, i64);
