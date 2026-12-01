use crate::abi::{
    FLOAT_ALIGNMENT, STATUS_INVALID_GEOMETRY, STATUS_OK, STATUS_OUT_OF_BOUNDS,
    STATUS_OUTPUT_OVERLAP, STATUS_UNALIGNED, checked_range, checked_typed_range, overlaps,
    validate_pointwise_spans,
};

/// Arithmetic is statically selected; traversal has no operation-name dispatch.
pub(crate) trait Float32Pointwise<const N: usize> {
    fn scalar(values: [f32; N]) -> f32;
    #[cfg(target_feature = "simd128")]
    fn vector(values: [core::arch::wasm32::v128; N]) -> core::arch::wasm32::v128;
}

/// Storage-specific streaming is selected statically, independently of geometry.
pub(crate) trait Pointwise<const N: usize> {
    const INPUT_WIDTHS: [u32; N];
    const OUTPUT_WIDTH: u32;
    /// Callers validate all complete typed spans and projected indices first.
    unsafe fn run(inputs: [*const u8; N], strides: [usize; N], output: *mut u8, length: usize);
}

impl<P: Float32Pointwise<N>, const N: usize> Pointwise<N> for P {
    const INPUT_WIDTHS: [u32; N] = [FLOAT_ALIGNMENT; N];
    const OUTPUT_WIDTH: u32 = FLOAT_ALIGNMENT;
    unsafe fn run(inputs: [*const u8; N], strides: [usize; N], output: *mut u8, length: usize) {
        // SAFETY: the trait caller establishes the same spans as the f32 schedule.
        unsafe {
            run::<P, N>(
                inputs.map(|input| input.cast()),
                strides,
                output.cast(),
                length,
            );
        }
    }
}

pub(crate) fn typed_dense<P: Pointwise<N>, const N: usize>(
    inputs: [u32; N],
    output: u32,
    length: u32,
) -> u32 {
    let status = validate_pointwise_spans(inputs, P::INPUT_WIDTHS, output, P::OUTPUT_WIDTH, length);
    if status == STATUS_OK {
        // SAFETY: all complete typed spans are valid and the output is disjoint.
        unsafe {
            P::run(
                inputs.map(|offset| offset as *const u8),
                [1; N],
                output as *mut u8,
                length as usize,
            );
        }
    }
    status
}

/// Retained binary dense schedule, with arithmetic selected statically.
/// Separate unit-stride loops avoid imposing projected-address code on this path.
pub(crate) unsafe fn dense<P: Float32Pointwise<2>>(
    left: *const f32,
    right: *const f32,
    output: *mut f32,
    length: usize,
) {
    let mut index = 0;
    #[cfg(target_feature = "simd128")]
    {
        use core::arch::wasm32::{v128_load, v128_store};
        let vector_end = length - length % 4;
        while index < vector_end {
            // SAFETY: callers validate complete dense disjoint ranges first.
            unsafe {
                let left_vector = v128_load(left.add(index).cast());
                let right_vector = v128_load(right.add(index).cast());
                v128_store(
                    output.add(index).cast(),
                    P::vector([left_vector, right_vector]),
                );
            }
            index += 4;
        }
    }
    while index < length {
        // SAFETY: one element remains in each caller-validated dense range.
        unsafe {
            output
                .add(index)
                .write(P::scalar([left.add(index).read(), right.add(index).read()]));
        }
        index += 1;
    }
}

/// The caller validates every projected span and distinct output first.
pub(crate) unsafe fn run<P: Float32Pointwise<N>, const N: usize>(
    inputs: [*const f32; N],
    strides: [usize; N],
    output: *mut f32,
    length: usize,
) {
    let mut index = 0;
    #[cfg(target_feature = "simd128")]
    if strides.iter().all(|stride| *stride <= 1) {
        use core::arch::wasm32::{f32x4_splat, v128_load, v128_store};
        let vector_end = length - length % 4;
        while index < vector_end {
            // SAFETY: zero/unit strides select one scalar or four valid inputs.
            let values = core::array::from_fn(|operand| unsafe {
                if strides[operand] == 0 {
                    f32x4_splat(inputs[operand].read())
                } else {
                    v128_load(inputs[operand].add(index).cast())
                }
            });
            // SAFETY: four writable output elements remain.
            unsafe {
                v128_store(output.add(index).cast(), P::vector(values));
            }
            index += 4;
        }
    }
    while index < length {
        // SAFETY: projected coordinates stay inside the validated input spans.
        let values = core::array::from_fn(|operand| unsafe {
            inputs[operand].add(index * strides[operand]).read()
        });
        unsafe {
            output.add(index).write(P::scalar(values));
        }
        index += 1;
    }
}

/// rank, arity, output count, N input counts, rank*(dimension,N strides),
/// then rank private counters. Packet and payloads must be disjoint.
pub(crate) unsafe fn broadcast<P: Pointwise<N>, const N: usize>(
    input_offsets: [u32; N],
    output_offset: u32,
    packet_offset: u32,
    packet_words: u32,
) -> u32 {
    // SAFETY: packet validation establishes the required spans before running arithmetic.
    unsafe {
        broadcast_layout(
            input_offsets,
            output_offset,
            packet_offset,
            packet_words,
            P::INPUT_WIDTHS,
            P::OUTPUT_WIDTH,
            |inputs, strides, output, length| P::run(inputs, strides, output, length),
        )
    }
}

type PointwiseRun<const N: usize> = unsafe fn([*const u8; N], [usize; N], *mut u8, usize);

/// Share validation and traversal across comparison signatures. Invoke the
/// selected typed arithmetic once per contiguous projected run.
#[inline(never)]
pub(crate) unsafe fn broadcast_selected<P: Pointwise<N>, const N: usize>(
    input_offsets: [u32; N],
    output_offset: u32,
    packet_offset: u32,
    packet_words: u32,
) -> u32 {
    // SAFETY: the selected run and widths describe the same typed layout.
    unsafe {
        broadcast_selected_layout(
            input_offsets,
            output_offset,
            packet_offset,
            packet_words,
            P::INPUT_WIDTHS,
            P::OUTPUT_WIDTH,
            P::run,
        )
    }
}

#[inline(never)]
unsafe fn broadcast_selected_layout<const N: usize>(
    input_offsets: [u32; N],
    output_offset: u32,
    packet_offset: u32,
    packet_words: u32,
    input_widths: [u32; N],
    output_width: u32,
    run: PointwiseRun<N>,
) -> u32 {
    // SAFETY: the selected run sees only the validated projected spans.
    unsafe {
        broadcast_layout(
            input_offsets,
            output_offset,
            packet_offset,
            packet_words,
            input_widths,
            output_width,
            |inputs, strides, output, length| run(inputs, strides, output, length),
        )
    }
}

#[inline]
unsafe fn broadcast_layout<const N: usize>(
    input_offsets: [u32; N],
    output_offset: u32,
    packet_offset: u32,
    packet_words: u32,
    input_widths: [u32; N],
    output_width: u32,
    run: impl Fn([*const u8; N], [usize; N], *mut u8, usize),
) -> u32 {
    if !packet_offset.is_multiple_of(FLOAT_ALIGNMENT)
        || !output_offset.is_multiple_of(output_width)
        || input_offsets
            .iter()
            .zip(input_widths)
            .any(|(offset, width)| !offset.is_multiple_of(width))
    {
        return STATUS_UNALIGNED;
    }
    let memory_bytes = core::arch::wasm32::memory_size(0) as u64 * 65_536;
    let Some(packet_range) = checked_range(packet_offset, packet_words, memory_bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    if packet_words < (3 + N) as u32 {
        return STATUS_INVALID_GEOMETRY;
    }
    let packet = packet_offset as *mut u32;
    // SAFETY: the fixed header fits the complete validated packet range.
    let rank = unsafe { packet.read() } as usize;
    if rank
        .checked_mul(N + 2)
        .and_then(|size| size.checked_add(3 + N))
        != Some(packet_words as usize)
        || unsafe { packet.add(1).read() } != N as u32
    {
        return STATUS_INVALID_GEOMETRY;
    }
    let count = unsafe { packet.add(2).read() };
    let lengths: [u32; N] =
        core::array::from_fn(|operand| unsafe { packet.add(3 + operand).read() });
    let Some(output_range) = checked_typed_range(output_offset, count, output_width, memory_bytes)
    else {
        return STATUS_OUT_OF_BOUNDS;
    };
    for operand in 0..N {
        let Some(range) = checked_typed_range(
            input_offsets[operand],
            lengths[operand],
            input_widths[operand],
            memory_bytes,
        ) else {
            return STATUS_OUT_OF_BOUNDS;
        };
        if overlaps(range, output_range) || overlaps(range, packet_range) {
            return STATUS_OUTPUT_OVERLAP;
        }
    }
    if overlaps(output_range, packet_range) {
        return STATUS_OUTPUT_OVERLAP;
    }
    let body = 3 + N;
    let mut expected = [1_u64; N];
    let mut total = 1_u64;
    for axis in (0..rank).rev() {
        let dimension = unsafe { packet.add(body + axis * (N + 1)).read() };
        if dimension == 0 {
            return STATUS_INVALID_GEOMETRY;
        }
        total *= u64::from(dimension);
        if total > u64::from(u32::MAX) {
            return STATUS_INVALID_GEOMETRY;
        }
        for (operand, elements) in expected.iter_mut().enumerate() {
            let stride = unsafe { packet.add(body + axis * (N + 1) + 1 + operand).read() };
            if stride != 0 {
                if u64::from(stride) != *elements {
                    return STATUS_INVALID_GEOMETRY;
                }
                *elements *= u64::from(dimension);
                if *elements > u64::from(u32::MAX) {
                    return STATUS_INVALID_GEOMETRY;
                }
            }
        }
    }
    if total != u64::from(count)
        || expected
            .iter()
            .zip(lengths)
            .any(|(expected, length)| *expected != u64::from(length))
    {
        return STATUS_INVALID_GEOMETRY;
    }
    let counters = unsafe { packet.add(body + rank * (N + 1)) };
    for axis in 0..rank {
        unsafe {
            counters.add(axis).write(0);
        }
    }
    let inner = if rank == 0 {
        1
    } else {
        (unsafe { packet.add(body + (rank - 1) * (N + 1)).read() }) as usize
    };
    let inner_strides = core::array::from_fn(|operand| {
        if rank == 0 {
            0
        } else {
            (unsafe { packet.add(body + (rank - 1) * (N + 1) + 1 + operand).read() }) as usize
        }
    });
    let mut offsets = [0_usize; N];
    for start in (0..count as usize).step_by(inner) {
        let inputs = core::array::from_fn(|operand| unsafe {
            (input_offsets[operand] as *const u8)
                .add(offsets[operand] * input_widths[operand] as usize)
        });
        unsafe {
            run(
                inputs,
                inner_strides,
                (output_offset as *mut u8).add(start * output_width as usize),
                inner,
            );
        }
        for axis in (0..rank.saturating_sub(1)).rev() {
            let coordinate = unsafe { counters.add(axis).read() } + 1;
            let dimension = unsafe { packet.add(body + axis * (N + 1)).read() };
            for (operand, offset) in offsets.iter_mut().enumerate() {
                *offset +=
                    unsafe { packet.add(body + axis * (N + 1) + 1 + operand).read() } as usize;
            }
            if coordinate < dimension {
                unsafe {
                    counters.add(axis).write(coordinate);
                }
                break;
            }
            unsafe {
                counters.add(axis).write(0);
            }
            for (operand, offset) in offsets.iter_mut().enumerate() {
                *offset -= dimension as usize
                    * unsafe { packet.add(body + axis * (N + 1) + 1 + operand).read() } as usize;
            }
        }
    }
    STATUS_OK
}
