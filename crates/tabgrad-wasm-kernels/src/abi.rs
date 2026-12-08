pub(crate) const STATUS_OK: u32 = 0;
pub(crate) const STATUS_UNALIGNED: u32 = 1;
pub(crate) const STATUS_OUT_OF_BOUNDS: u32 = 2;
pub(crate) const STATUS_OUTPUT_OVERLAP: u32 = 3;
const ABI_VERSION: u32 = 1;
const CAPABILITY_ADD_F32: u32 = 1;
const CAPABILITY_SUM_F32: u32 = 2;
const CAPABILITY_MUL_F32: u32 = 4;
const CAPABILITY_EXPAND_F32: u32 = 8;
const CAPABILITY_ADD_ALPHA_F32: u32 = 16;
const CAPABILITY_MATMUL_F32: u32 = 32;
const CAPABILITY_BROADCAST_F32: u32 = 64;
const CAPABILITY_REDUCE_F32: u32 = 128;
const CAPABILITY_POINTWISE_F16: u32 = 256;
const CAPABILITY_SUM_F16: u32 = 512;
const CAPABILITY_MATMUL_F16: u32 = 1024;
const CAPABILITY_POINTWISE_BF16: u32 = 2048;
const CAPABILITY_SUM_BF16: u32 = 4096;
const CAPABILITY_MATMUL_BF16: u32 = 8192;
const CAPABILITY_GT_F32: u32 = 16384;
const CAPABILITY_WHERE_F32: u32 = 32768;
const CAPABILITY_ARGMAX: u32 = 65536;
const CAPABILITY_INDEX_SELECTION: u32 = 131072;
const CAPABILITY_INDEX_SELECTION_GRADIENT: u32 = 262144;
const CAPABILITY_TYPED_COMPARISON: u32 = 524288;
const CAPABILITY_TYPED_GRADIENT: u32 = 1048576;
const CAPABILITY_TYPED_SELECTION: u32 = 2097152;
const CAPABILITY_PACKED_INDEX_SELECTION: u32 = 4194304;
const CAPABILITY_WHERE_COORDINATES: u32 = 8388608;
pub(crate) const STATUS_INVALID_GEOMETRY: u32 = 4;
pub(crate) const FLOAT_ALIGNMENT: u32 = align_of::<f32>() as u32;

// Packed type selectors shared by typed kernel ABIs.
pub(crate) const TYPE_BOOL: u32 = 0;
pub(crate) const TYPE_I32: u32 = 1;
pub(crate) const TYPE_I64: u32 = 2;
pub(crate) const TYPE_F16: u32 = 3;
pub(crate) const TYPE_BF16: u32 = 4;
pub(crate) const TYPE_F32: u32 = 5;

unsafe extern "C" {
    static __heap_base: u8;
}

fn arena_base() -> u32 {
    // SAFETY: the linker provides `__heap_base` as an address-valued symbol.
    (&raw const __heap_base).addr() as u32
}

pub(crate) fn checked_range(offset: u32, length: u32, memory_bytes: u64) -> Option<(u64, u64)> {
    checked_typed_range(offset, length, FLOAT_ALIGNMENT, memory_bytes)
}

pub(crate) fn checked_typed_range(
    offset: u32,
    length: u32,
    width: u32,
    memory_bytes: u64,
) -> Option<(u64, u64)> {
    if !offset.is_multiple_of(width) {
        return None;
    }
    let start = u64::from(offset);
    let size = u64::from(length).checked_mul(u64::from(width))?;
    let end = start.checked_add(size)?;
    (start >= u64::from(arena_base()) && end <= memory_bytes).then_some((start, end))
}

pub(crate) fn overlaps(left: (u64, u64), right: (u64, u64)) -> bool {
    left.0 < right.1 && right.0 < left.1
}

#[unsafe(no_mangle)]
pub extern "C" fn tabgrad_abi_version() -> u32 {
    ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn tabgrad_capabilities() -> u32 {
    CAPABILITY_ADD_F32
        | CAPABILITY_SUM_F32
        | CAPABILITY_MUL_F32
        | CAPABILITY_EXPAND_F32
        | CAPABILITY_ADD_ALPHA_F32
        | CAPABILITY_MATMUL_F32
        | CAPABILITY_BROADCAST_F32
        | CAPABILITY_REDUCE_F32
        | CAPABILITY_POINTWISE_F16
        | CAPABILITY_SUM_F16
        | CAPABILITY_MATMUL_F16
        | CAPABILITY_POINTWISE_BF16
        | CAPABILITY_SUM_BF16
        | CAPABILITY_MATMUL_BF16
        | CAPABILITY_GT_F32
        | CAPABILITY_WHERE_F32
        | CAPABILITY_ARGMAX
        | CAPABILITY_INDEX_SELECTION
        | CAPABILITY_INDEX_SELECTION_GRADIENT
        | CAPABILITY_TYPED_COMPARISON
        | CAPABILITY_TYPED_GRADIENT
        | CAPABILITY_TYPED_SELECTION
        | CAPABILITY_PACKED_INDEX_SELECTION
        | CAPABILITY_WHERE_COORDINATES
}

#[unsafe(no_mangle)]
pub extern "C" fn tabgrad_arena_base() -> u32 {
    arena_base()
}

pub(crate) fn validate_binary_ranges(
    left_offset: u32,
    right_offset: u32,
    output_offset: u32,
    length: u32,
) -> u32 {
    validate_typed_binary_ranges(
        left_offset,
        right_offset,
        output_offset,
        length,
        FLOAT_ALIGNMENT,
    )
}

pub(crate) fn validate_typed_binary_ranges(
    left_offset: u32,
    right_offset: u32,
    output_offset: u32,
    length: u32,
    width: u32,
) -> u32 {
    validate_binary_spans(
        left_offset,
        right_offset,
        output_offset,
        length,
        width,
        width,
    )
}

pub(crate) fn validate_binary_spans(
    left_offset: u32,
    right_offset: u32,
    output_offset: u32,
    length: u32,
    input_width: u32,
    output_width: u32,
) -> u32 {
    validate_pointwise_spans(
        [left_offset, right_offset],
        [input_width; 2],
        output_offset,
        output_width,
        length,
    )
}

pub(crate) fn validate_pointwise_spans<const N: usize>(
    inputs: [u32; N],
    widths: [u32; N],
    output: u32,
    output_width: u32,
    length: u32,
) -> u32 {
    if !output.is_multiple_of(output_width)
        || inputs
            .iter()
            .zip(widths)
            .any(|(offset, width)| !offset.is_multiple_of(width))
    {
        return STATUS_UNALIGNED;
    }

    let memory_bytes = (core::arch::wasm32::memory_size(0) as u64) * 65_536;
    let Some(output_range) = checked_typed_range(output, length, output_width, memory_bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    let mut overlapping = false;
    for (offset, width) in inputs.into_iter().zip(widths) {
        let Some(range) = checked_typed_range(offset, length, width, memory_bytes) else {
            return STATUS_OUT_OF_BOUNDS;
        };
        overlapping |= overlaps(output_range, range);
    }
    if overlapping {
        return STATUS_OUTPUT_OVERLAP;
    }
    STATUS_OK
}

pub(crate) fn validate_reduction_ranges(
    input_offset: u32,
    output_offset: u32,
    length: u32,
    width: u32,
) -> u32 {
    if !input_offset.is_multiple_of(width) || !output_offset.is_multiple_of(width) {
        return STATUS_UNALIGNED;
    }
    let memory_bytes = (core::arch::wasm32::memory_size(0) as u64) * 65_536;
    let Some(input_range) = checked_typed_range(input_offset, length, width, memory_bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    let Some(output_range) = checked_typed_range(output_offset, 1, width, memory_bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    if length != 0 && overlaps(output_range, input_range) {
        return STATUS_OUTPUT_OVERLAP;
    }
    STATUS_OK
}
