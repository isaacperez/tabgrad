use crate::abi::{
    STATUS_INVALID_GEOMETRY, STATUS_OK, STATUS_OUT_OF_BOUNDS, STATUS_OUTPUT_OVERLAP,
    STATUS_UNALIGNED, TYPE_BF16, TYPE_BOOL, TYPE_F16, TYPE_F32, TYPE_I32, TYPE_I64,
    checked_typed_range, overlaps,
};
use crate::packed_float::{Bfloat16, Binary16, PackedFloat};

/// A resident numeric lane read for a gradient conversion.
trait GradientInput {
    const WIDTH: u32;

    /// The caller validates the typed span and offset.
    unsafe fn load(address: *const u8, index: usize) -> f32;
}

macro_rules! input {
    ($format:ty, $word:ty, $read:expr) => {
        impl GradientInput for $format {
            const WIDTH: u32 = size_of::<$word>() as u32;

            unsafe fn load(address: *const u8, index: usize) -> f32 {
                $read(unsafe { address.cast::<$word>().add(index).read() })
            }
        }
    };
}

input!(f32, f32, |value| value);
input!(u8, u8, |value| f32::from(u8::from(value != 0)));
input!(i32, i32, |value| value as f32);
input!(i64, i64, |value| value as f32);
input!(Binary16, u16, Binary16::decode);
input!(Bfloat16, u16, Bfloat16::decode);

trait GradientOutput {
    const WIDTH: u32;

    unsafe fn store(address: *mut u8, index: usize, value: f32);
}

impl GradientOutput for f32 {
    const WIDTH: u32 = size_of::<f32>() as u32;

    unsafe fn store(address: *mut u8, index: usize, value: f32) {
        unsafe { address.cast::<f32>().add(index).write(value) };
    }
}

impl<T: PackedFloat> GradientOutput for T {
    const WIDTH: u32 = size_of::<u16>() as u32;

    unsafe fn store(address: *mut u8, index: usize, value: f32) {
        unsafe { address.cast::<u16>().add(index).write(T::encode(value)) };
    }
}

fn cast<I: GradientInput, O: GradientOutput>(input: u32, output: u32, len: u32) -> u32 {
    if !input.is_multiple_of(I::WIDTH) || !output.is_multiple_of(O::WIDTH) {
        return STATUS_UNALIGNED;
    }
    let bytes = core::arch::wasm32::memory_size(0) as u64 * 65_536;
    let Some(source) = checked_typed_range(input, len, I::WIDTH, bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    let Some(destination) = checked_typed_range(output, len, O::WIDTH, bytes) else {
        return STATUS_OUT_OF_BOUNDS;
    };
    if len != 0 && overlaps(source, destination) {
        return STATUS_OUTPUT_OVERLAP;
    }
    // SAFETY: the aligned source and destination were validated as disjoint.
    for index in 0..len as usize {
        unsafe { O::store(output as *mut u8, index, I::load(input as *const u8, index)) };
    }
    STATUS_OK
}

fn cast_compact<O: GradientOutput>(input: u32, output: u32, len: u32, source: u32) -> u32 {
    match source {
        TYPE_BOOL => cast::<u8, O>(input, output, len),
        TYPE_I32 => cast::<i32, O>(input, output, len),
        TYPE_I64 => cast::<i64, O>(input, output, len),
        TYPE_F16 => cast::<Binary16, O>(input, output, len),
        TYPE_BF16 => cast::<Bfloat16, O>(input, output, len),
        TYPE_F32 => cast::<f32, O>(input, output, len),
        _ => STATUS_INVALID_GEOMETRY,
    }
}

/// Reader codes are shared with the typed comparison ABI. Dispatch before traversing data.
#[unsafe(no_mangle)]
pub extern "C" fn tabgrad_gradient_cast(input: u32, output: u32, len: u32, types: u32) -> u32 {
    let source = types >> 3;
    match types & 7 {
        TYPE_F16 if source != TYPE_F16 => cast_compact::<Binary16>(input, output, len, source),
        TYPE_BF16 if source != TYPE_BF16 => cast_compact::<Bfloat16>(input, output, len, source),
        TYPE_F32 if source == TYPE_F16 => cast::<Binary16, f32>(input, output, len),
        TYPE_F32 if source == TYPE_BF16 => cast::<Bfloat16, f32>(input, output, len),
        _ => STATUS_INVALID_GEOMETRY,
    }
}
