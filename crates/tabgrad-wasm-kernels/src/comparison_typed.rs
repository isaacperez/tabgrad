use crate::abi::{STATUS_INVALID_GEOMETRY, STATUS_OK, validate_pointwise_spans};
use crate::packed_float::{Bfloat16, Binary16};
use crate::pointwise::{Pointwise, broadcast_selected, typed_dense};
use crate::typed_conversion::{Bool, Convert, Float32, Format, Int32, Int64, dispatch_tensor_pair};
use core::marker::PhantomData;

struct Greater<L, R, C>(PhantomData<(L, R, C)>);

impl<L: Convert<C>, R: Convert<C>, C: Format> Pointwise<2> for Greater<L, R, C> {
    const INPUT_WIDTHS: [u32; 2] = [size_of::<L::Word>() as u32, size_of::<R::Word>() as u32];
    const OUTPUT_WIDTH: u32 = 1;

    unsafe fn run(inputs: [*const u8; 2], strides: [usize; 2], output: *mut u8, length: usize) {
        for index in 0..length {
            // SAFETY: the shared pointwise owner checked both typed inputs and the byte result.
            unsafe {
                let left = L::convert(L::read(inputs[0], index * strides[0]));
                let right = R::convert(R::read(inputs[1], index * strides[1]));
                output.add(index).write(u8::from(left > right));
            }
        }
    }
}

fn tensor_comparison<L: Convert<C>, R: Convert<C>, C: Format>(
    inputs: [u32; 2],
    output: u32,
    extent: u32,
    words: u32,
) -> u32 {
    if words == 0 {
        typed_dense::<Greater<L, R, C>, 2>(inputs, output, extent)
    } else {
        // SAFETY: broadcast validates the geometry and typed spans before reading payloads.
        unsafe { broadcast_selected::<Greater<L, R, C>, 2>(inputs, output, extent, words) }
    }
}

fn scalar_comparison<T: Convert<C>, C: Format, const SCALAR_LEFT: bool>(
    input: u32,
    output: u32,
    length: u32,
    low: u32,
    high: u32,
) -> u32 {
    let status =
        validate_pointwise_spans([input], [size_of::<T::Word>() as u32], output, 1, length);
    if status != STATUS_OK {
        return status;
    }
    let scalar = C::scalar(low, high);
    let source = input as *const u8;
    let target = output as *mut u8;
    for index in 0..length as usize {
        // SAFETY: the typed input and byte output each cover length, without overlap.
        unsafe {
            let value = T::convert(T::read(source, index));
            let greater = if SCALAR_LEFT {
                scalar > value
            } else {
                value > scalar
            };
            target.add(index).write(u8::from(greater));
        }
    }
    STATUS_OK
}

// Typed reader dispatch happens once. The existing f32/f32 export retains its fast path.
#[unsafe(no_mangle)]
pub extern "C" fn tabgrad_gt_typed(
    left: u32,
    right: u32,
    output: u32,
    extent: u32,
    words: u32,
    readers: u32,
) -> u32 {
    dispatch_tensor_pair!(
        readers,
        tensor_comparison,
        ([left, right], output, extent, words)
    )
}

macro_rules! scalar_variants {
    ($kind:expr, $input:expr, $out:expr, $len:expr, $low:expr, $high:expr; $(($tensor:ty, $common:ty)),* $(,)?) => {
        match $kind >> 1 {
            $(key if key == (<$tensor>::CODE << 3 | <$common>::CODE) => {
                if $kind & 1 == 0 {
                    scalar_comparison::<$tensor, $common, false>($input, $out, $len, $low, $high)
                } else {
                    scalar_comparison::<$tensor, $common, true>($input, $out, $len, $low, $high)
                }
            },)*
            _ => STATUS_INVALID_GEOMETRY,
        }
    };
}

#[unsafe(no_mangle)]
pub extern "C" fn tabgrad_gt_scalar(
    input: u32,
    output: u32,
    length: u32,
    low: u32,
    high: u32,
    readers: u32,
) -> u32 {
    scalar_variants!(readers, input, output, length, low, high;
        (Bool, Bool), (Bool, Int64), (Bool, Float32), (Int32, Int32), (Int32, Float32),
        (Int64, Int64), (Int64, Float32), (Binary16, Binary16), (Bfloat16, Bfloat16),
        (Float32, Float32),
    )
}
