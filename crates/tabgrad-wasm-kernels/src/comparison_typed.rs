use crate::abi::{
    STATUS_INVALID_GEOMETRY, STATUS_OK, TYPE_BF16, TYPE_BOOL, TYPE_F16, TYPE_F32, TYPE_I32,
    TYPE_I64, validate_pointwise_spans,
};
use crate::packed_float::{Bfloat16, Binary16, PackedFloat};
use crate::pointwise::{Pointwise, broadcast_selected, typed_dense};
use core::marker::PhantomData;

trait Format {
    type Word: Copy;
    type Value: PartialOrd;
    const CODE: u32;

    fn decode(word: Self::Word) -> Self::Value;
    fn scalar(low: u32, high: u32) -> Self::Value;

    unsafe fn read(pointer: *const u8, index: usize) -> Self::Word {
        // SAFETY: the caller checked the spans for this format and traversal.
        unsafe { pointer.cast::<Self::Word>().add(index).read() }
    }
}

struct Bool;
struct Int32;
struct Int64;
struct Float32;

macro_rules! format {
    ($format:ty, $code:expr, $word:ty, $value:ty, $decode:expr, $bits:expr) => {
        impl Format for $format {
            type Word = $word;
            type Value = $value;
            const CODE: u32 = $code;

            fn decode(word: Self::Word) -> Self::Value {
                $decode(word)
            }
            fn scalar(low: u32, high: u32) -> Self::Value {
                <Self as Format>::decode($bits(low, high))
            }
        }
    };
}

format!(Bool, TYPE_BOOL, u8, u8, |word| word, |low, _| low as u8);
format!(Int32, TYPE_I32, i32, i32, |word| word, |low, _| low as i32);
format!(
    Int64,
    TYPE_I64,
    i64,
    i64,
    |word| word,
    |low, high| (u64::from(low) | (u64::from(high) << 32)) as i64
);
format!(
    Binary16,
    TYPE_F16,
    u16,
    f32,
    <Binary16 as PackedFloat>::decode,
    |low, _| low as u16
);
format!(
    Bfloat16,
    TYPE_BF16,
    u16,
    f32,
    <Bfloat16 as PackedFloat>::decode,
    |low, _| low as u16
);
format!(Float32, TYPE_F32, f32, f32, |word| word, |low, _| {
    f32::from_bits(low)
});

trait Convert<To: Format>: Format {
    fn convert(word: Self::Word) -> To::Value;
}

impl<F: Format> Convert<F> for F {
    fn convert(word: Self::Word) -> F::Value {
        F::decode(word)
    }
}

macro_rules! convert {
    ($from:ty, $to:ty, $conversion:expr) => {
        impl Convert<$to> for $from {
            fn convert(word: Self::Word) -> <$to as Format>::Value {
                $conversion(word)
            }
        }
    };
}

fn half(value: f32) -> f32 {
    <Binary16 as PackedFloat>::decode(Binary16::encode(value))
}

fn bfloat(value: f32) -> f32 {
    <Bfloat16 as PackedFloat>::decode(Bfloat16::encode(value))
}

convert!(Bool, Int32, i32::from);
convert!(Bool, Int64, i64::from);
convert!(Bool, Float32, f32::from);
convert!(Bool, Binary16, f32::from);
convert!(Bool, Bfloat16, f32::from);
convert!(Int32, Int64, i64::from);
convert!(Int64, Int32, |word| word as i32);
convert!(Int32, Float32, |word| word as f32);
convert!(Int64, Float32, |word| word as f32);
convert!(Int32, Binary16, |word| half(word as f32));
convert!(Int64, Binary16, |word| half(word as f32));
convert!(Int32, Bfloat16, |word| bfloat(word as f32));
convert!(Int64, Bfloat16, |word| bfloat(word as f32));
convert!(Binary16, Float32, <Binary16 as PackedFloat>::decode);
convert!(Bfloat16, Float32, <Bfloat16 as PackedFloat>::decode);
convert!(Bfloat16, Binary16, |word| half(
    <Bfloat16 as PackedFloat>::decode(word)
));
convert!(Binary16, Bfloat16, |word| bfloat(
    <Binary16 as PackedFloat>::decode(word)
));
convert!(Float32, Binary16, half);
convert!(Float32, Bfloat16, bfloat);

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
macro_rules! tensor_variants {
    ($kind:expr, $inputs:expr, $out:expr, $extent:expr, $words:expr; $(($left:ty, $right:ty, $common:ty)),* $(,)?) => {
        match $kind {
            $(key if key == (<$left>::CODE << 6 | <$right>::CODE << 3 | <$common>::CODE) =>
                tensor_comparison::<$left, $right, $common>($inputs, $out, $extent, $words),)*
            _ => STATUS_INVALID_GEOMETRY,
        }
    };
}

#[unsafe(no_mangle)]
pub extern "C" fn tabgrad_gt_typed(
    left: u32,
    right: u32,
    output: u32,
    extent: u32,
    words: u32,
    readers: u32,
) -> u32 {
    tensor_variants!(readers, [left, right], output, extent, words;
        (Bool, Bool, Bool),
        (Bool, Int32, Int32),
        (Bool, Int64, Int64),
        (Bool, Binary16, Binary16),
        (Bool, Bfloat16, Bfloat16),
        (Bool, Float32, Float32),
        (Int32, Bool, Int32),
        (Int32, Int32, Int32),
        (Int32, Int64, Int32),
        (Int32, Int64, Int64),
        (Int32, Binary16, Binary16),
        (Int32, Bfloat16, Bfloat16),
        (Int32, Float32, Float32),
        (Int64, Bool, Int64),
        (Int64, Int32, Int32),
        (Int64, Int32, Int64),
        (Int64, Int64, Int64),
        (Int64, Binary16, Binary16),
        (Int64, Bfloat16, Bfloat16),
        (Int64, Float32, Float32),
        (Binary16, Bool, Binary16),
        (Binary16, Int32, Binary16),
        (Binary16, Int64, Binary16),
        (Binary16, Binary16, Binary16),
        (Binary16, Bfloat16, Bfloat16),
        (Binary16, Bfloat16, Binary16),
        (Binary16, Bfloat16, Float32),
        (Binary16, Float32, Binary16),
        (Binary16, Float32, Float32),
        (Bfloat16, Bool, Bfloat16),
        (Bfloat16, Int32, Bfloat16),
        (Bfloat16, Int64, Bfloat16),
        (Bfloat16, Binary16, Bfloat16),
        (Bfloat16, Binary16, Binary16),
        (Bfloat16, Binary16, Float32),
        (Bfloat16, Bfloat16, Bfloat16),
        (Bfloat16, Float32, Bfloat16),
        (Bfloat16, Float32, Float32),
        (Float32, Bool, Float32),
        (Float32, Int32, Float32),
        (Float32, Int64, Float32),
        (Float32, Binary16, Binary16),
        (Float32, Binary16, Float32),
        (Float32, Bfloat16, Bfloat16),
        (Float32, Bfloat16, Float32),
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
