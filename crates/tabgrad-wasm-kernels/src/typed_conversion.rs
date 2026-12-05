use crate::abi::{TYPE_BF16, TYPE_BOOL, TYPE_F16, TYPE_F32, TYPE_I32, TYPE_I64};
use crate::packed_float::{Bfloat16, Binary16, PackedFloat};

pub(crate) trait Format {
    type Word: Copy;
    type Value: PartialOrd;
    const CODE: u32;

    fn encode(value: Self::Value) -> Self::Word;
    fn decode(word: Self::Word) -> Self::Value;
    fn scalar(low: u32, high: u32) -> Self::Value;

    unsafe fn read(pointer: *const u8, index: usize) -> Self::Word {
        // SAFETY: the caller checked the spans for this format and traversal.
        unsafe { pointer.cast::<Self::Word>().add(index).read() }
    }
}

pub(crate) struct Bool;
pub(crate) struct Int32;
pub(crate) struct Int64;
pub(crate) struct Float32;

macro_rules! format {
    ($format:ty, $code:expr, $word:ty, $value:ty, $decode:expr, $encode:expr, $bits:expr) => {
        impl Format for $format {
            type Word = $word;
            type Value = $value;
            const CODE: u32 = $code;

            fn decode(word: Self::Word) -> Self::Value {
                $decode(word)
            }
            fn encode(value: Self::Value) -> Self::Word {
                $encode(value)
            }
            fn scalar(low: u32, high: u32) -> Self::Value {
                <Self as Format>::decode($bits(low, high))
            }
        }
    };
}

format!(
    Bool,
    TYPE_BOOL,
    u8,
    u8,
    |word| word,
    |value| value,
    |low, _| low as u8
);
format!(
    Int32,
    TYPE_I32,
    i32,
    i32,
    |word| word,
    |value| value,
    |low, _| low as i32
);
format!(
    Int64,
    TYPE_I64,
    i64,
    i64,
    |word| word,
    |value| value,
    |low, high| (u64::from(low) | (u64::from(high) << 32)) as i64
);
format!(
    Binary16,
    TYPE_F16,
    u16,
    f32,
    <Binary16 as PackedFloat>::decode,
    <Binary16 as PackedFloat>::encode,
    |low, _| low as u16
);
format!(
    Bfloat16,
    TYPE_BF16,
    u16,
    f32,
    <Bfloat16 as PackedFloat>::decode,
    <Bfloat16 as PackedFloat>::encode,
    |low, _| low as u16
);
format!(
    Float32,
    TYPE_F32,
    f32,
    f32,
    |word| word,
    |value| value,
    |low, _| { f32::from_bits(low) }
);

pub(crate) trait Convert<To: Format>: Format {
    fn transfer(word: Self::Word) -> To::Word;

    fn convert(word: Self::Word) -> To::Value {
        To::decode(Self::transfer(word))
    }
}

impl<F: Format> Convert<F> for F {
    fn transfer(word: Self::Word) -> F::Word {
        word
    }
}

macro_rules! convert {
    ($from:ty, $to:ty, $conversion:expr) => {
        impl Convert<$to> for $from {
            fn transfer(word: Self::Word) -> <$to as Format>::Word {
                $conversion(word)
            }
        }
    };
}

convert!(Bool, Int32, i32::from);
convert!(Bool, Int64, i64::from);
convert!(Bool, Float32, f32::from);
convert!(Bool, Binary16, |word| <Binary16 as Format>::encode(
    f32::from(word)
));
convert!(Bool, Bfloat16, |word| <Bfloat16 as Format>::encode(
    f32::from(word)
));
convert!(Int32, Int64, i64::from);
convert!(Int64, Int32, |word| word as i32);
convert!(Int32, Float32, |word| word as f32);
convert!(Int64, Float32, |word| word as f32);
convert!(Int32, Binary16, |word| <Binary16 as Format>::encode(
    word as f32
));
convert!(Int64, Binary16, |word| <Binary16 as Format>::encode(
    word as f32
));
convert!(Int32, Bfloat16, |word| <Bfloat16 as Format>::encode(
    word as f32
));
convert!(Int64, Bfloat16, |word| <Bfloat16 as Format>::encode(
    word as f32
));
convert!(Binary16, Float32, <Binary16 as Format>::decode);
convert!(Bfloat16, Float32, <Bfloat16 as Format>::decode);
convert!(Bfloat16, Binary16, |word| <Binary16 as Format>::encode(
    <Bfloat16 as Format>::decode(word)
));
convert!(Binary16, Bfloat16, |word| <Bfloat16 as Format>::encode(
    <Binary16 as Format>::decode(word)
));
convert!(Float32, Binary16, <Binary16 as Format>::encode);
convert!(Float32, Bfloat16, <Bfloat16 as Format>::encode);

macro_rules! dispatch_variants {
    ($kind:expr, $kernel:ident, $args:tt; $(($left:ty, $right:ty, $common:ty)),* $(,)?) => {
        match $kind {
            $(key if key == (<$left>::CODE << 6 | <$right>::CODE << 3 | <$common>::CODE) =>
                $kernel::<$left, $right, $common> $args,)*
            _ => $crate::abi::STATUS_INVALID_GEOMETRY,
        }
    };
}
pub(crate) use dispatch_variants;

// The same-type binary32 signature has dedicated kernels.
macro_rules! dispatch_tensor_pair {
    ($kind:expr, $kernel:ident, $args:tt) => {{
        use $crate::packed_float::{Bfloat16, Binary16};
        use $crate::typed_conversion::{Bool, Float32, Format, Int32, Int64};
        $crate::typed_conversion::dispatch_variants!($kind, $kernel, $args;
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
    }};
}
pub(crate) use dispatch_tensor_pair;
