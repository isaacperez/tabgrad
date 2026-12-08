#![no_std]

use core::panic::PanicInfo;

mod abi;
mod addition;
mod argmax;
mod binary16;
mod coefficient_addition;
mod comparison;
mod comparison_typed;
mod coordinates;
mod expansion;
mod fused_multiply_add;
mod gradient_cast;
mod index_selection;
mod matrix_product;
mod matrix_product_packed;
mod multiplication;
mod ordered_receiving;
mod packed_float;
mod packed_pointwise;
mod pointwise;
mod receiving;
mod reduction;
mod reduction_bf16;
mod reduction_f16;
mod selection;
mod typed_conversion;

#[panic_handler]
fn panic(_information: &PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}
