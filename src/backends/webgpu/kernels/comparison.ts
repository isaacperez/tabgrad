import type { ScalarComparison, TensorComparison } from "../../../execution/comparison.js";
import type { TensorDType } from "../../../shared/tensor-dtype.js";
import { invocationEntry, type LinearDispatchLayout } from "../linear-dispatch.js";
import { pointwiseElementIndices, WEBGPU_POINTWISE_WORKGROUP_SIZE } from "./broadcast.js";
import { ComparisonShaderFormats } from "./comparison-conversion.js";
import { BOOL_VALUES_PER_WORD } from "./packed-words.js";

const greaterFloat = `
fn ordered(bits: u32) -> u32 {
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

// Compare by encoding to preserve subnormals on every supported adapter.
fn greater(a: u32, b: u32) -> u32 {
  let abs_a = a & 0x7fffffffu;
  let abs_b = b & 0x7fffffffu;
  if abs_a > 0x7f800000u || abs_b > 0x7f800000u || (abs_a | abs_b) == 0u {
    return 0u;
  }
  return u32(ordered(a) > ordered(b));
}
`;
const greaterInt64 = `
fn greater(a: vec2<u32>, b: vec2<u32>) -> u32 {
  if a.y == b.y { return u32(a.x > b.x); }
  return u32(bitcast<i32>(a.y) > bitcast<i32>(b.y));
}
`;

function greaterSource(common: TensorDType): string {
  if (common === "int64") return greaterInt64;
  if (common === "int32") return "fn greater(a: i32, b: i32) -> u32 { return u32(a > b); }";
  if (common === "bool") return "fn greater(a: u32, b: u32) -> u32 { return u32(a > b); }";
  return greaterFloat;
}

export function createGreaterSource(broadcast: boolean, layout: LinearDispatchLayout): string {
  return createTypedGreaterSource({ form: "tensor", left: "float32", right: "float32", common: "float32" }, broadcast, layout);
}

export function createTypedGreaterSource(signature: TensorComparison | ScalarComparison,
  broadcast: boolean, layout: LinearDispatchLayout): string {
  const entry = invocationEntry(layout, WEBGPU_POINTWISE_WORKGROUP_SIZE);
  const scalar = signature.form === "scalar";
  const output = scalar ? 1 : 2;
  const formats = new ComparisonShaderFormats();
  let operands: readonly [string, string];
  let scalarValue = "";
  if (scalar) {
    const tensor = formats.read("left", "index", signature.tensor, signature.common);
    const captured = formats.scalar(signature.common);
    scalarValue = `let captured_scalar = ${captured};`;
    operands = signature.side === "left" ? ["captured_scalar", tensor] : [tensor, "captured_scalar"];
  } else {
    operands = [formats.read("left", "indices.x", signature.left, signature.common),
      formats.read("right", "indices.y", signature.right, signature.common)];
  }
  return `
@group(0) @binding(0) var<storage, read> left: array<u32>;
${scalar ? "" : "@group(0) @binding(1) var<storage, read> right: array<u32>;"}
@group(0) @binding(${output}) var<storage, read_write> output: array<u32>;
@group(0) @binding(${output + 1}) var<storage, read> geometry: array<u32>;
${formats.source()}
${greaterSource(signature.common)}

@compute @workgroup_size(${WEBGPU_POINTWISE_WORKGROUP_SIZE})
${entry.signature}
  let word = ${entry.index};
  let first = word * ${BOOL_VALUES_PER_WORD}u;
  if first >= geometry[1] { return; }
  ${scalarValue}
  var packed = 0u;
  for (var lane = 0u; lane < ${BOOL_VALUES_PER_WORD}u; lane++) {
    let index = first + lane;
    if index < geometry[1] {
      ${scalar ? "" : pointwiseElementIndices(broadcast)}
      packed |= greater(${operands[0]}, ${operands[1]}) << (lane * 8u);
    }
  }
  output[word] = packed;
}
`;
}
