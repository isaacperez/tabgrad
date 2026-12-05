import type { GradientDType } from "../../../execution/gradient-types.js";
import type { TensorDType } from "../../../shared/tensor-dtype.js";
import { invocationEntry, type LinearDispatchLayout } from "../linear-dispatch.js";
import { BFLOAT16_NARROW_SOURCE } from "./bfloat16.js";
import { ComparisonShaderFormats } from "./comparison-conversion.js";
import { BINARY16_NARROW_SOURCE } from "./half.js";

export const GRADIENT_CAST_WORKGROUP_SIZE = 64;

export function gradientCastSource(source: TensorDType, target: GradientDType, layout: LinearDispatchLayout): string {
  const formats = new ComparisonShaderFormats();
  const input = formats.read("input", "index", source, "float32");
  const entry = invocationEntry(layout, GRADIENT_CAST_WORKGROUP_SIZE);
  const codec = target === "float16" ? BINARY16_NARROW_SOURCE : target === "bfloat16" ? BFLOAT16_NARROW_SOURCE : "";
  const encode = target === "float16" ? "narrow_binary16" : "narrow_bfloat";
  const store = target === "float32" ? `
  let index = word;
  if index < geometry[1] { output[word] = ${input}; }` : `
  let first = word * 2u;
  if first >= geometry[1] { return; }
  var packed = 0u;
  for (var lane = 0u; lane < 2u; lane++) {
    let index = first + lane;
    if index < geometry[1] { packed |= ${encode}(${input}) << (lane * 16u); }
  }
  output[word] = packed;`;
  return `${formats.source()}${codec}
@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<storage, read> geometry: array<u32>;
@compute @workgroup_size(${GRADIENT_CAST_WORKGROUP_SIZE})
${entry.signature}
  let word = ${entry.index};${store}
}
`;
}
