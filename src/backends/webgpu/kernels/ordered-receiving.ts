import type { GradientDType } from "../../../execution/gradient-types.js";
import { invocationEntry, type LinearDispatchLayout } from "../linear-dispatch.js";
import { WEBGPU_ADDITION_ARITHMETIC_SOURCE } from "./addition.js";
import { BFLOAT16_NARROW_SOURCE } from "./bfloat16.js";
import { BINARY16_NARROW_SOURCE } from "./half.js";
import { ShaderTensorFormats } from "./typed-conversion.js";
import { ORDERED_RECEIVING_BLOCKS_SOURCE, orderedReceivingBlocks, orderedReceivingFinish } from "./ordered-receiving-parallel.js";

export const ORDERED_RECEIVING_WORKGROUP_SIZE = 64;

/** Match the pinned CPU association with the existing precise binary32 adder. */
export function orderedReceivingSource(dtype: GradientDType, layout: LinearDispatchLayout,
  stage?: "parts" | "finish"): string {
  const entry = invocationEntry(layout, ORDERED_RECEIVING_WORKGROUP_SIZE);
  const formats = new ShaderTensorFormats();
  const read = formats.read("input", "index", dtype, "float32");
  const compact = dtype !== "float32";
  const codec = dtype === "float16" ? BINARY16_NARROW_SOURCE : dtype === "bfloat16" ? BFLOAT16_NARROW_SOURCE : "";
  const encode = dtype === "float16" ? "narrow_binary16" : "narrow_bfloat";
  // One call site keeps shader compilers from inlining the full reduction
  // twice when packing two results into one storage word.
  const store = compact ? `
  let first = 2u * word;
  if first >= geometry[0] { return; }
  var packed = 0u;
  let lanes = min(2u, geometry[0] - first);
  for (var lane = 0u; lane < lanes; lane++) {
    packed |= ${encode}(receive(first + lane)) << (lane * 16u);
  }
  output[word] = packed;` : `
  if word >= geometry[0] { return; }
  output[word] = receive(word);`;
  const common = `${WEBGPU_ADDITION_ARITHMETIC_SOURCE}${formats.source()}${stage === "parts" ? "" : codec}
@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
${stage === "finish" ? "@group(0) @binding(2) var<storage, read> partials: array<u32>;" : ""}
@group(0) @binding(${stage === "finish" ? 3 : 2}) var<storage, read> geometry: array<u32>;

fn project(index: u32, start: u32, rank: u32) -> u32 {
  var remainder = index;
  var offset = 0u;
  for (var axis = rank; axis > 0u; axis--) {
    let position = start + (axis - 1u) * 2u;
    let dimension = geometry[position];
    offset += (remainder % dimension) * geometry[position + 1u];
    remainder /= dimension;
  }
  return offset;
}

fn load_value(index: u32) -> u32 { return ${read}; }

fn load_pair(index: u32, pair: u32) -> u32 {
  let first = load_value(index);
  if pair == 0u { return first; }
  return add_binary32(first, load_value(index + pair));
}

fn cascade_power(count: u32) -> u32 {
  let bits = 32u - countLeadingZeros(max(count, 1u) - 1u);
  return max(bits / 4u, 4u);
}
`;
  const main = `
@compute @workgroup_size(${ORDERED_RECEIVING_WORKGROUP_SIZE})
${entry.signature}
  let word = ${entry.index};${store}
}
`;
  const width = compact ? 8 : 4;
  const sumRows = `
fn cascade(base: u32, stride: u32, count: u32, pair: u32) -> u32 {
  let power = cascade_power(count);
  let span = 1u << power;
  var partials: array<u32, 4>;
  var index = 0u;
  for (; index + span <= count;) {
    let end = index + span;
    for (; index < end; index++) {
      partials[0] = add_binary32(partials[0], load_pair(base + index * stride, pair));
    }
    for (var level = 1u; level < 4u; level++) {
      partials[level] = add_binary32(partials[level], partials[level - 1u]);
      partials[level - 1u] = 0u;
      if ((index >> (power * level)) & (span - 1u)) != 0u { break; }
    }
  }
  for (; index < count; index++) {
    partials[0] = add_binary32(partials[0], load_pair(base + index * stride, pair));
  }
  return add_binary32(add_binary32(add_binary32(partials[0], partials[1]), partials[2]), partials[3]);
}

fn row(base: u32, stride: u32, count: u32, pair: u32) -> u32 {
  let blocks = count / 4u;
  var result = cascade(base, stride * 4u, blocks, pair);
  for (var index = blocks * 4u; index < count; index++) {
    result = add_binary32(result, load_pair(base + index * stride, pair));
  }
  for (var lane = 1u; lane < 4u; lane++) {
    result = add_binary32(result, cascade(base + lane * stride, stride * 4u, blocks, pair));
  }
  return result;
}

fn component(base: u32, stride: u32, count: u32, grouped: bool, width: u32) -> u32 {
  if stride != 1u || count < width {
    if grouped { return cascade(base, stride, count, 0u); }
    return row(base, stride, count, 0u);
  }
  let blocks = count / width;
  var result = 0u;
  for (var index = blocks * width; index < count; index++) {
    result = add_binary32(result, load_value(base + index));
  }
  for (var lane = 0u; lane < 4u; lane++) {
    result = add_binary32(result, row(base + lane, width, blocks, width - 4u));
  }
  return result;
}

`;
  if (stage === "parts") return `${common}${sumRows}${ORDERED_RECEIVING_BLOCKS_SOURCE}
@compute @workgroup_size(${ORDERED_RECEIVING_WORKGROUP_SIZE})
${orderedReceivingBlocks(width, entry)}`;
  if (stage === "finish") return `${common}${ORDERED_RECEIVING_BLOCKS_SOURCE}${orderedReceivingFinish(width)}${main}`;
  return `${common}
${sumRows}
fn receive(group: u32) -> u32 {
  let terms = geometry[1];
  if terms == 0u { return 0u; }
  let group_rank = geometry[2];
  let term_rank = geometry[3];
  let base = project(group, 4u, group_rank);
  if term_rank == 0u { return add_binary32(0u, load_value(base)); }
  let term_start = 4u + 2u * group_rank;
  let last = term_start + 2u * (term_rank - 1u);
  let length = geometry[last];
  let stride = geometry[last + 1u];
  // Separated reduced axes accumulate in binary32 before the compact store.
  let width = select(4u, 8u, ${compact} && term_rank == 1u);
  var grouped = false;
  if term_rank == 1u && stride != 1u && group_rank != 0u {
    let columns = geometry[term_start - 2u];
    let block = select(4u, 16u, columns >= width);
    grouped = group % columns < columns / block * block;
  }
  var value = 0u;
  for (var outer = 0u; outer < terms / length; outer++) {
    let offset = project(outer, term_start, term_rank - 1u);
    value = add_binary32(value, component(base + offset, stride, length, grouped, width));
  }
  return value;
}

${main}
`;
}
