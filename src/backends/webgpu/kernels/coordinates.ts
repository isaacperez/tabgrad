import type { TensorDType } from "../../../shared/tensor-dtype.js";
import { cooperativeEntry, type LinearDispatchLayout } from "../linear-dispatch.js";
import { PACKED16_LANE_SOURCE } from "./packed-words.js";

export const COORDINATE_GROUP_SIZE = 256;
export const COORDINATE_SCAN_BYTES = (COORDINATE_GROUP_SIZE + 1) * 4;

const scan = `
var<workgroup> prefix: array<u32, ${COORDINATE_GROUP_SIZE}>;
var<workgroup> total: u32;

fn upsweep(lane: u32, value: u32) {
  prefix[lane] = value;
  workgroupBarrier();
  for (var stride = 1u; stride < ${COORDINATE_GROUP_SIZE}u; stride *= 2u) {
    let tail = (lane + 1u) * stride * 2u - 1u;
    if tail < ${COORDINATE_GROUP_SIZE}u { prefix[tail] += prefix[tail - stride]; }
    workgroupBarrier();
  }
}

fn scan_exclusive(lane: u32, value: u32) -> u32 {
  upsweep(lane, value);
  if lane == 0u {
    total = prefix[${COORDINATE_GROUP_SIZE - 1}];
    prefix[${COORDINATE_GROUP_SIZE - 1}] = 0u;
  }
  workgroupBarrier();
  for (var stride = ${COORDINATE_GROUP_SIZE / 2}u; stride > 0u; stride /= 2u) {
    let tail = (lane + 1u) * stride * 2u - 1u;
    if tail < ${COORDINATE_GROUP_SIZE}u {
      let left = prefix[tail - stride];
      prefix[tail - stride] = prefix[tail];
      prefix[tail] += left;
    }
    workgroupBarrier();
  }
  return prefix[lane];
}
`;

const maskRead: Readonly<Record<TensorDType, string>> = {
  bool: "(condition[flat / 4u] >> ((flat % 4u) * 8u)) & 255u",
  float16: "packed16_lane(condition[flat / 2u], flat) & 32767u",
  bfloat16: "packed16_lane(condition[flat / 2u], flat) & 32767u",
  float32: "condition[flat] & 2147483647u",
  int32: "condition[flat]",
  int64: "condition[flat * 2u] | condition[flat * 2u + 1u]",
};

function coordinateEntry(dtype: TensorDType, layout: LinearDispatchLayout, axes: number): string {
  const { signature, index, guard } = cooperativeEntry(layout, COORDINATE_GROUP_SIZE, "parameters.geometry.x");
  return `
${PACKED16_LANE_SOURCE}
${scan}
struct Parameters {
  geometry: vec4<u32>,
  ${axes === 0 ? "" : `axes: array<vec4<u32>, ${axes}>,`}
}
@group(0) @binding(0) var<storage, read> condition: array<u32>;
@group(0) @binding(1) var<storage, ${axes === 0 ? "read_write" : "read"}> offsets: array<u32>;
@group(0) @binding(2) var<uniform> parameters: Parameters;
${Array.from({ length: axes }, (_, axis) => `@group(0) @binding(${axis + 3}) var<storage, read_write> axis${axis}: array<u32>;`).join("\n")}
@compute @workgroup_size(${COORDINATE_GROUP_SIZE})
${signature}
  ${guard}
  let block = ${index};
  let flat = block * ${COORDINATE_GROUP_SIZE}u + lane;
  var selected = 0u;
  if flat < parameters.geometry.x {
    selected = select(0u, 1u, (${maskRead[dtype]}) != 0u);
  }
`;
}

export function coordinateCountSource(dtype: TensorDType, layout: LinearDispatchLayout): string {
  return `${coordinateEntry(dtype, layout, 0)}
  upsweep(lane, selected);
  if lane == 0u { offsets[block] = prefix[${COORDINATE_GROUP_SIZE - 1}]; }
}
`;
}

export function coordinateOffsetsSource(): string {
  return `
${scan}
@group(0) @binding(0) var<storage, read_write> offsets: array<u32>;
@group(0) @binding(1) var<uniform> geometry: vec4<u32>;
@compute @workgroup_size(${COORDINATE_GROUP_SIZE})
fn main(@builtin(local_invocation_index) lane: u32) {
  let blocks = geometry.y;
  let chunk = (blocks + ${COORDINATE_GROUP_SIZE - 1}u) / ${COORDINATE_GROUP_SIZE}u;
  let start = min(lane * chunk, blocks);
  let end = min(start + chunk, blocks);
  var subtotal = 0u;
  for (var block = start; block < end; block++) { subtotal += offsets[block]; }
  var next = scan_exclusive(lane, subtotal);
  for (var block = start; block < end; block++) {
    let members = offsets[block];
    offsets[block] = next;
    next += members;
  }
  if lane == 0u { offsets[blocks] = total; }
}
`;
}

export function coordinateScatterSource(dtype: TensorDType, axes: number, layout: LinearDispatchLayout): string {
  return `${coordinateEntry(dtype, layout, axes)}
  let local = scan_exclusive(lane, selected);
  if selected == 0u { return; }
  let slot = 2u * (offsets[block] + local);
  ${Array.from({ length: axes }, (_, axis) => `
  let geometry${axis} = parameters.axes[${axis}u];
  axis${axis}[slot] = (flat / geometry${axis}.x) % geometry${axis}.y;
  axis${axis}[slot + 1u] = 0u;
  `).join("\n")}
}
`;
}
