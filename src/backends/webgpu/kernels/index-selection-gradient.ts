import { invocationEntry, type LinearDispatchLayout } from "../linear-dispatch.js";
import { WEBGPU_ADDITION_ARITHMETIC_SOURCE } from "./addition.js";
import { INDEX_SELECTION_WORKGROUP_SIZE, readSignedIndex } from "./index-selection.js";

export function indexGradientKeysSource(indexWords: 1 | 2, layout: LinearDispatchLayout): string {
  const entry = invocationEntry(layout, INDEX_SELECTION_WORKGROUP_SIZE);
  return `
struct Parameters {
  bound_low: u32, bound_high: u32, count: u32, bounds_only: u32,
  computation: u32, unused0: u32, unused1: u32, unused2: u32,
}
@group(0) @binding(0) var<storage, read> indices: array<u32>;
@group(0) @binding(1) var<storage, read_write> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> order: array<u32>;
@group(0) @binding(3) var<storage, read_write> status: atomic<u32>;
@group(0) @binding(4) var<uniform> parameters: Parameters;
@compute @workgroup_size(${INDEX_SELECTION_WORKGROUP_SIZE})
${entry.signature}
  let index_position = ${entry.index};
  if index_position >= parameters.count { return; }
  ${readSignedIndex(indexWords)}
  if !valid { atomicMin(&status, parameters.computation); }
  if parameters.bounds_only != 0u { return; }
  keys[index_position] = select(0xffffffffu, low, valid);
  order[index_position] = index_position;
}
`;
}

export function indexGradientMergeSource(layout: LinearDispatchLayout): string {
  const entry = invocationEntry(layout, INDEX_SELECTION_WORKGROUP_SIZE);
  return `
struct Parameters { count: u32, width: u32, unused0: u32, unused1: u32 }
@group(0) @binding(0) var<storage, read> keys: array<u32>;
@group(0) @binding(1) var<storage, read> input_order: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_order: array<u32>;
@group(0) @binding(3) var<uniform> parameters: Parameters;
@compute @workgroup_size(${INDEX_SELECTION_WORKGROUP_SIZE})
${entry.signature}
  let slot = ${entry.index};
  if slot >= parameters.count { return; }
  let original = input_order[slot];
  let key = keys[original];
  let run = slot / parameters.width;
  let start = run * parameters.width;
  let peer = (run ^ 1u) * parameters.width;
  let pair_start = min(start, peer);
  var low = peer;
  var high = min(peer + parameters.width, parameters.count);
  // An absent final partner contributes zero. The original position breaks ties
  // so every member of either run has a distinct merge destination.
  while low < high {
    let middle = low + (high - low) / 2u;
    let candidate = input_order[middle];
    let other_key = keys[candidate];
    if other_key < key || (other_key == key && candidate < original) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  output_order[pair_start + (slot - start) + (low - peer)] = original;
}
`;
}

export function indexGradientFoldSource(layout: LinearDispatchLayout): string {
  const entry = invocationEntry(layout, INDEX_SELECTION_WORKGROUP_SIZE);
  return `
${WEBGPU_ADDITION_ARITHMETIC_SOURCE}
struct Parameters { bound: u32, count: u32, inner: u32, elements: u32 }
@group(0) @binding(0) var<storage, read> keys: array<u32>;
@group(0) @binding(1) var<storage, read> order: array<u32>;
@group(0) @binding(2) var<storage, read> seed: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@group(0) @binding(4) var<uniform> parameters: Parameters;
@compute @workgroup_size(${INDEX_SELECTION_WORKGROUP_SIZE})
${entry.signature}
  let element = ${entry.index};
  if element >= parameters.elements { return; }
  let lane = element % parameters.inner;
  let row = element / parameters.inner;
  let block = row / parameters.count;
  let first = row % parameters.count;
  let key = keys[order[first]];
  if key == 0xffffffffu { return; }
  if first != 0u {
    if keys[order[first - 1u]] == key { return; }
  }
  var result = 0u;
  var slot = first;
  while slot < parameters.count {
    let original = order[slot];
    if keys[original] != key { break; }
    let source = (block * parameters.count + original) * parameters.inner + lane;
    result = add_binary32(result, seed[source]);
    slot += 1u;
  }
  output[(block * parameters.bound + key) * parameters.inner + lane] = result;
}
`;
}
