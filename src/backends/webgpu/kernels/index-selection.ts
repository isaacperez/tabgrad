import { invocationEntry, type LinearDispatchLayout } from "../linear-dispatch.js";

export const INDEX_SELECTION_WORKGROUP_SIZE = 64;
export const INDEX_SELECTION_PARAMETERS_BYTES = 32;
export const INDEX_SELECTION_VALID = 0xffff_ffff;

export function readSignedIndex(indexWords: 1 | 2): string {
  const readHigh = indexWords === 1 ? "select(0u, 0xffffffffu, (low & 0x80000000u) != 0u)"
    : "indices[index_position * 2u + 1u]";
  return `
  let low = indices[index_position * ${indexWords}u];
  let high = ${readHigh};
  let valid = (high & 0x80000000u) == 0u && (high < parameters.bound_high
    || (high == parameters.bound_high && low < parameters.bound_low));
  `;
}

export type IndexSelectionElementWidth = 1 | 2 | 4 | 8;

export function indexSelectionSource(dataWidth: IndexSelectionElementWidth, indexWords: 1 | 2, layout: LinearDispatchLayout): string {
  const entry = invocationEntry(layout, INDEX_SELECTION_WORKGROUP_SIZE);
  const copy = dataWidth === 4 ? "output[element] = source[address];" : `
  output[element * 2u] = source[address * 2u];
  output[element * 2u + 1u] = source[address * 2u + 1u];`;
  return `
struct Parameters {
  bound_low: u32, bound_high: u32, count: u32, inner: u32,
  elements: u32, computation: u32, unused0: u32, unused1: u32,
}
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<storage, read_write> status: atomic<u32>;
@group(0) @binding(4) var<uniform> parameters: Parameters;

${dataWidth === 1 || dataWidth === 2 ? packedSelectionEntry(dataWidth, indexWords, entry) : `
@compute @workgroup_size(${INDEX_SELECTION_WORKGROUP_SIZE})
${entry.signature}
  let element = ${entry.index};
  let bounds_only = parameters.elements == 0u;
  if element >= select(parameters.elements, parameters.count, bounds_only) { return; }
  var index_position = element;
  if !bounds_only { index_position = (element / parameters.inner) % parameters.count; }
  ${readSignedIndex(indexWords)}
  if !valid {
    if bounds_only || (element / parameters.inner < parameters.count && element % parameters.inner == 0u) {
      atomicMin(&status, parameters.computation);
    }
    return;
  }
  if bounds_only { return; }
  let block = (element / parameters.inner) / parameters.count;
  let address = (block * parameters.bound_low + low) * parameters.inner + element % parameters.inner;
  ${copy}
}
`}
`;
}

function packedSelectionEntry(dataWidth: 1 | 2, indexWords: 1 | 2,
  entry: ReturnType<typeof invocationEntry>): string {
  const lanes = 4 / dataWidth, laneBits = dataWidth * 8;
  return `
@compute @workgroup_size(${INDEX_SELECTION_WORKGROUP_SIZE})
${entry.signature}
  let word = ${entry.index};
  let first = word * ${lanes}u;
  let bounds_only = parameters.elements == 0u;
  let extent = select(parameters.elements, parameters.count, bounds_only);
  if first >= extent { return; }
  var packed = 0u;
  for (var lane = 0u; lane < ${lanes}u; lane++) {
    let element = first + lane;
    if element >= extent { break; }
    var index_position = element;
    if !bounds_only { index_position = (element / parameters.inner) % parameters.count; }
    ${readSignedIndex(indexWords)}
    if !valid {
      if bounds_only || (element / parameters.inner < parameters.count && element % parameters.inner == 0u) {
        atomicMin(&status, parameters.computation);
      }
      continue;
    }
    if !bounds_only {
      let block = (element / parameters.inner) / parameters.count;
      let address = (block * parameters.bound_low + low) * parameters.inner + element % parameters.inner;
      let value = (source[address / ${lanes}u] >> ((address % ${lanes}u) * ${laneBits}u)) & ${(2 ** laneBits) - 1}u;
      packed |= value << (lane * ${laneBits}u);
    }
  }
  if !bounds_only { output[word] = packed; }
}
`;
}
