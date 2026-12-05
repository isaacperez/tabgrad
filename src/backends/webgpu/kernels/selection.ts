import { invocationEntry, type LinearDispatchLayout } from "../linear-dispatch.js";
import { pointwiseElementIndices, WEBGPU_POINTWISE_WORKGROUP_SIZE } from "./broadcast.js";
import { BOOL_VALUES_PER_WORD } from "./packed-words.js";
import { ShaderTensorFormats } from "./typed-conversion.js";
import type { TypedSelection } from "../../../execution/selection.js";
import { tensorDType } from "../../../shared/tensor-dtype.js";

function selectionSource(broadcast: boolean, layout: LinearDispatchLayout, whenTrue?: boolean, compact = false): string {
  const entry = invocationEntry(layout, WEBGPU_POINTWISE_WORKGROUP_SIZE);
  const forward = whenTrue === undefined;
  const arity = forward ? 3 : 2;
  const choose = forward
    ? "select(right[indices.z], left[indices.y], mask_is_true)"
    : `select(0u, ${compact ? "(left[indices.y / 2u] >> ((indices.y & 1u) * 16u)) & 0xffffu" : "left[indices.y]"}, ${whenTrue ? "mask_is_true" : "!mask_is_true"})`;
  const mask = `
  ${pointwiseElementIndices(broadcast, arity)}
  let lane = indices.x % ${BOOL_VALUES_PER_WORD}u;
  let mask_is_true = ((mask[indices.x / ${BOOL_VALUES_PER_WORD}u] >> (lane * 8u)) & 0xffu) != 0u;`;
  const calculate = compact ? `
  let first = index * 2u;
  if first >= geometry[1] { return; }
  var packed = selected(first);
  if first + 1u < geometry[1] { packed |= selected(first + 1u) << 16u; }
  output[index] = packed;` : `
  if index >= geometry[1] { return; }
  ${mask}
  output[index] = ${choose};`;
  return `
@group(0) @binding(0) var<storage, read> mask: array<u32>;
@group(0) @binding(1) var<storage, read> left: array<u32>;
${forward ? "@group(0) @binding(2) var<storage, read> right: array<u32>;" : ""}
@group(0) @binding(${arity}) var<storage, read_write> output: array<u32>;
@group(0) @binding(${arity + 1}) var<storage, read> geometry: array<u32>;

${compact ? `fn selected(index: u32) -> u32 { ${mask} return ${choose}; }` : ""}
@compute @workgroup_size(${WEBGPU_POINTWISE_WORKGROUP_SIZE})
${entry.signature}
  let index = ${entry.index};${calculate}
}
`;
}

export function createSelectionSource(broadcast: boolean, layout: LinearDispatchLayout): string {
  return selectionSource(broadcast, layout);
}

export function createMaskGradientSource(whenTrue: boolean, compact = false): typeof createSelectionSource {
  return (broadcast, layout) => selectionSource(broadcast, layout, whenTrue, compact);
}

export function createTypedSelectionSource(
  { left, right, common }: TypedSelection, broadcast: boolean, layout: LinearDispatchLayout,
): string {
  const entry = invocationEntry(layout, WEBGPU_POINTWISE_WORKGROUP_SIZE);
  const formats = new ShaderTensorFormats();
  const yes = formats.transfer("left", "indices.y", left, common);
  const no = formats.transfer("right", "indices.z", right, common);
  const width = tensorDType(common).bytesPerElement;
  const lanes = width < 4 ? 4 / width : 1;
  const valueType = width === 8 ? "vec2<u32>" : "u32";
  const store = width === 8
    ? "output[2u * word] = value.x; output[2u * word + 1u] = value.y;"
    : "output[word] = value;";
  const calculate = lanes === 1 ? `let value = selected(word); ${store}` : `
  var packed = 0u;
  for (var lane = 0u; lane < ${lanes}u; lane++) {
    let index = first + lane;
    if index < geometry[1] { packed |= selected(index) << (lane * ${width * 8}u); }
  }
  output[word] = packed;`;
  return `${formats.source()}
@group(0) @binding(0) var<storage, read> mask: array<u32>;
@group(0) @binding(1) var<storage, read> left: array<u32>;
@group(0) @binding(2) var<storage, read> right: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@group(0) @binding(4) var<storage, read> geometry: array<u32>;

fn selected(index: u32) -> ${valueType} {
  ${pointwiseElementIndices(broadcast, 3)}
  let lane = indices.x % ${BOOL_VALUES_PER_WORD}u;
  if ((mask[indices.x / ${BOOL_VALUES_PER_WORD}u] >> (lane * 8u)) & 0xffu) != 0u { return ${yes}; }
  return ${no};
}

@compute @workgroup_size(${WEBGPU_POINTWISE_WORKGROUP_SIZE})
${entry.signature}
  let word = ${entry.index};
  let first = word * ${lanes}u;
  if first >= geometry[1] { return; }
  ${calculate}
}
`;
}
