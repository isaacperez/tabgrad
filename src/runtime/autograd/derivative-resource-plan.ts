import { tensorElementCount } from "../tensor-shape.js";
import { TabgradError } from "../../shared/errors.js";
import { pointwiseBackingBytes, pointwiseReceivingOwners } from "./pointwise-derivative.js";
import type { DerivativePlan } from "./derivative-history.js";
import type { DerivativeCapturePolicy } from "./derivative-resources.js";
import { tensorByteLength, type TensorDType } from "../../shared/tensor-dtype.js";

function alignedBytes(dtype: TensorDType, elements: number): number {
  return Math.ceil(tensorByteLength(dtype, elements) / 4) * 4;
}

export interface DerivativeResourceDemand {
  readonly ownerSlots: number;
  readonly backingBytes: number;
}

/** Compose local proof-bearing demand with shared topology and policy floors. */
export function planDerivativeResources<Value>(
  plan: DerivativePlan<Value>, effects: number, captures: DerivativeCapturePolicy,
): DerivativeResourceDemand {
  let nodeBytes = 0, edgeBytes = 0, edges = 0;
  let localOwners = 0, receivingOwners = 0, excessBytes = 0;
  for (const node of plan.order) {
    const elements = tensorElementCount(node.shape);
    const bytes = alignedBytes(node.dtype, elements);
    nodeBytes += bytes;
    for (let position = 0; position < node.inputs.length; position += 1) {
      const input = node.inputs[position]!;
      if (input === null || !plan.needed.has(input)) continue;
      const receiverElements = tensorElementCount(input.shape);
      const receiverBytes = alignedBytes(input.dtype, receiverElements);
      const resources = node.recipe!.resources;
      const pointwise = node.recipe!.pointwise;
      edges += 1;
      edgeBytes += receiverBytes;
      localOwners += resources.localOwners;
      let backingBytes = resources.localBackings * alignedBytes(node.dtype, receiverElements);
      let contributionDtype = node.dtype;
      if (pointwise !== undefined) {
        const projection = pointwise.receivers[position]!;
        receivingOwners += pointwiseReceivingOwners(projection, captures);
        const reduces = !projection.exact && (node.dtype === "float32" || elements !== receiverElements);
        backingBytes = pointwiseBackingBytes(resources, projection, bytes, reduces ? alignedBytes("float32", receiverElements) : 0);
        if (reduces) contributionDtype = "float32";
      }
      if (contributionDtype !== input.dtype) {
        receivingOwners += captures.receivingOwners;
        // The shared edge reserves the receiver after conversion. The source
        // contribution must coexist with it, including a borrowed exact alias.
        backingBytes = Math.max(backingBytes, alignedBytes(contributionDtype, receiverElements)) + receiverBytes;
      }
      // The shared edge bound already pays for one receiver-sized contribution.
      excessBytes += Math.max(0, backingBytes - receiverBytes);
    }
  }
  const count = plan.order.length;
  if (count === 0) return { ownerSlots: 0, backingBytes: 0 };
  const combines = edges - count + 1;
  const output = plan.order.at(-1)!;
  const outputBytes = alignedBytes(output.dtype, tensorElementCount(output.shape));
  // Current A<=4L, L<=2(M-1), C=L-M+1 and E<=M imply A+4C+8E<=20M.
  // The floor preserves those admissions; actual topology covers new arities.
  const ownerSlots = Math.max(count * 20, localOwners + combines * 4 + effects * 8) + receivingOwners;
  const backingBytes = Math.max(nodeBytes * 5, edgeBytes * 2 + outputBytes) + excessBytes;
  if (combines < 0 || !Number.isSafeInteger(effects) || effects < 0 || effects > count
    || !Number.isSafeInteger(ownerSlots) || !Number.isSafeInteger(backingBytes)) {
    throw new TabgradError("RESOURCE_EXHAUSTED", "Derivative resource demand exceeds safe accounting.");
  }
  return { ownerSlots, backingBytes };
}
