import type { BroadcastGeometry, ReceivingGeometry } from "../../execution/broadcast-geometry.js";
import { TabgradError } from "../../shared/errors.js";
import { reductionStages, type ReductionStage } from "./reduction-stages.js";
import { gpuStorageCapacityBytes } from "./webgpu-capacity.js";
import { WEBGPU_SUM_GROUP_ELEMENTS, WEBGPU_SUM_PARTIAL_BYTES } from "./kernels/sum.js";

export interface BroadcastDispatchLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
}

function storageBytes(bytes: number, limits: BroadcastDispatchLimits): void {
  if (!Number.isSafeInteger(bytes) || bytes < 0 || Math.max(4, bytes) > gpuStorageCapacityBytes(limits)) {
    throw new TabgradError("RESOURCE_EXHAUSTED", "Broadcast storage exceeds the selected GPU limits.");
  }
}

function word(value: number): number {
  if (!Number.isInteger(value) || value < 0 || value > 0xffff_ffff) throw new TabgradError("RESOURCE_EXHAUSTED", "Broadcast GPU indices exceed u32.");
  return value;
}

export function pointwiseParameters(geometry: BroadcastGeometry, limits: BroadcastDispatchLimits, fixedWidth?: number): Uint32Array {
  const { dimensions, strides } = geometry.execution;
  const axisWords = strides.length + 1;
  const words = 3 + dimensions.length * axisWords;
  storageBytes(words * 4, limits);
  const inner = dimensions.at(-1) ?? 1;
  const width = fixedWidth ?? (inner % 4 === 0 && strides.every(operand => (operand.at(-1) ?? 0) <= 1) ? 4 : 1);
  const result = new Uint32Array(words);
  result.set([dimensions.length, word(geometry.elements), width]);
  dimensions.forEach((dimension, axis) => {
    const start = 3 + axis * axisWords;
    result[start] = word(dimension);
    for (let operand = 0; operand < strides.length; operand++) result[start + 1 + operand] = word(strides[operand]![axis]!);
  });
  return result;
}

export function receivingParameters(projection: ReceivingGeometry, limits: BroadcastDispatchLimits,
  includeExtents = false, cascadeSlots?: number): Uint32Array {
  const nonempty = projection.terms !== 0;
  const groupRank = nonempty ? projection.groupDimensions.length : 0;
  const termRank = nonempty ? projection.termDimensions.length : 0;
  const header = includeExtents ? [word(projection.groups), word(projection.terms), groupRank, termRank] : [groupRank, termRank];
  const geometryWords = header.length + 2 * (groupRank + termRank);
  const words = geometryWords + Number(cascadeSlots !== undefined);
  storageBytes(words * 4, limits);
  const result = new Uint32Array(words);
  result.set(header);
  for (let axis = 0; axis < groupRank; axis++) result.set([word(projection.groupDimensions[axis]!), word(projection.groupStrides[axis]!)], header.length + axis * 2);
  for (let axis = 0; axis < termRank; axis++) result.set([word(projection.termDimensions[axis]!), word(projection.termStrides[axis]!)], header.length + 2 * (groupRank + axis));
  if (cascadeSlots !== undefined) result[geometryWords] = word(cascadeSlots);
  return result;
}

export type ReceivingStage = ReductionStage;

/** Bound every intermediate before enqueuing writes; windows are streamed later. */
export function receivingStages(projection: ReceivingGeometry, limits: BroadcastDispatchLimits): readonly ReceivingStage[] {
  word(projection.groups); word(projection.terms); word(projection.groups * projection.terms);
  if (!Number.isSafeInteger(limits.maxComputeWorkgroupsPerDimension) || limits.maxComputeWorkgroupsPerDimension < 1) {
    throw new TabgradError("RESOURCE_EXHAUSTED", "Receiving reduction requires a GPU workgroup window.");
  }
  return reductionStages(projection.terms, projection.groups, WEBGPU_SUM_GROUP_ELEMENTS, WEBGPU_SUM_PARTIAL_BYTES, limits);
}
