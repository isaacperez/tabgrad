import { TabgradError } from "../shared/errors.js";
import { tensorByteLength } from "../shared/tensor-dtype.js";
import type { ResidentAllocation } from "./backend.js";
import { domainElements } from "./broadcast-geometry.js";

export const COORDINATE_DTYPE = "int64";

export interface WhereCoordinates {
  readonly count: number;
  readonly axes: readonly ResidentAllocation[];
}

export function coordinateGeometry(shape: readonly number[]) {
  const dimensions = shape.length === 0 ? [1] : shape;
  const elements = domainElements(dimensions);
  if (elements > 0xffff_ffff) {
    throw new TabgradError("RESOURCE_EXHAUSTED", "Coordinate selection exceeds the physical flat-index domain.");
  }
  return { dimensions, elements };
}

/** Empty geometry has no physical dimensions or strides to encode. */
export function coordinateStrides(dimensions: readonly number[]): number[] {
  const strides = new Array<number>(dimensions.length);
  let stride = 1;
  for (let axis = dimensions.length - 1; axis >= 0; axis--) {
    strides[axis] = stride;
    stride *= dimensions[axis]!;
  }
  return strides;
}

export function coordinatePayloadBytes(count: number, elements: number, axes: number, maximumTensorBytes: number): number {
  if (!Number.isSafeInteger(count) || count < 0 || count > elements) {
    throw new TabgradError("BACKEND_STATUS_ERROR", "Coordinate selection returned an invalid match count.", { count, elements });
  }
  const bytes = tensorByteLength(COORDINATE_DTYPE, count);
  if (bytes > maximumTensorBytes || !Number.isSafeInteger(bytes * axes)) {
    throw new TabgradError("RESOURCE_EXHAUSTED", "Coordinate selection exceeds the result storage domain.", {
      count, axes, maximumTensorBytes,
    });
  }
  return bytes;
}
