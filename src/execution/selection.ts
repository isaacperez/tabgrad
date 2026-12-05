import { promotePair, tensorPromotionOperand, tensorPromotionSignatures } from "./dtype-promotion.js";
import { tensorDType, type TensorDType } from "../shared/tensor-dtype.js";
import { TabgradError } from "../shared/errors.js";
import { encodeScalar, type decodeScalar } from "./wrapped-scalar.js";
import { hostTensorPayload, type HostTensorPayload } from "./tensor-payload.js";

type Operand = Parameters<typeof tensorPromotionOperand>[0];
export type TypedSelectionKind = `where-typed-${TensorDType}-${TensorDType}-${TensorDType}`;

function typedKind(left: TensorDType, right: TensorDType, common: TensorDType): TypedSelectionKind {
  return `where-typed-${left}-${right}-${common}`;
}

export interface TypedSelection {
  readonly left: TensorDType;
  readonly right: TensorDType;
  readonly common: TensorDType;
}

const selections = new Map<TypedSelectionKind, TypedSelection>();
for (const operands of tensorPromotionSignatures()) {
  const { left, right, common } = operands;
  if (left !== "float32" || right !== "float32") selections.set(typedKind(left, right, common), Object.freeze(operands));
}

export const TYPED_SELECTIONS = Object.freeze([...selections.keys()]);

export function typedSelection(kind: string): TypedSelection | undefined {
  return selections.get(kind as TypedSelectionKind);
}

export function selectionKind(left: Operand, right: Operand): "where-f32" | TypedSelectionKind {
  if (left.dtype === "float32" && right.dtype === "float32") return "where-f32";
  return typedKind(left.dtype, right.dtype, promotePair(tensorPromotionOperand(left), tensorPromotionOperand(right)));
}

export type WrappedSelectionOperand = ReturnType<typeof decodeScalar>;

export function selectionScalarType(left: Operand | WrappedSelectionOperand, right: Operand | WrappedSelectionOperand): TensorDType {
  const l = "value" in left ? left : tensorPromotionOperand(left);
  const r = "value" in right ? right : tensorPromotionOperand(right);
  const dtype = promotePair(l, r);
  if ((("unsigned" in l && l.unsigned) || ("unsigned" in r && r.unsigned))
    && !tensorDType(dtype).properties.is_floating_point) {
    throw new TabgradError("UNSUPPORTED_DTYPE", "Selection requires a supported scalar result without integer overflow.");
  }
  return dtype;
}

export function selectionScalarPayload(scalar: WrappedSelectionOperand, dtype: TensorDType): HostTensorPayload {
  if (dtype === "int32" && (scalar.value < -2_147_483_648 || scalar.value > 2_147_483_647)) {
    throw new TabgradError("UNSUPPORTED_DTYPE", "Selection scalar cannot be represented as int32.");
  }
  if (dtype === "float32" && typeof scalar.value === "number" && Number.isFinite(scalar.value)
    && Math.abs(scalar.value) > 3.4028234663852886e38) {
    throw new TabgradError("UNSUPPORTED_DTYPE", "Selection scalar cannot be represented as float32.");
  }
  const [low, high] = encodeScalar(dtype, scalar.value);
  const width = tensorDType(dtype).bytesPerElement;
  const bytes = new Uint8Array(width);
  const view = new DataView(bytes.buffer);
  if (width === 1) view.setUint8(0, low);
  else if (width === 2) view.setUint16(0, low, true);
  else {
    view.setUint32(0, low, true);
    if (width === 8) view.setUint32(4, high, true);
  }
  return hostTensorPayload(dtype, 1, bytes);
}
