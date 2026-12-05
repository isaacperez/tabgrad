import { TENSOR_DTYPES, type TensorDType } from "../shared/tensor-dtype.js";
import { TabgradError } from "../shared/errors.js";
import { decodeScalar, encodeScalar, word, type ScalarSource, type ScalarWords } from "./wrapped-scalar.js";
export type { ScalarSource } from "./wrapped-scalar.js";
import { promotePair, tensorPromotionOperand, tensorPromotionSignatures } from "./dtype-promotion.js";

export type TensorComparisonKind = "gt-f32" | `gt-typed-${TensorDType}-${TensorDType}-${TensorDType}`;
export type ScalarComparisonKind = `gt-scalar-${TensorDType}-${TensorDType}-${"left" | "right"}`;
export type ComparisonKind = TensorComparisonKind | ScalarComparisonKind;
export interface TensorComparison {
  readonly form: "tensor";
  readonly left: TensorDType;
  readonly right: TensorDType;
  readonly common: TensorDType;
}
export interface ScalarComparison {
  readonly form: "scalar";
  readonly tensor: TensorDType;
  readonly common: TensorDType;
  readonly side: "left" | "right";
}
export type ComparisonWords = ScalarWords;

type TensorOperand = { readonly dtype: TensorDType; readonly shape: readonly number[] };

function tensorKind(left: TensorDType, right: TensorDType, common: TensorDType): TensorComparisonKind {
  if (left === "float32" && right === "float32") return "gt-f32";
  return `gt-typed-${left}-${right}-${common}`;
}

export function tensorComparisonKind(left: TensorOperand, right: TensorOperand): TensorComparisonKind {
  return tensorKind(left.dtype, right.dtype, promotePair(tensorPromotionOperand(left), tensorPromotionOperand(right)));
}

function scalarKind(tensor: TensorDType, common: TensorDType, side: ScalarComparison["side"]): ScalarComparisonKind {
  return `gt-scalar-${tensor}-${common}-${side}`;
}

const tensorComparisons = new Map<TensorComparisonKind, TensorComparison>();
const scalarComparisons = new Map<ScalarComparisonKind, ScalarComparison>();
const dtypes = Object.keys(TENSOR_DTYPES) as TensorDType[];
for (const { left, right, common } of tensorPromotionSignatures()) {
  tensorComparisons.set(tensorKind(left, right, common), Object.freeze({ form: "tensor", left, right, common }));
}
for (const left of dtypes) {
  for (const dtype of ["bool", "int64", "float32"] as const) {
    const common = promotePair({ dtype: left, category: "dimensional" }, { dtype, category: "wrapped" });
    for (const side of ["left", "right"] as const) {
      scalarComparisons.set(scalarKind(left, common, side), Object.freeze({ form: "scalar", tensor: left, common, side }));
    }
  }
}

export const TENSOR_COMPARISONS: readonly TensorComparisonKind[] = Object.freeze([...tensorComparisons.keys()]);
export const SCALAR_COMPARISONS: readonly ScalarComparisonKind[] = Object.freeze([...scalarComparisons.keys()]);
export function tensorComparison(kind: TensorComparisonKind): TensorComparison;
export function tensorComparison(kind: string): TensorComparison | undefined;
export function tensorComparison(kind: string): TensorComparison | undefined {
  return tensorComparisons.get(kind as TensorComparisonKind);
}
export function scalarComparison(kind: ScalarComparisonKind): ScalarComparison;
export function scalarComparison(kind: string): ScalarComparison | undefined;
export function scalarComparison(kind: string): ScalarComparison | undefined {
  return scalarComparisons.get(kind as ScalarComparisonKind);
}

export function comparisonWords(dtype: TensorDType, words: ComparisonWords): ComparisonWords {
  const maxLow = dtype === "bool" ? 1 : TENSOR_DTYPES[dtype].bytesPerElement === 2 ? 0xffff : 0xffff_ffff;
  if (!Array.isArray(words) || words.length !== 2 || !word(words[0]) || words[0] > maxLow
    || !word(words[1]) || (dtype !== "int64" && words[1] !== 0)) {
    throw new TypeError("Scalar comparison requires canonical captured words.");
  }
  return Object.freeze([words[0], words[1]]);
}

export function resolveScalarComparison(tensor: TensorOperand, side: ScalarComparison["side"], source: ScalarSource,
  low: number, high: number): { readonly kind: ScalarComparisonKind; readonly words: ComparisonWords } {
  if (side !== "left" && side !== "right") throw new TypeError("Invalid comparison scalar position.");
  const scalar = decodeScalar(source, low, high);
  if (scalar.unsigned && tensor.dtype === "bool") {
    throw new TabgradError("UNSUPPORTED_DTYPE", "Bool cannot promote with an unsigned 64-bit scalar.");
  }
  const common = promotePair(tensorPromotionOperand(tensor), scalar);
  return { kind: scalarKind(tensor.dtype, common, side), words: encodeScalar(common, scalar.value) };
}

/** Shared with the Wasm comparison exports. The word is a physical reader dispatch key. */
export const COMPARISON_TYPE_CODES: Readonly<Record<TensorDType, number>> =
  Object.freeze({ bool: 0, int32: 1, int64: 2, float16: 3, bfloat16: 4, float32: 5 });
