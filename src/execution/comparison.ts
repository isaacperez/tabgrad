import { TENSOR_DTYPES, type TensorDType } from "../shared/tensor-dtype.js";
import { TabgradError } from "../shared/errors.js";
import { encodeBinary16 } from "../shared/binary16.js";
import { encodeBfloat16 } from "../shared/bfloat16.js";
import { promotePair, tensorPromotionOperand } from "./dtype-promotion.js";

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
export type ScalarSource = "bool" | "int64" | "uint64" | "float64";
export type ComparisonWords = readonly [low: number, high: number];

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
const tensorCategories = ["rank-zero", "dimensional"] as const;
for (const left of dtypes) {
  for (const right of dtypes) {
    for (const l of tensorCategories) for (const r of tensorCategories) {
      const common = promotePair({ dtype: left, category: l }, { dtype: right, category: r });
      tensorComparisons.set(tensorKind(left, right, common), Object.freeze({ form: "tensor", left, right, common }));
    }
  }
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

function word(value: number): boolean { return Number.isInteger(value) && value >= 0 && value <= 0xffff_ffff; }

export function comparisonWords(dtype: TensorDType, words: ComparisonWords): ComparisonWords {
  const maxLow = dtype === "bool" ? 1 : TENSOR_DTYPES[dtype].bytesPerElement === 2 ? 0xffff : 0xffff_ffff;
  if (!Array.isArray(words) || words.length !== 2 || !word(words[0]) || words[0] > maxLow
    || !word(words[1]) || (dtype !== "int64" && words[1] !== 0)) {
    throw new TypeError("Scalar comparison requires canonical captured words.");
  }
  return Object.freeze([words[0], words[1]]);
}

const binary32 = new DataView(new ArrayBuffer(4));
function float32Bits(value: number): number {
  binary32.setFloat32(0, value, true);
  return binary32.getUint32(0, true);
}
function exactIntegerToFloat32(value: bigint): number {
  const negative = value < 0n;
  const magnitude = negative ? -value : value;
  const high = Number(magnitude >> 32n);
  const low = Number(magnitude & 0xffff_ffffn);
  const width = high === 0 ? 32 - Math.clz32(low) : 64 - Math.clz32(high);
  const shift = width - 24;
  if (shift <= 0) return Number(value);
  let rounded = magnitude >> BigInt(shift);
  const discarded = magnitude - (rounded << BigInt(shift));
  const halfway = 1n << BigInt(shift - 1);
  if (discarded > halfway || (discarded === halfway && (rounded & 1n) !== 0n)) rounded++;
  return Number(negative ? -rounded : rounded) * 2 ** shift;
}
function encodeScalar(common: TensorDType, value: number | bigint): ComparisonWords {
  if (common === "int64" || common === "int32") {
    const integer = BigInt(value);
    return [Number(BigInt.asUintN(32, integer)), common === "int64" ? Number(BigInt.asUintN(32, integer >> 32n)) : 0];
  }
  if (common === "bool") return [Number(value !== 0 && value !== 0n), 0];
  if (common === "float16") return [encodeBinary16(Number(value)), 0];
  const float = typeof value === "bigint" ? exactIntegerToFloat32(value) : value;
  return [common === "bfloat16" ? encodeBfloat16(float) : float32Bits(float), 0];
}

export function resolveScalarComparison(tensor: TensorOperand, side: ScalarComparison["side"], source: ScalarSource,
  low: number, high: number): { readonly kind: ScalarComparisonKind; readonly words: ComparisonWords } {
  if (side !== "left" && side !== "right") throw new TypeError("Invalid comparison scalar position.");
  let value: number | bigint;
  let dtype: TensorDType;
  if (source === "float64" && typeof low === "number" && high === 0) {
    dtype = "float32";
    value = low;
  } else if (source === "bool" && (low === 0 || low === 1) && high === 0) {
    dtype = "bool";
    value = low;
  } else if ((source === "int64" || source === "uint64") && word(low) && word(high)) {
    if (source === "uint64" && tensor.dtype === "bool") {
      throw new TabgradError("UNSUPPORTED_DTYPE", "Bool cannot promote with an unsigned 64-bit scalar.");
    }
    dtype = "int64";
    const raw = BigInt(high) << 32n | BigInt(low);
    value = source === "int64" ? BigInt.asIntN(64, raw) : raw;
  } else {
    throw new TypeError("Invalid wrapped scalar.");
  }
  const common = promotePair(tensorPromotionOperand(tensor), { dtype, category: "wrapped" });
  return { kind: scalarKind(tensor.dtype, common, side), words: encodeScalar(common, value) };
}

/** Shared with the Wasm comparison exports. The word is a physical reader dispatch key. */
export const COMPARISON_TYPE_CODES: Readonly<Record<TensorDType, number>> =
  Object.freeze({ bool: 0, int32: 1, int64: 2, float16: 3, bfloat16: 4, float32: 5 });
