import type { TensorDType } from "../shared/tensor-dtype.js";
import { encodeBinary16 } from "../shared/binary16.js";
import { encodeBfloat16 } from "../shared/bfloat16.js";

export type ScalarSource = "bool" | "int64" | "uint64" | "float64";
export type ScalarWords = readonly [low: number, high: number];

export function word(value: number): boolean { return Number.isInteger(value) && value >= 0 && value <= 0xffff_ffff; }

export function decodeScalar(source: ScalarSource, low: number, high: number) {
  let value: number | bigint;
  let dtype: TensorDType;
  if (source === "float64" && typeof low === "number" && high === 0) {
    dtype = "float32";
    value = low;
  } else if (source === "bool" && (low === 0 || low === 1) && high === 0) {
    dtype = "bool";
    value = low;
  } else if ((source === "int64" || source === "uint64") && word(low) && word(high)) {
    dtype = "int64";
    const raw = BigInt(high) << 32n | BigInt(low);
    value = source === "int64" ? BigInt.asIntN(64, raw) : raw;
  } else {
    throw new TypeError("Invalid wrapped scalar.");
  }
  return { dtype, category: "wrapped" as const, value, unsigned: source === "uint64" };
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
export function encodeScalar(common: TensorDType, value: number | bigint): ScalarWords {
  if (common === "int64" || common === "int32") {
    const integer = BigInt(value);
    return [Number(BigInt.asUintN(32, integer)), common === "int64" ? Number(BigInt.asUintN(32, integer >> 32n)) : 0];
  }
  if (common === "bool") return [Number(value !== 0 && value !== 0n), 0];
  if (common === "float16") return [encodeBinary16(Number(value)), 0];
  const float = typeof value === "bigint" ? exactIntegerToFloat32(value) : value;
  return [common === "bfloat16" ? encodeBfloat16(float) : float32Bits(float), 0];
}
