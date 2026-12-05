import type { TensorDType } from "../../../shared/tensor-dtype.js";
import { BFLOAT16_NARROW_SOURCE } from "./bfloat16.js";
import { BINARY16_NARROW_SOURCE } from "./half.js";
import { PACKED16_LANE_SOURCE } from "./packed-words.js";

const widenHalf = `
fn widen_binary16(bits: u32) -> u32 {
  let sign = (bits & 0x8000u) << 16u;
  let exponent = (bits >> 10u) & 31u;
  let fraction = bits & 1023u;
  if exponent == 31u { return sign | 0x7f800000u | (fraction << 13u); }
  if exponent != 0u { return sign | ((exponent + 112u) << 23u) | (fraction << 13u); }
  if fraction == 0u { return sign; }
  let shift = 10u - firstLeadingBit(fraction);
  return sign | ((113u - shift) << 23u) | (((fraction << shift) & 1023u) << 13u);
}
`;

// One conversion from two exact signed limbs to binary32, with one ties-even round.
const widenInteger = `
fn signed32(word: u32) -> vec2<u32> {
  return vec2<u32>(word, select(0u, 0xffffffffu, (word & 0x80000000u) != 0u));
}

fn integer_to_binary32(words: vec2<u32>) -> u32 {
  let negative = (words.y & 0x80000000u) != 0u;
  var magnitude = words;
  if negative {
    magnitude.x = ~words.x + 1u;
    magnitude.y = ~words.y + u32(magnitude.x == 0u);
  }
  if (magnitude.x | magnitude.y) == 0u { return 0u; }
  var leading = firstLeadingBit(magnitude.x);
  if magnitude.y != 0u { leading = 32u + firstLeadingBit(magnitude.y); }
  let sign = words.y & 0x80000000u;
  if leading <= 23u { return sign | (((leading + 126u) << 23u) + (magnitude.x << (23u - leading))); }
  // The hidden bit must carry into the exponent, including after rounding.
  let distance = leading - 23u;
  var mantissa: u32;
  var discarded: u32;
  var halfway: u32;
  var sticky = false;
  if distance < 32u {
    mantissa = (magnitude.x >> distance) | (magnitude.y << (32u - distance));
    discarded = magnitude.x & ((1u << distance) - 1u);
    halfway = 1u << (distance - 1u);
  } else if distance == 32u {
    mantissa = magnitude.y;
    discarded = magnitude.x;
    halfway = 0x80000000u;
  } else {
    let high_distance = distance - 32u;
    mantissa = magnitude.y >> high_distance;
    discarded = magnitude.y & ((1u << high_distance) - 1u);
    halfway = 1u << (high_distance - 1u);
    sticky = magnitude.x != 0u;
  }
  mantissa += u32(discarded > halfway || (discarded == halfway && (sticky || (mantissa & 1u) != 0u)));
  return sign | (((leading + 126u) << 23u) + mantissa);
}
`;

export class ShaderTensorFormats {
  readonly #sources = new Set<string>();

  read(binding: string, address: string, dtype: TensorDType, common: TensorDType): string {
    return this.convert(this.#readWord(binding, address, dtype), dtype, common);
  }

  transfer(binding: string, address: string, dtype: TensorDType, target: TensorDType): string {
    const raw = this.#readWord(binding, address, dtype);
    if (dtype === target) return raw;
    if (target === "int32") return dtype === "int64" ? `(${raw}).x` : raw;
    if (target === "int64") return this.convert(raw, dtype, target);
    const bits = this.#float32(raw, dtype);
    if (target === "float16") {
      this.#sources.add(BINARY16_NARROW_SOURCE);
      return `narrow_binary16(${bits})`;
    }
    if (target === "bfloat16") {
      this.#sources.add(BFLOAT16_NARROW_SOURCE);
      return `narrow_bfloat(${bits})`;
    }
    return bits;
  }

  #readWord(binding: string, address: string, dtype: TensorDType): string {
    let raw: string;
    if (dtype === "bool") raw = `((${binding}[${address} / 4u] >> ((${address} & 3u) * 8u)) & 0xffu)`;
    else if (dtype === "float16" || dtype === "bfloat16") {
      this.#sources.add(PACKED16_LANE_SOURCE);
      raw = `packed16_lane(${binding}[${address} / 2u], ${address})`;
    } else if (dtype === "int64") {
      raw = `vec2<u32>(${binding}[2u * ${address}], ${binding}[2u * ${address} + 1u])`;
    } else raw = `${binding}[${address}]`;
    return raw;
  }

  scalar(common: TensorDType): string {
    const raw = common === "int64" ? "vec2<u32>(geometry[3], geometry[4])" : "geometry[3]";
    return this.convert(raw, common, common);
  }

  convert(value: string, source: TensorDType, common: TensorDType): string {
    if (common === "bool") return value;
    if (common === "int32") return source === "int64" ? `bitcast<i32>((${value}).x)` : `bitcast<i32>(${value})`;
    if (common === "int64") {
      if (source === "int64") return value;
      this.#sources.add(widenInteger);
      return `signed32(${value})`;
    }
    const bits = this.#float32(value, source);
    if (common === source || common === "float32" || source === "bool") return bits;
    if (common === "float16") {
      this.#sources.add(BINARY16_NARROW_SOURCE);
      this.#sources.add(widenHalf);
      return `widen_binary16(narrow_binary16(${bits}))`;
    }
    this.#sources.add(BFLOAT16_NARROW_SOURCE);
    return `(narrow_bfloat(${bits}) << 16u)`;
  }

  #float32(value: string, source: TensorDType): string {
    if (source === "float32") return value;
    if (source === "bool") return `select(0u, 0x3f800000u, ${value} != 0u)`;
    if (source === "float16") {
      this.#sources.add(widenHalf);
      return `widen_binary16(${value})`;
    }
    if (source === "bfloat16") return `(${value} << 16u)`;
    this.#sources.add(widenInteger);
    return source === "int64" ? `integer_to_binary32(${value})` : `integer_to_binary32(signed32(${value}))`;
  }

  source(): string { return [...this.#sources].join(""); }
}
