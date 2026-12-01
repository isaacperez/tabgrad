import { cooperativeEntry, type LinearDispatchLayout } from "../linear-dispatch.js";
import { PACKED16_LANE_SOURCE } from "./packed-words.js";

export const ARGMAX_WORKGROUP_SIZE = 64;
export const ARGMAX_GROUP_TERMS = 256;
export const ARGMAX_PARTIAL_BYTES = 12;
export const ARGMAX_PARAMETERS_BYTES = 32;

const floatKey = `
fn float_key(word: u32, sign: u32, infinity: u32) -> u32 {
  let magnitude = word & (sign - 1u);
  if (magnitude == 0u) { return sign; }
  if (magnitude > infinity) { return 0xffffffffu; }
  return select(word ^ sign, word ^ (sign | (sign - 1u)), (word & sign) != 0u);
}
`;

const packedLane = "packed16_lane(source[address / 2u], address)";
const candidateByType = {
  float32: "Candidate(float_key(source[address], 0x80000000u, 0x7f800000u), 0u, term)",
  float16: `Candidate(float_key(${packedLane}, 0x8000u, 0x7c00u), 0u, term)`,
  bfloat16: `Candidate(float_key(${packedLane}, 0x8000u, 0x7f80u), 0u, term)`,
  int32: "Candidate(source[address] ^ 0x80000000u, 0u, term)",
  int64: "Candidate(source[2u * address], source[2u * address + 1u] ^ 0x80000000u, term)",
};

export function argmaxSource(dtype: keyof typeof candidateByType, layout: LinearDispatchLayout): string {
  const entry = cooperativeEntry(layout, 1, "parameters.workgroups");
  const packed = dtype === "float16" || dtype === "bfloat16";
  const floating = dtype === "float32" || packed;
  const compareHigh = dtype === "int64" ? "if (a.high != b.high) { return ordering(a.high, b.high); }" : "";
  return `
struct Candidate { low: u32, high: u32, index: u32 }
struct Parameters {
  count: u32, inner: u32, chunks: u32, workgroups: u32,
  partial_input: u32, final_stage: u32, unused0: u32, unused1: u32,
}
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<uniform> parameters: Parameters;
var<workgroup> winners: array<Candidate, ${ARGMAX_WORKGROUP_SIZE}>;
const absent = 0xffffffffu;

fn ordering(a: u32, b: u32) -> i32 {
  return i32(a > b) - i32(a < b);
}
${packed ? PACKED16_LANE_SOURCE : ""}
${floating ? floatKey : ""}
fn compare(a: Candidate, b: Candidate) -> i32 {
  ${compareHigh}
  return ordering(a.low, b.low);
}
fn pick(a: Candidate, b: Candidate) -> Candidate {
  if (b.index == absent) { return a; }
  if (a.index == absent) { return b; }
  let order = compare(a, b);
  if (order < 0 || (order == 0 && b.index < a.index)) { return b; }
  return a;
}

@compute @workgroup_size(${ARGMAX_WORKGROUP_SIZE})
${entry.signature}
  ${entry.guard}
  let group_chunk = ${entry.index};
  let row = group_chunk / parameters.chunks;
  let chunk = group_chunk % parameters.chunks;
  var winner = Candidate(0u, 0u, absent);
  for (var offset = lane; offset < ${ARGMAX_GROUP_TERMS}u; offset += ${ARGMAX_WORKGROUP_SIZE}u) {
    let term = chunk * ${ARGMAX_GROUP_TERMS}u + offset;
    if (term < parameters.count) {
      var candidate: Candidate;
      if (parameters.partial_input == 0u) {
        let address = ((row / parameters.inner) * parameters.count + term) * parameters.inner + row % parameters.inner;
        candidate = ${candidateByType[dtype]};
      } else {
        let address = 3u * (row * parameters.count + term);
        candidate = Candidate(source[address], source[address + 1u], source[address + 2u]);
      }
      winner = pick(winner, candidate);
    }
  }
  winners[lane] = winner;
  for (var stride = ${ARGMAX_WORKGROUP_SIZE / 2}u; stride > 0u; stride /= 2u) {
    workgroupBarrier();
    if (lane < stride) { winners[lane] = pick(winners[lane], winners[lane + stride]); }
  }
  if (lane != 0u) { return; }
  if (parameters.final_stage != 0u) {
    output[row * 2u] = winners[0].index;
    output[row * 2u + 1u] = 0u;
  } else {
    output[group_chunk * 3u] = winners[0].low;
    output[group_chunk * 3u + 1u] = winners[0].high;
    output[group_chunk * 3u + 2u] = winners[0].index;
  }
}
`;
}
