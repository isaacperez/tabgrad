import { SCALAR_COMPARISONS, TENSOR_COMPARISONS, scalarComparison, tensorComparison } from "../../execution/comparison.js";
import type { ComputationKind } from "../../execution/operation-contracts.js";
import { GRADIENT_CASTS, gradientCast } from "../../execution/gradient-types.js";
import { TYPED_SELECTIONS, typedSelection } from "../../execution/selection.js";
import type { TensorDType } from "../../shared/tensor-dtype.js";

export const CPU_ABI_VERSION = 1;
export const CPU_MODULE_VERSION = 23;

/** Physical reader keys shared with the Wasm ABI. */
export const CPU_DTYPE_CODES: Readonly<Record<TensorDType, number>> =
  Object.freeze({ bool: 0, int32: 1, int64: 2, float16: 3, bfloat16: 4, float32: 5 });

interface Capability {
  readonly name: string;
  readonly bit: number;
}

interface KernelSymbol<Name extends string = string, Arity extends number = number> {
  readonly name: Name;
  readonly arity: Arity;
  readonly capability: Capability;
}

const ABI_ARITY = Object.freeze({ pointwise: 4, broadcast: 5, ternaryPointwise: 5, ternaryBroadcast: 6, inputLength: 3, outputLength: 3,
  coefficient: 5, matrix: 7, receiving: 4, axisReduction: 5, indexSelection: 8, indexSelectionGradient: 8,
  typedComparison: 6, scalarComparison: 6, gradientCast: 4, typedSelection: 7, packedIndexGradient: 9,
  coordinateCount: 3, coordinateScatter: 6 } as const);
type PointwiseLayout = "pointwise" | "ternaryPointwise";
type SingleLayout = Exclude<keyof typeof ABI_ARITY, PointwiseLayout | "broadcast" | "ternaryBroadcast">;

export type CpuKernelDeclaration =
  | { readonly layout: PointwiseLayout; readonly dense: KernelSymbol; readonly broadcast: KernelSymbol }
  | { readonly layout: SingleLayout; readonly symbol: KernelSymbol };

function capability(name: string, bit: number): Capability { return Object.freeze({ name, bit }); }

function symbol<Name extends string, Layout extends keyof typeof ABI_ARITY>(name: Name, layout: Layout, capability: Capability)
  : KernelSymbol<Name, (typeof ABI_ARITY)[Layout]> {
  return Object.freeze({ name, arity: ABI_ARITY[layout], capability });
}

function pointwise<Dense extends string, Broadcast extends string>(denseName: Dense, denseCapability: Capability,
  broadcastName: Broadcast, broadcastCapability: Capability) {
  return Object.freeze({ layout: "pointwise" as const, dense: symbol(denseName, "pointwise", denseCapability),
    broadcast: symbol(broadcastName, "broadcast", broadcastCapability) });
}

function kernel<Layout extends SingleLayout, Name extends string>(layout: Layout, name: Name, required: Capability) {
  return Object.freeze({ layout, symbol: symbol(name, layout, required) });
}

const BROADCAST_FLOAT32 = capability("broadcast-f32", 64);
const POINTWISE_FLOAT16 = capability("pointwise-f16", 256);
const POINTWISE_BFLOAT16 = capability("pointwise-bf16", 2048);
const POINTWISE_GT = capability("gt-f32", 16384);
const POINTWISE_WHERE = capability("where-f32", 32768);
const ARGMAX = capability("argmax", 65536);
const INDEX_SELECTION = capability("index-selection", 131072);
const INDEX_SELECTION_GRADIENT = capability("index-selection-gradient", 262144);
const TYPED_COMPARISON = capability("typed-comparison", 524288);
const TYPED_GRADIENT = capability("typed-gradient", 1048576);
const TYPED_SELECTION = capability("typed-selection", 2097152);
const PACKED_INDEX_SELECTION = capability("packed-index-selection", 4194304);
const WHERE_COORDINATES = capability("where-coordinates", 8388608);
const coordinateCount = kernel("coordinateCount", "tabgrad_coordinate_count", WHERE_COORDINATES);
const coordinateScatter = kernel("coordinateScatter", "tabgrad_coordinate_scatter", WHERE_COORDINATES);
const typedSelectionKernel = kernel("typedSelection", "tabgrad_where_typed", TYPED_SELECTION);
const gradientCastKernel = kernel("gradientCast", "tabgrad_gradient_cast", TYPED_GRADIENT);
const typedComparisonKernel = kernel("typedComparison", "tabgrad_gt_typed", TYPED_COMPARISON);
const scalarComparisonKernel = kernel("scalarComparison", "tabgrad_gt_scalar", TYPED_COMPARISON);
const selectU32I32 = kernel("indexSelection", "tabgrad_index_select_u32_i32", INDEX_SELECTION);
const selectU32I64 = kernel("indexSelection", "tabgrad_index_select_u32_i64", INDEX_SELECTION);
const selectU64I32 = kernel("indexSelection", "tabgrad_index_select_u64_i32", INDEX_SELECTION);
const selectU64I64 = kernel("indexSelection", "tabgrad_index_select_u64_i64", INDEX_SELECTION);
const selectU8I32 = kernel("indexSelection", "tabgrad_index_select_u8_i32", PACKED_INDEX_SELECTION);
const selectU8I64 = kernel("indexSelection", "tabgrad_index_select_u8_i64", PACKED_INDEX_SELECTION);
const selectU16I32 = kernel("indexSelection", "tabgrad_index_select_u16_i32", PACKED_INDEX_SELECTION);
const selectU16I64 = kernel("indexSelection", "tabgrad_index_select_u16_i64", PACKED_INDEX_SELECTION);
const whereThen16 = pointwise("tabgrad_where_then_gradient_u16", TYPED_SELECTION,
  "tabgrad_broadcast_where_then_gradient_u16", TYPED_SELECTION);
const whereElse16 = pointwise("tabgrad_where_else_gradient_u16", TYPED_SELECTION,
  "tabgrad_broadcast_where_else_gradient_u16", TYPED_SELECTION);

// Every CPU specialization declares its external symbols and calling layout here.
const declarations = Object.freeze({
  "add-f32": pointwise("tabgrad_add_f32", capability("add-f32", 1), "tabgrad_broadcast_add_f32", BROADCAST_FLOAT32),
  "add-alpha-f32": kernel("coefficient", "tabgrad_add_alpha_f32", capability("add-alpha-f32", 16)),
  "mul-f32": pointwise("tabgrad_mul_f32", capability("mul-f32", 4), "tabgrad_broadcast_mul_f32", BROADCAST_FLOAT32),
  "sum-f32": kernel("inputLength", "tabgrad_sum_f32", capability("sum-f32", 2)),
  "expand-f32": kernel("outputLength", "tabgrad_expand_f32", capability("expand-f32", 8)),
  "matmul-f32": kernel("matrix", "tabgrad_matmul_f32", capability("matmul-f32", 32)),
  "reduce-f32": kernel("receiving", "tabgrad_receive_f32", capability("reduce-f32", 128)),
  "reduce-ordered-f32": kernel("receiving", "tabgrad_receive_ordered_f32", TYPED_SELECTION),
  "reduce-ordered-f16": kernel("receiving", "tabgrad_receive_ordered_f16", TYPED_SELECTION),
  "reduce-ordered-bf16": kernel("receiving", "tabgrad_receive_ordered_bf16", TYPED_SELECTION),
  "add-f16": pointwise("tabgrad_add_f16", POINTWISE_FLOAT16, "tabgrad_broadcast_add_f16", POINTWISE_FLOAT16),
  "mul-f16": pointwise("tabgrad_mul_f16", POINTWISE_FLOAT16, "tabgrad_broadcast_mul_f16", POINTWISE_FLOAT16),
  "sum-f16": kernel("inputLength", "tabgrad_sum_f16", capability("sum-f16", 512)),
  "matmul-f16": kernel("matrix", "tabgrad_matmul_f16", capability("matmul-f16", 1024)),
  "add-bf16": pointwise("tabgrad_add_bf16", POINTWISE_BFLOAT16, "tabgrad_broadcast_add_bf16", POINTWISE_BFLOAT16),
  "mul-bf16": pointwise("tabgrad_mul_bf16", POINTWISE_BFLOAT16, "tabgrad_broadcast_mul_bf16", POINTWISE_BFLOAT16),
  "gt-f32": pointwise("tabgrad_gt_f32", POINTWISE_GT, "tabgrad_broadcast_gt_f32", POINTWISE_GT),
  "where-f32": Object.freeze({ layout: "ternaryPointwise", dense: symbol("tabgrad_where_f32", "ternaryPointwise", POINTWISE_WHERE),
    broadcast: symbol("tabgrad_broadcast_where_f32", "ternaryBroadcast", POINTWISE_WHERE) }),
  "where-then-gradient-f32": pointwise("tabgrad_where_then_gradient_f32", POINTWISE_WHERE,
    "tabgrad_broadcast_where_then_gradient_f32", POINTWISE_WHERE),
  "where-else-gradient-f32": pointwise("tabgrad_where_else_gradient_f32", POINTWISE_WHERE,
    "tabgrad_broadcast_where_else_gradient_f32", POINTWISE_WHERE),
  "where-then-gradient-f16": whereThen16,
  "where-else-gradient-f16": whereElse16,
  "where-then-gradient-bf16": whereThen16,
  "where-else-gradient-bf16": whereElse16,
  "sum-bf16": kernel("inputLength", "tabgrad_sum_bf16", capability("sum-bf16", 4096)),
  "matmul-bf16": kernel("matrix", "tabgrad_matmul_bf16", capability("matmul-bf16", 8192)),
  "argmax-f32": kernel("axisReduction", "tabgrad_argmax_f32", ARGMAX),
  "argmax-f16": kernel("axisReduction", "tabgrad_argmax_f16", ARGMAX),
  "argmax-bf16": kernel("axisReduction", "tabgrad_argmax_bf16", ARGMAX),
  "argmax-i32": kernel("axisReduction", "tabgrad_argmax_i32", ARGMAX),
  "argmax-i64": kernel("axisReduction", "tabgrad_argmax_i64", ARGMAX),
  "index-select-f32-i32": selectU32I32,
  "index-select-f32-i64": selectU32I64,
  "index-select-i32-i32": selectU32I32,
  "index-select-i32-i64": selectU32I64,
  "index-select-i64-i32": selectU64I32,
  "index-select-i64-i64": selectU64I64,
  "index-select-bool-i32": selectU8I32,
  "index-select-bool-i64": selectU8I64,
  "index-select-f16-i32": selectU16I32,
  "index-select-f16-i64": selectU16I64,
  "index-select-bf16-i32": selectU16I32,
  "index-select-bf16-i64": selectU16I64,
  "index-select-gradient-i32": kernel("indexSelectionGradient", "tabgrad_index_select_grad_i32", INDEX_SELECTION_GRADIENT),
  "index-select-gradient-i64": kernel("indexSelectionGradient", "tabgrad_index_select_grad_i64", INDEX_SELECTION_GRADIENT),
  "index-select-gradient-f16-i32": kernel("packedIndexGradient", "tabgrad_index_select_grad_f16_i32", PACKED_INDEX_SELECTION),
  "index-select-gradient-f16-i64": kernel("packedIndexGradient", "tabgrad_index_select_grad_f16_i64", PACKED_INDEX_SELECTION),
  "index-select-gradient-bf16-i32": kernel("packedIndexGradient", "tabgrad_index_select_grad_bf16_i32", PACKED_INDEX_SELECTION),
  "index-select-gradient-bf16-i64": kernel("packedIndexGradient", "tabgrad_index_select_grad_bf16_i64", PACKED_INDEX_SELECTION),
} satisfies Partial<Record<ComputationKind, CpuKernelDeclaration>>);

export const CPU_COMPUTATIONS: readonly ComputationKind[] = Object.freeze([
  ...Object.keys(declarations) as (keyof typeof declarations)[],
  ...TENSOR_COMPARISONS.filter(kind => kind !== "gt-f32"), ...SCALAR_COMPARISONS, ...GRADIENT_CASTS, ...TYPED_SELECTIONS,
]);

type RegisteredKernel = (typeof declarations)[keyof typeof declarations] | typeof typedComparisonKernel
  | typeof scalarComparisonKernel | typeof gradientCastKernel | typeof typedSelectionKernel;
const catalogue: Readonly<Partial<Record<ComputationKind, RegisteredKernel>>> = declarations;

export function cpuKernel(kind: ComputationKind): RegisteredKernel | undefined {
  const fixed = catalogue[kind];
  if (fixed !== undefined) return fixed;
  if (tensorComparison(kind) !== undefined) return typedComparisonKernel;
  if (scalarComparison(kind) !== undefined) return scalarComparisonKernel;
  if (gradientCast(kind) !== undefined) return gradientCastKernel;
  if (typedSelection(kind) !== undefined) return typedSelectionKernel;
  return undefined;
}

const kernelSymbols = new Set<KernelSymbol>();
for (const declaration of [...Object.values(declarations), typedComparisonKernel, scalarComparisonKernel, gradientCastKernel,
  typedSelectionKernel, coordinateCount, coordinateScatter]) {
  if ("dense" in declaration) {
    kernelSymbols.add(declaration.dense);
    kernelSymbols.add(declaration.broadcast);
  } else kernelSymbols.add(declaration.symbol);
}
// Capability bits define a stable order across module profiles.
const orderedSymbols = [...kernelSymbols].sort((left, right) => left.capability.bit - right.capability.bit || left.arity - right.arity);

const capabilityBits = new Map<string, number>();
const namesByBit = new Map<number, string>();
const bootstrapExports = [
  ["tabgrad_abi_version", 0], ["tabgrad_capabilities", 0], ["tabgrad_arena_base", 0],
] as const;
type Symbols<Declaration> = Declaration extends { symbol: infer Symbol } ? Symbol
  : Declaration extends { dense: infer Dense; broadcast: infer Broadcast } ? Dense | Broadcast : never;
type RequiredSymbol = Symbols<RegisteredKernel | typeof coordinateCount | typeof coordinateScatter>
  | { name: (typeof bootstrapExports)[number][0]; arity: 0 };
type WasmArguments<Arity extends number, Parameters extends number[] = []> = Parameters["length"] extends Arity
  ? Parameters : WasmArguments<Arity, [...Parameters, number]>;
export type KernelExports = WebAssembly.Exports & {
  readonly [Symbol in RequiredSymbol as Symbol["name"]]: (...parameters: WasmArguments<Symbol["arity"]>) => number;
};

const exportArities = new Map<string, number>(bootstrapExports);
let requiredMask = 0;
for (const { name, arity, capability: { name: capabilityName, bit } } of orderedSymbols) {
  if (exportArities.has(name)) throw new TypeError(`Duplicate CPU kernel export ${name}.`);
  if (!Number.isInteger(bit) || bit < 1 || bit > 0x8000_0000 || (bit & (bit - 1)) !== 0
    || (capabilityBits.has(capabilityName) && capabilityBits.get(capabilityName) !== bit)
    || (namesByBit.has(bit) && namesByBit.get(bit) !== capabilityName)) {
    throw new TypeError(`Invalid CPU kernel capability ${capabilityName}.`);
  }
  exportArities.set(name, arity);
  capabilityBits.set(capabilityName, bit);
  namesByBit.set(bit, capabilityName);
  requiredMask |= bit;
}

export const CPU_CAPABILITIES = Object.freeze([...capabilityBits.keys()]);
export const CPU_CAPABILITY_MASK = requiredMask;
export const CPU_REQUIRED_EXPORTS = Object.freeze([...exportArities].map(entry => Object.freeze(entry)));
