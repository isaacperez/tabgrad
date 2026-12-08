import { SCALAR_COMPARISONS, TENSOR_COMPARISONS, scalarComparison, tensorComparison } from "../../execution/comparison.js";
import { pointwiseFamily, type ComputationKind, type COMPUTATION_SIGNATURES } from "../../execution/operation-contracts.js";
import type { CooperativeIndexSpace, InvocationIndexSpace, LinearDispatchLayout } from "./linear-dispatch.js";
import { WEBGPU_ADDITION_ARITHMETIC_SOURCE, WEBGPU_ADDITION_WORKGROUP_SIZE, createAdditionSource } from "./kernels/addition.js";
import { WEBGPU_MULTIPLICATION_ARITHMETIC_SOURCE, WEBGPU_MULTIPLICATION_WORKGROUP_SIZE, createMultiplicationSource } from "./kernels/multiplication.js";
import { WEBGPU_COEFFICIENT_UNIFORM_BYTES, WEBGPU_COEFFICIENT_ADDITION_WORKGROUP_SIZE, createCoefficientAdditionSource } from "./kernels/coefficient-addition.js";
import { WEBGPU_MATRIX_UNIFORM_BYTES, WEBGPU_MATRIX_WORKGROUP_SIZE, createMatrixSource } from "./kernels/matrix-product.js";
import { BFLOAT16_ADDITION_SOURCE, BFLOAT16_MULTIPLICATION_SOURCE } from "./kernels/bfloat16.js";
import { createBfloatMatrixSource } from "./kernels/matrix-product-bf16.js";
import { createBfloatSumSource } from "./kernels/sum-bf16.js";
import { createHalfMatrixSource } from "./kernels/matrix-product-f16.js";
import { WEBGPU_EXPANSION_WORKGROUP_SIZE, createExpansionSource } from "./kernels/expansion.js";
import { WEBGPU_SUM_GROUP_ELEMENTS, WEBGPU_SUM_PARTIAL_BYTES, WEBGPU_SUM_WORKGROUP_BYTES, WEBGPU_SUM_WORKGROUP_SIZE, createSumSource } from "./kernels/sum.js";
import { WEBGPU_HALF_SUM_GROUP_ELEMENTS, WEBGPU_HALF_SUM_PARTIAL_BYTES, WEBGPU_HALF_SUM_WORKGROUP_SIZE, createHalfSumSource } from "./kernels/sum-f16.js";
import { WEBGPU_POINTWISE_WORKGROUP_SIZE, pointwiseSource } from "./kernels/broadcast.js";
import { createReceivingSource, WEBGPU_RECEIVING_UNIFORM_BYTES } from "./kernels/receiving.js";
import { BINARY16_ARITHMETIC } from "./kernels/half.js";
import { PACKED16_WORKGROUP_SIZE, packed16PointwiseSource } from "./kernels/packed-pointwise.js";
import { BOOL_VALUES_PER_WORD, PACKED16_VALUES_PER_WORD } from "./kernels/packed-words.js";
import { createGreaterSource, createTypedGreaterSource } from "./kernels/comparison.js";
import { createMaskGradientSource, createSelectionSource, createTypedSelectionSource } from "./kernels/selection.js";
import { TYPED_SELECTIONS, typedSelection } from "../../execution/selection.js";
import { tensorDType, type TensorDType } from "../../shared/tensor-dtype.js";
import { coordinateCountSource, coordinateOffsetsSource, coordinateScatterSource } from "./kernels/coordinates.js";
import { ORDERED_RECEIVING_WORKGROUP_SIZE, orderedReceivingSource } from "./kernels/ordered-receiving.js";
import { INDEX_SELECTION_PARAMETERS_BYTES, INDEX_SELECTION_WORKGROUP_SIZE, indexSelectionSource,
  type IndexSelectionElementWidth } from "./kernels/index-selection.js";
import { ARGMAX_PARAMETERS_BYTES, ARGMAX_PARTIAL_BYTES, ARGMAX_WORKGROUP_SIZE, argmaxSource } from "./kernels/argmax.js";

import { indexGradientFoldSource, indexGradientKeysSource, indexGradientMergeSource } from "./kernels/index-selection-gradient.js";
import { GRADIENT_CASTS, gradientCast, gradientCastKind } from "../../execution/gradient-types.js";
import { GRADIENT_CAST_WORKGROUP_SIZE, gradientCastSource } from "./kernels/gradient-cast.js";

export type KernelKind = ComputationKind | `broadcast-${ComputationKind}`
  | "index-gradient-merge" | "index-gradient-fold" | "index-gradient-fold-f16" | "index-gradient-fold-bf16"
  | "coordinate-offsets" | `coordinate-count-${TensorDType}` | `coordinate-scatter-${TensorDType}-${number}`
  | `ordered-receiving-${"parts" | "finish"}-${Parameters<typeof orderedReceivingSource>[0]}`;
type ShaderSource = (layout: LinearDispatchLayout) => string;
export type PipelineKey = `${KernelKind}/${LinearDispatchLayout}`;

export interface PipelineSelection {
  readonly key: PipelineKey;
  readonly layout: LinearDispatchLayout;
  readonly source: ShaderSource;
  readonly minimumStorageBindings: number;
}

type IndexSpace = InvocationIndexSpace | CooperativeIndexSpace | { readonly kind: "window" };

export interface PhysicalKernel<Space extends IndexSpace = IndexSpace> {
  readonly kind: KernelKind;
  readonly indexSpace: Space;
  readonly linear: PipelineSelection;
  readonly grid: PipelineSelection | undefined;
}

export type UniformParameters = "coefficient" | "matrix";
type PointwiseKind = {
  [Kind in ComputationKind]: (typeof COMPUTATION_SIGNATURES)[Kind]["family"]["geometry"] extends "pointwise" ? Kind : never;
}[ComputationKind];

interface PointwiseRegistration {
  readonly strategy: "pointwise";
  readonly direct: PhysicalKernel<InvocationIndexSpace>;
  readonly projected: PhysicalKernel<InvocationIndexSpace>;
  readonly densePacket: boolean;
  readonly geometry: NonNullable<ReturnType<typeof pointwiseFamily>>;
}
type Registration = (
  | PointwiseRegistration
  | { readonly strategy: "dense"; readonly direct: PhysicalKernel<InvocationIndexSpace>; readonly uniform?: UniformParameters }
  | { readonly strategy: "sum"; readonly direct: PhysicalKernel<CooperativeIndexSpace>; readonly partialBytes: number }
  | { readonly strategy: "argmax"; readonly direct: PhysicalKernel<CooperativeIndexSpace> }
  | { readonly strategy: "index-selection"; readonly direct: PhysicalKernel<InvocationIndexSpace> }
  | { readonly strategy: "index-selection-gradient"; readonly direct: PhysicalKernel<InvocationIndexSpace>;
      readonly merge: PhysicalKernel<InvocationIndexSpace>; readonly fold: PhysicalKernel<InvocationIndexSpace> }
  | { readonly strategy: "receiving"; readonly direct: PhysicalKernel<{ readonly kind: "window" }> }
  | { readonly strategy: "ordered-receiving"; readonly direct: PhysicalKernel<InvocationIndexSpace>;
      readonly parts: PhysicalKernel<InvocationIndexSpace>; readonly finish: PhysicalKernel<InvocationIndexSpace> }
) & { readonly supported?: (limits: GPUSupportedLimits) => boolean };

const POINTWISE_STORAGE_BINDINGS = 4;
const DENSE_PACKED_PACKET_BYTES = 3 * Uint32Array.BYTES_PER_ELEMENT;

function pipeline(kind: KernelKind, layout: LinearDispatchLayout, source: ShaderSource,
  minimumStorageBindings: number): PipelineSelection {
  return Object.freeze({ key: `${kind}/${layout}`, layout, source, minimumStorageBindings });
}

export function coordinateCountPipeline(dtype: TensorDType, layout: LinearDispatchLayout): PipelineSelection {
  return pipeline(`coordinate-count-${dtype}`, layout, variant => coordinateCountSource(dtype, variant), 2);
}

export const coordinateOffsetsPipeline = pipeline("coordinate-offsets", "linear", coordinateOffsetsSource, 1);

export function coordinateScatterPipeline(dtype: TensorDType, axes: number, layout: LinearDispatchLayout): PipelineSelection {
  return pipeline(`coordinate-scatter-${dtype}-${axes}`, layout, variant => coordinateScatterSource(dtype, axes, variant), 2 + axes);
}

function physicalKernel<Space extends IndexSpace>(kind: KernelKind, indexSpace: Space, source: ShaderSource,
  minimumStorageBindings = 0): PhysicalKernel<Space> {
  const linear = pipeline(kind, "linear", source, minimumStorageBindings);
  const grid = indexSpace.kind === "window" ? undefined : pipeline(kind, "grid", source, minimumStorageBindings);
  return Object.freeze({ kind, indexSpace: Object.freeze(indexSpace), linear, grid });
}

function invocation(kind: KernelKind, workgroupSize: number, elementsPerInvocation: number, source: ShaderSource,
  minimumStorageBindings = 0): PhysicalKernel<InvocationIndexSpace> {
  return physicalKernel(kind, { kind: "invocation", workgroupSize, elementsPerInvocation }, source, minimumStorageBindings);
}

function vectorizedPointwise(workgroupSize: number, dense: ShaderSource, arithmetic: string, calculate: string)
  : (kind: PointwiseKind) => PointwiseRegistration {
  return kind => Object.freeze({
    strategy: "pointwise",
    direct: invocation(kind, workgroupSize, 1, dense),
    projected: invocation(`broadcast-${kind}`, WEBGPU_POINTWISE_WORKGROUP_SIZE, 1,
      layout => pointwiseSource(arithmetic, calculate, layout), POINTWISE_STORAGE_BINDINGS),
    densePacket: false,
    geometry: pointwiseFamily(kind)!,
  });
}

function bufferedPointwise(workgroupSize: number, lanes: number,
  source: (broadcast: boolean, layout: LinearDispatchLayout) => string, minimumPacketBytes = DENSE_PACKED_PACKET_BYTES): (kind: PointwiseKind) => Registration {
  return kind => {
    const geometry = pointwiseFamily(kind)!;
    const bindings = geometry.arity + 2;
    return Object.freeze({
      strategy: "pointwise",
      direct: invocation(kind, workgroupSize, lanes, layout => source(false, layout), bindings),
      projected: invocation(`broadcast-${kind}`, workgroupSize, lanes, layout => source(true, layout), bindings),
      densePacket: true,
      geometry,
      supported: (limits: GPUSupportedLimits) => limits.maxStorageBuffersPerShaderStage >= bindings
        && limits.maxBufferSize >= minimumPacketBytes && limits.maxStorageBufferBindingSize >= minimumPacketBytes,
    });
  };
}

function packed16Pointwise(arithmetic: string, calculate: string): (kind: PointwiseKind) => Registration {
  return bufferedPointwise(PACKED16_WORKGROUP_SIZE, PACKED16_VALUES_PER_WORD,
    (broadcast, layout) => packed16PointwiseSource(arithmetic, calculate, broadcast, layout));
}

function sumSupported(limits: GPUSupportedLimits, workgroupSize: number, workgroupBytes: number): boolean {
  return limits.maxBufferSize >= 16
    && limits.maxComputeWorkgroupStorageSize >= workgroupBytes
    && limits.maxComputeWorkgroupSizeX >= workgroupSize
    && limits.maxComputeInvocationsPerWorkgroup >= workgroupSize;
}

function sumKernel(workgroupSize: number, elementsPerWorkgroup: number, partialBytes: number,
  source: ShaderSource): (kind: ComputationKind) => Registration {
  if (!Number.isSafeInteger(elementsPerWorkgroup) || elementsPerWorkgroup < 2) {
    throw new TypeError("A sum kernel must shrink the input between stages.");
  }
  return kind => Object.freeze({
    strategy: "sum", direct: physicalKernel<CooperativeIndexSpace>(kind, { kind: "workgroup",
      workgroupSize, elementsPerWorkgroup }, source),
    partialBytes,
    supported: (limits: GPUSupportedLimits) => sumSupported(limits, workgroupSize, workgroupSize * partialBytes),
  });
}

function receivingSupported(limits: GPUSupportedLimits): boolean {
  return sumSupported(limits, WEBGPU_SUM_WORKGROUP_SIZE, WEBGPU_SUM_WORKGROUP_BYTES)
    && limits.maxBufferSize >= WEBGPU_RECEIVING_UNIFORM_BYTES
    && limits.maxStorageBuffersPerShaderStage >= 3;
}

function orderedReceivingKernel(dtype: Parameters<typeof orderedReceivingSource>[0]): (kind: ComputationKind) => Registration {
  const lanes = dtype === "float32" ? 1 : PACKED16_VALUES_PER_WORD;
  return kind => Object.freeze({
    strategy: "ordered-receiving",
    direct: invocation(kind, ORDERED_RECEIVING_WORKGROUP_SIZE, lanes,
      layout => orderedReceivingSource(dtype, layout), 3),
    parts: invocation(`ordered-receiving-parts-${dtype}`, ORDERED_RECEIVING_WORKGROUP_SIZE, 1,
      layout => orderedReceivingSource(dtype, layout, "parts"), 3),
    finish: invocation(`ordered-receiving-finish-${dtype}`, ORDERED_RECEIVING_WORKGROUP_SIZE, lanes,
      layout => orderedReceivingSource(dtype, layout, "finish"), 4),
    supported: (limits: GPUSupportedLimits) => limits.maxComputeInvocationsPerWorkgroup >= ORDERED_RECEIVING_WORKGROUP_SIZE
      && limits.maxComputeWorkgroupSizeX >= ORDERED_RECEIVING_WORKGROUP_SIZE
      && limits.maxStorageBuffersPerShaderStage >= 3 && limits.maxStorageBufferBindingSize >= 16,
  });
}

function argmaxKernel(dtype: Parameters<typeof argmaxSource>[0]): (kind: ComputationKind) => Registration {
  return kind => Object.freeze({
    strategy: "argmax",
    direct: physicalKernel(kind, { kind: "workgroup" as const, workgroupSize: ARGMAX_WORKGROUP_SIZE,
      elementsPerWorkgroup: 1 }, layout => argmaxSource(dtype, layout), 2),
    supported: (limits: GPUSupportedLimits) =>
      sumSupported(limits, ARGMAX_WORKGROUP_SIZE, ARGMAX_WORKGROUP_SIZE * ARGMAX_PARTIAL_BYTES)
      && limits.maxBufferSize >= ARGMAX_PARAMETERS_BYTES && limits.maxUniformBufferBindingSize >= ARGMAX_PARAMETERS_BYTES
      && limits.maxStorageBuffersPerShaderStage >= 2,
  });
}

function indexSelectionKernel(kind: ComputationKind, width: IndexSelectionElementWidth, indexWords: 1 | 2): Registration {
  return Object.freeze({
    strategy: "index-selection",
    direct: invocation(kind, INDEX_SELECTION_WORKGROUP_SIZE, Math.max(1, 4 / width),
      layout => indexSelectionSource(width, indexWords, layout), 4),
    supported: indexSelectionSupported,
  });
}

function indexSelectionSupported(limits: GPUSupportedLimits): boolean {
  return sumSupported(limits, INDEX_SELECTION_WORKGROUP_SIZE, 0)
    && limits.maxBufferSize >= INDEX_SELECTION_PARAMETERS_BYTES
    && limits.maxUniformBufferBindingSize >= INDEX_SELECTION_PARAMETERS_BYTES
    && limits.maxStorageBuffersPerShaderStage >= 4;
}

const mergeIndices = invocation("index-gradient-merge", INDEX_SELECTION_WORKGROUP_SIZE, 1, indexGradientMergeSource, 3);
const foldIndices = invocation("index-gradient-fold", INDEX_SELECTION_WORKGROUP_SIZE, 1, indexGradientFoldSource, 4);
const foldHalfIndices = invocation("index-gradient-fold-f16", INDEX_SELECTION_WORKGROUP_SIZE, 1,
  layout => indexGradientFoldSource(layout, "float16"), 4);
const foldBfloatIndices = invocation("index-gradient-fold-bf16", INDEX_SELECTION_WORKGROUP_SIZE, 1,
  layout => indexGradientFoldSource(layout, "bfloat16"), 4);

function indexGradientKernel(indexWords: 1 | 2, fold = foldIndices): (kind: ComputationKind) => Registration {
  return kind => Object.freeze({
    strategy: "index-selection-gradient",
    direct: invocation(kind, INDEX_SELECTION_WORKGROUP_SIZE, 1, layout => indexGradientKeysSource(indexWords, layout), 4),
    merge: mergeIndices,
    fold,
    supported: indexSelectionSupported,
  });
}

const selectU32I32 = indexSelectionKernel("index-select-f32-i32", 4, 1);
const selectU32I64 = indexSelectionKernel("index-select-f32-i64", 4, 2);
const selectU64I32 = indexSelectionKernel("index-select-i64-i32", 8, 1);
const selectU64I64 = indexSelectionKernel("index-select-i64-i64", 8, 2);
const selectU8I32 = indexSelectionKernel("index-select-bool-i32", 1, 1);
const selectU8I64 = indexSelectionKernel("index-select-bool-i64", 1, 2);
const selectU16I32 = indexSelectionKernel("index-select-f16-i32", 2, 1);
const selectU16I64 = indexSelectionKernel("index-select-f16-i64", 2, 2);

function matrixKernel(elementsPerInvocation: number, source: ShaderSource): (kind: ComputationKind) => Registration {
  return kind => Object.freeze({
    strategy: "dense", direct: invocation(kind, WEBGPU_MATRIX_WORKGROUP_SIZE, elementsPerInvocation, source),
    uniform: "matrix", supported: (limits: GPUSupportedLimits) => limits.maxBufferSize >= WEBGPU_MATRIX_UNIFORM_BYTES,
  });
}

// The declaration order is also the order of the worker capability advertisement.
type KernelFactories = { readonly [Kind in ComputationKind]?: (kind: Kind) => Registration };
const factories: KernelFactories = Object.freeze({
  "add-f32": vectorizedPointwise(WEBGPU_ADDITION_WORKGROUP_SIZE, createAdditionSource,
    WEBGPU_ADDITION_ARITHMETIC_SOURCE, "add_binary32"),
  "add-alpha-f32": kind => Object.freeze({
    strategy: "dense", direct: invocation(kind, WEBGPU_COEFFICIENT_ADDITION_WORKGROUP_SIZE, 1, createCoefficientAdditionSource),
    uniform: "coefficient", supported: (limits: GPUSupportedLimits) => limits.maxBufferSize >= WEBGPU_COEFFICIENT_UNIFORM_BYTES,
  }),
  "matmul-f32": matrixKernel(1, createMatrixSource),
  "mul-f32": vectorizedPointwise(WEBGPU_MULTIPLICATION_WORKGROUP_SIZE, createMultiplicationSource,
    WEBGPU_MULTIPLICATION_ARITHMETIC_SOURCE, "multiply_binary32"),
  "add-f16": packed16Pointwise(BINARY16_ARITHMETIC, "add_binary16"),
  "mul-f16": packed16Pointwise(BINARY16_ARITHMETIC, "multiply_binary16"),
  "sum-f32": sumKernel(WEBGPU_SUM_WORKGROUP_SIZE, WEBGPU_SUM_GROUP_ELEMENTS, WEBGPU_SUM_PARTIAL_BYTES, createSumSource),
  "reduce-f32": kind => Object.freeze({
    strategy: "receiving", direct: physicalKernel(kind, { kind: "window" as const }, createReceivingSource),
    supported: receivingSupported,
  }),
  "expand-f32": kind => Object.freeze({
    strategy: "dense", direct: invocation(kind, WEBGPU_EXPANSION_WORKGROUP_SIZE, 1, createExpansionSource),
  }),
  "sum-f16": sumKernel(WEBGPU_HALF_SUM_WORKGROUP_SIZE, WEBGPU_HALF_SUM_GROUP_ELEMENTS, WEBGPU_HALF_SUM_PARTIAL_BYTES,
    createHalfSumSource),
  "matmul-f16": matrixKernel(PACKED16_VALUES_PER_WORD, createHalfMatrixSource),
  "add-bf16": packed16Pointwise(BFLOAT16_ADDITION_SOURCE, "add_bfloat16"),
  "mul-bf16": packed16Pointwise(BFLOAT16_MULTIPLICATION_SOURCE, "multiply_bfloat16"),
  "gt-f32": bufferedPointwise(WEBGPU_POINTWISE_WORKGROUP_SIZE, BOOL_VALUES_PER_WORD, createGreaterSource),
  "where-f32": bufferedPointwise(WEBGPU_POINTWISE_WORKGROUP_SIZE, 1, createSelectionSource),
  "where-then-gradient-f32": bufferedPointwise(WEBGPU_POINTWISE_WORKGROUP_SIZE, 1, createMaskGradientSource(true)),
  "where-else-gradient-f32": bufferedPointwise(WEBGPU_POINTWISE_WORKGROUP_SIZE, 1, createMaskGradientSource(false)),
  "where-then-gradient-f16": bufferedPointwise(WEBGPU_POINTWISE_WORKGROUP_SIZE, PACKED16_VALUES_PER_WORD, createMaskGradientSource(true, true)),
  "where-else-gradient-f16": bufferedPointwise(WEBGPU_POINTWISE_WORKGROUP_SIZE, PACKED16_VALUES_PER_WORD, createMaskGradientSource(false, true)),
  "where-then-gradient-bf16": bufferedPointwise(WEBGPU_POINTWISE_WORKGROUP_SIZE, PACKED16_VALUES_PER_WORD, createMaskGradientSource(true, true)),
  "where-else-gradient-bf16": bufferedPointwise(WEBGPU_POINTWISE_WORKGROUP_SIZE, PACKED16_VALUES_PER_WORD, createMaskGradientSource(false, true)),
  "reduce-ordered-f32": orderedReceivingKernel("float32"),
  "reduce-ordered-f16": orderedReceivingKernel("float16"),
  "reduce-ordered-bf16": orderedReceivingKernel("bfloat16"),
  "sum-bf16": sumKernel(WEBGPU_SUM_WORKGROUP_SIZE, WEBGPU_SUM_GROUP_ELEMENTS, WEBGPU_SUM_PARTIAL_BYTES, createBfloatSumSource),
  "matmul-bf16": matrixKernel(PACKED16_VALUES_PER_WORD, createBfloatMatrixSource),
  "argmax-f32": argmaxKernel("float32"),
  "argmax-f16": argmaxKernel("float16"),
  "argmax-bf16": argmaxKernel("bfloat16"),
  "argmax-i32": argmaxKernel("int32"),
  "argmax-i64": argmaxKernel("int64"),
  "index-select-f32-i32": () => selectU32I32,
  "index-select-f32-i64": () => selectU32I64,
  "index-select-i32-i32": () => selectU32I32,
  "index-select-i32-i64": () => selectU32I64,
  "index-select-i64-i32": () => selectU64I32,
  "index-select-i64-i64": () => selectU64I64,
  "index-select-bool-i32": () => selectU8I32,
  "index-select-bool-i64": () => selectU8I64,
  "index-select-f16-i32": () => selectU16I32,
  "index-select-f16-i64": () => selectU16I64,
  "index-select-bf16-i32": () => selectU16I32,
  "index-select-bf16-i64": () => selectU16I64,
  "index-select-gradient-i32": indexGradientKernel(1),
  "index-select-gradient-i64": indexGradientKernel(2),
  "index-select-gradient-f16-i32": indexGradientKernel(1, foldHalfIndices),
  "index-select-gradient-f16-i64": indexGradientKernel(2, foldHalfIndices),
  "index-select-gradient-bf16-i32": indexGradientKernel(1, foldBfloatIndices),
  "index-select-gradient-bf16-i64": indexGradientKernel(2, foldBfloatIndices),
} satisfies KernelFactories);

const kinds = [...Object.keys(factories) as ComputationKind[],
  ...TENSOR_COMPARISONS.filter(kind => kind !== "gt-f32"), ...SCALAR_COMPARISONS, ...GRADIENT_CASTS, ...TYPED_SELECTIONS];

function register<Kind extends ComputationKind>(kind: Kind): readonly [Kind, Registration] {
  const factory = factories[kind];
  if (factory !== undefined) return [kind, factory(kind)];
  const selection = typedSelection(kind);
  if (selection !== undefined) {
    const lanes = Math.max(1, 4 / tensorDType(selection.common).bytesPerElement);
    return [kind, bufferedPointwise(WEBGPU_POINTWISE_WORKGROUP_SIZE, lanes,
      (broadcast, layout) => createTypedSelectionSource(selection, broadcast, layout))(kind as PointwiseKind)];
  }
  const cast = gradientCast(kind);
  if (cast !== undefined) {
    const lanes = cast.target === "float32" ? 1 : PACKED16_VALUES_PER_WORD;
    const castKind = gradientCastKind(cast.source, cast.target);
    return [kind, bufferedPointwise(GRADIENT_CAST_WORKGROUP_SIZE, lanes,
      (_broadcast, layout) => gradientCastSource(cast.source, cast.target, layout))(castKind)];
  }
  const comparison = tensorComparison(kind) ?? scalarComparison(kind);
  if (comparison === undefined) throw new TypeError("Unregistered WebGPU computation.");
  const parameterBytes = comparison.form === "scalar" ? 5 * Uint32Array.BYTES_PER_ELEMENT : DENSE_PACKED_PACKET_BYTES;
  return [kind, bufferedPointwise(WEBGPU_POINTWISE_WORKGROUP_SIZE, BOOL_VALUES_PER_WORD,
    (broadcast, layout) => createTypedGreaterSource(comparison, broadcast, layout), parameterBytes)(kind as PointwiseKind)];
}

const declarations: Readonly<Partial<Record<ComputationKind, Registration>>> = Object.freeze(
  Object.fromEntries(kinds.map(register)),
);

export function webGpuComputations(limits: GPUSupportedLimits): readonly ComputationKind[] {
  return Object.freeze(kinds.filter(kind => declarations[kind]!.supported?.(limits) ?? true));
}

export function webGpuKernel(kind: ComputationKind): Registration | undefined {
  return declarations[kind];
}
