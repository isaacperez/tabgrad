import { alignedByteLength, tensorByteLength } from "../../shared/tensor-dtype.js";
import { WEBGPU_COEFFICIENT_UNIFORM_BYTES } from "./kernels/coefficient-addition.js";
import { WEBGPU_MATRIX_UNIFORM_BYTES } from "./kernels/matrix-product.js";
import { TabgradError } from "../../shared/errors.js";
import type { ExecutableProgram, LoweredComputation } from "../../execution/executable-program.js";
import { tensorElementCount } from "../../runtime/tensor-shape.js";
import { pointwiseGeometry, receivingGeometry, type ReceivingGeometry } from "../../execution/broadcast-geometry.js";
import { pointwiseParameters, receivingParameters, receivingStages, type BroadcastDispatchLimits, type ReceivingStage } from "./broadcast-dispatch.js";
import { planLinearDispatch, type LinearDispatch, type LinearDispatchLayout } from "./linear-dispatch.js";
import { reductionStages, type ReductionStage } from "./reduction-stages.js";
import { webGpuKernel, type PhysicalKernel, type PipelineSelection, type UniformParameters } from "./kernel-catalogue.js";
import { indexSelectionAccumulatesWide, indexSelectionGeometry } from "../../execution/index-selection.js";
import { axisReductionGeometry } from "../../execution/axis-geometry.js";
import { gpuStorageCapacityBytes } from "./webgpu-capacity.js";
import { ARGMAX_GROUP_TERMS, ARGMAX_PARTIAL_BYTES } from "./kernels/argmax.js";

export type { PipelineKey, PipelineSelection } from "./kernel-catalogue.js";

export function selectPipeline(kernel: PhysicalKernel, layout: LinearDispatchLayout): PipelineSelection {
  const selection = kernel[layout];
  if (selection === undefined) {
    throw new TabgradError("BACKEND_CAPABILITY_MISMATCH", "Windowed GPU kernels require their own immutable-offset layout.");
  }
  return selection;
}

export function pipelineSource(pipeline: PipelineSelection): string {
  return pipeline.source(pipeline.layout);
}

interface SumStage extends ReductionStage {
  readonly dispatch: LinearDispatch;
  readonly pipeline: PipelineSelection;
}

interface InvocationStage {
  readonly dispatch: LinearDispatch;
  readonly pipeline: PipelineSelection;
}

interface IndexGradientPlan {
  readonly path: "index-selection-gradient";
  readonly bounds: ReturnType<typeof indexSelectionGeometry>;
  readonly scratchBytes: number;
  readonly keys?: InvocationStage;
  readonly merges: readonly (InvocationStage & { readonly width: number })[];
  readonly fold?: InvocationStage;
  readonly accumulateWide?: boolean;
}

export type KernelDispatchPlan =
  | IndexGradientPlan
  | { readonly path: "dense"; readonly dispatch: LinearDispatch; readonly pipeline: PipelineSelection;
      readonly uniform: UniformParameters | undefined }
  | { readonly path: "pointwise"; readonly dispatch: LinearDispatch; readonly pipeline: PipelineSelection; readonly words: Uint32Array }
  | { readonly path: "sum"; readonly stages: readonly SumStage[] }
  | { readonly path: "index-selection"; readonly dispatch: LinearDispatch; readonly pipeline: PipelineSelection;
      readonly bounds: ReturnType<typeof indexSelectionGeometry> }
  | { readonly path: "argmax"; readonly stages: readonly SumStage[]; readonly inner: number }
  | { readonly path: "receiving"; readonly stages: readonly ReceivingStage[]; readonly words: Uint32Array;
      readonly terms: number; readonly groups: number; readonly pipeline: PipelineSelection }
  | { readonly path: "ordered-receiving"; readonly parts: InvocationStage; readonly finish: InvocationStage;
      readonly words: Uint32Array; readonly scratchBytes: number };

// At this size the direct kernel would keep an individual invocation busy
// for thousands of additions. Independent low-level blocks can fill the GPU.
const PARALLEL_RECEIVING_MIN_TERMS = 32768;

function receivingPartialSlots(projection: ReceivingGeometry, compact: boolean): number {
  if (projection.terms < PARALLEL_RECEIVING_MIN_TERMS) return 0;
  const length = projection.termDimensions.at(-1)!;
  const contiguous = projection.termStrides.at(-1) === 1;
  const chunks = (count: number) => Math.floor(count / 2 ** Math.max(4, Math.floor(Math.ceil(Math.log2(count)) / 4)));
  if (projection.termDimensions.length === 1) {
    if (contiguous) return 16 * chunks(Math.floor(length / (compact ? 32 : 16)));
    return Math.max(chunks(length), 4 * chunks(Math.floor(length / 4)));
  }
  // An interleaved projection accumulates outer components in order.
  // With short components, decline scratch larger than 4 bytes per 16 terms.
  if (length < 16) return 0;
  const components = projection.terms / length;
  if (length < PARALLEL_RECEIVING_MIN_TERMS) return components;
  return components * (contiguous ? 16 * chunks(Math.floor(length / 16)) : 4 * chunks(Math.floor(length / 4)));
}

/** Derive finite invocation metadata before compilation, writes or allocation. */
export function planKernelDispatch(computation: LoweredComputation, program: ExecutableProgram,
  limits: BroadcastDispatchLimits, storageBindings = 4): KernelDispatchPlan {
  const registration = webGpuKernel(computation.kind);
  if (registration === undefined) {
    throw new TabgradError("BACKEND_CAPABILITY_MISMATCH", "The selected backend does not support this computation signature.");
  }
  const output = program.values[computation.output]!;
  const axis = limits.maxComputeWorkgroupsPerDimension;
  switch (registration.strategy) {
    case "pointwise": {
      const elements = tensorElementCount(output.shape);
      let broadcast = false;
      if (elements !== 0) {
        for (const slot of computation.inputs) {
          if (tensorElementCount(program.values[slot]!.shape) !== elements) {
            broadcast = true;
            break;
          }
        }
      }
      if (!broadcast && !registration.densePacket) {
        const kernel = registration.direct;
        const dispatch = planLinearDispatch(elements, kernel.indexSpace, axis);
        return { path: "dense", dispatch, pipeline: selectPipeline(kernel, dispatch.layout), uniform: undefined };
      }
      const kernel = broadcast ? registration.projected : registration.direct;
      const fixedWidth = registration.densePacket ? kernel.indexSpace.elementsPerInvocation : undefined;
      const words = broadcast
        ? pointwiseParameters(registration.geometry.plan(computation.inputs.map(slot => program.values[slot]!.shape)), limits, fixedWidth)
        : new Uint32Array([0, elements, kernel.indexSpace.elementsPerInvocation, ...(computation.comparisonScalar ?? [])]);
      const space = fixedWidth === undefined ? { ...kernel.indexSpace, elementsPerInvocation: words[2]! } : kernel.indexSpace;
      const dispatch = planLinearDispatch(elements, space, axis);
      return { path: "pointwise", dispatch, words, pipeline: selectPipeline(kernel, dispatch.layout) };
    }
    case "dense": {
      const dispatch = planLinearDispatch(tensorElementCount(output.shape), registration.direct.indexSpace, axis);
      return { path: "dense", dispatch, pipeline: selectPipeline(registration.direct, dispatch.layout), uniform: registration.uniform };
    }
    case "sum": {
      const count = tensorElementCount(program.values[computation.inputs[0]!]!.shape);
      const { elementsPerWorkgroup } = registration.direct.indexSpace;
      const stages = reductionStages(count, 1, elementsPerWorkgroup, registration.partialBytes, limits).map(stage => {
        const dispatch = planLinearDispatch(Math.max(1, stage.count), registration.direct.indexSpace, axis);
        return { ...stage, dispatch, pipeline: selectPipeline(registration.direct, dispatch.layout) };
      });
      return { path: "sum", stages };
    }
    case "argmax": {
      const { terms, inner, groups } = axisReductionGeometry(program.values[computation.inputs[0]!]!.shape, computation.reduction!);
      if (groups === 0) return { path: "argmax", stages: [], inner };
      const stages = reductionStages(terms, groups, ARGMAX_GROUP_TERMS, ARGMAX_PARTIAL_BYTES, limits, 8).map(stage => {
        const dispatch = planLinearDispatch(stage.workgroups, registration.direct.indexSpace, axis);
        return { ...stage, dispatch, pipeline: selectPipeline(registration.direct, dispatch.layout) };
      });
      return { path: "argmax", stages, inner };
    }
    case "index-selection": {
      const bounds = indexSelectionGeometry(program.values[computation.inputs[0]!]!.shape,
        program.values[computation.inputs[1]!]!.shape, computation.selectionAxis!);
      const kernel = registration.direct;
      const dispatch = planLinearDispatch(bounds.outputElements || bounds.count, kernel.indexSpace, axis);
      return { path: "index-selection", dispatch, bounds, pipeline: selectPipeline(kernel, dispatch.layout) };
    }
    case "index-selection-gradient": {
      const indices = program.values[computation.inputs[1]!]!;
      const indexAxis = computation.selectionAxis!;
      const bounds = indexSelectionGeometry(output.shape, indices.shape, indexAxis);
      const { count, outputElements } = bounds;
      const scratchBytes = outputElements === 0 ? 4 : count * Uint32Array.BYTES_PER_ELEMENT;
      if (count === 0) return { path: "index-selection-gradient", bounds, scratchBytes, merges: [] };
      if (scratchBytes > gpuStorageCapacityBytes(limits)) {
        throw new TabgradError("RESOURCE_EXHAUSTED", "Index selection gradient scratch exceeds the selected GPU limits.");
      }
      const stage = (kernel: PhysicalKernel<typeof registration.direct.indexSpace>, elements: number): InvocationStage => {
        const dispatch = planLinearDispatch(elements, kernel.indexSpace, axis);
        return { dispatch, pipeline: selectPipeline(kernel, dispatch.layout) };
      };
      const keys = stage(registration.direct, count);
      const merges: (InvocationStage & { readonly width: number })[] = [];
      if (outputElements === 0) return { path: "index-selection-gradient", bounds, scratchBytes, keys, merges };
      if (count > 1) {
        const merge = stage(registration.merge, count);
        for (let width = 1; width < count; width *= 2) merges.push({ ...merge, width });
      }
      return { path: "index-selection-gradient", bounds, scratchBytes, keys, merges, fold: stage(registration.fold, outputElements),
        ...(output.dtype === "float32" ? {} : { accumulateWide: indexSelectionAccumulatesWide(output.shape.length, indexAxis, indices.dtype) }) };
    }
    case "receiving": {
      const projection = receivingGeometry(pointwiseGeometry([program.values[computation.inputs[0]!]!.shape, output.shape]), 1);
      return { path: "receiving", stages: receivingStages(projection, limits), words: receivingParameters(projection, limits),
        terms: projection.terms, groups: projection.groups, pipeline: selectPipeline(registration.direct, "linear") };
    }
    case "ordered-receiving": {
      const projection = receivingGeometry(pointwiseGeometry([program.values[computation.inputs[0]!]!.shape, output.shape]), 1);
      const slots = storageBindings < 4 ? 0 : receivingPartialSlots(projection, output.dtype !== "float32");
      if (slots !== 0) {
        const partials = projection.groups * slots;
        const scratchBytes = partials * Uint32Array.BYTES_PER_ELEMENT;
        if (scratchBytes > gpuStorageCapacityBytes(limits)) {
          throw new TabgradError("RESOURCE_EXHAUSTED", "Ordered receiving partials exceed the device storage limit.");
        }
        const parts = planLinearDispatch(partials, registration.parts.indexSpace, axis);
        const finish = planLinearDispatch(projection.groups, registration.finish.indexSpace, axis);
        return { path: "ordered-receiving", words: receivingParameters(projection, limits, true, slots), scratchBytes,
          parts: { dispatch: parts, pipeline: selectPipeline(registration.parts, parts.layout) },
          finish: { dispatch: finish, pipeline: selectPipeline(registration.finish, finish.layout) } };
      }
      const dispatch = planLinearDispatch(projection.groups, registration.direct.indexSpace, axis);
      return { path: "pointwise", dispatch, words: receivingParameters(projection, limits, true),
        pipeline: selectPipeline(registration.direct, dispatch.layout) };
    }
  }
}

export function requestedPipelines(plan: KernelDispatchPlan): readonly PipelineSelection[] {
  if (plan.path === "sum" || plan.path === "argmax") return plan.stages.map(stage => stage.pipeline);
  if (plan.path === "index-selection-gradient") {
    if (plan.keys === undefined) return [];
    if (plan.fold === undefined) return [plan.keys.pipeline];
    const merge = plan.merges[0];
    return merge === undefined ? [plan.keys.pipeline, plan.fold.pipeline] : [plan.keys.pipeline, merge.pipeline, plan.fold.pipeline];
  }
  if (plan.path === "ordered-receiving") return [plan.parts.pipeline, plan.finish.pipeline];
  return plan.path === "index-selection" && plan.dispatch.workgroups === 0 ? [] : [plan.pipeline];
}

/** One dispatch would run alone anyway. Bound the additional simultaneous allocations. */
export function independentSubmissionLength(program: ExecutableProgram, limits: BroadcastDispatchLimits, spareBytes: number): number {
  let total = 0, largest = 0, count = 0;
  for (const computation of program.computations) {
    const output = program.values[computation.output]!;
    const elements = program.elementCount(output.slot);
    if (elements === 0) break;
    let plan: KernelDispatchPlan;
    try { plan = planKernelDispatch(computation, program, limits); }
    catch (error) {
      // A later inadmissible dispatch must report at its own FIFO position.
      if (error instanceof TabgradError) break;
      throw error;
    }
    let bytes = alignedByteLength(tensorByteLength(output.dtype, elements), 4);
    if (plan.path === "dense") {
      if (plan.uniform === "coefficient") bytes += WEBGPU_COEFFICIENT_UNIFORM_BYTES;
      if (plan.uniform === "matrix") bytes += WEBGPU_MATRIX_UNIFORM_BYTES;
    } else if (plan.path === "pointwise") bytes += plan.words.byteLength;
    else break; // Scratch, staged execution and device-side validation require separate proofs.
    total += bytes;
    largest = Math.max(bytes, largest);
    if (total - largest > spareBytes) break;
    count++;
  }
  return count;
}
