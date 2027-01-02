import { hasCanonicalInstanceCheck } from "../shared/object-shape.js";
import { hasCanonicalValueDispatch, TensorValue, OperationRecord, type StorageState, type TensorMetadata, type NumericalOperationDefinition } from "./tensor-value.js";
import { hasCanonicalTensorDispatch, TensorFamily, TensorIdentity, TensorState } from "./tensor-family.js";
import { DEFAULT_UPDATE_BACKING_BYTES, resolveRuntimeMemoryLimits, type RuntimeMemoryLimits } from "./memory-limits.js";
import type { CpuMemoryCapacity } from "../backends/cpu/memory-capacity.js";
export type { RuntimeMemoryLimits } from "./memory-limits.js";
import { WriterOutcome, WriterOutcomeLedger, hasCanonicalWriterDispatch, type EffectFailure, captureWriterOutcomes, retainWriterOutcomes,
  releaseWriterOutcomes, failedWriterOutcome } from "./writer-outcome.js";
import {
  type WasmVariant,
  WebAssemblyCpuBackend,
  hasCanonicalCpuDispatch,
  isPreparedCanonicalCpuBackend,
} from "../backends/cpu/cpu-backend.js";
import {
  TabgradError,
  inspectExecutionFailureContext,
  retainExecutionFailureContext,
  throwCleanupFailures,
} from "../shared/errors.js";
import { ExecutionRequest, hasCanonicalRequestDispatch, type QueuedExecutionRequest, type PendingWrite } from "./execution-request.js";
import { formIndependentWrites } from "./independent-writes.js";
import { ExecutionTicket, hasCanonicalTicketDispatch, type ExecutionStep } from "../execution/execution-ticket.js";
import { acquireWebGpuDevice, assertWebGpuSetupActive } from "../backends/webgpu/webgpu-device.js";
import { assertBackendStorage, supportsBackendComputation, type ExecutionBackend, type ResidentAllocation, type TensorDevice } from "../execution/backend.js";
import { COMPUTATION_SIGNATURES, type ComputationKind, type OperationFamily } from "../execution/operation-contracts.js";
import { resolveTensorType, SGD_PARAMETER_TYPES, PERSISTENT_COPY_TYPES } from "../execution/operation-types.js";
import { GRADIENT_CASTS, gradientCastKind, isCompactGradientDType, isGradientDType }
  from "../execution/gradient-types.js";
import { hasCanonicalWebGpuDispatch, WebGpuBackend, type WebGpuDiagnostics, type WebGpuExecutionBackend } from "../backends/webgpu/webgpu-backend.js";
export type { TensorDevice } from "../execution/backend.js";
import { DerivativeHistory, hasCanonicalHistoryDispatch, type DerivativeNode, type DerivativePlan, type DerivativeRecipe, type ReceivingRule } from "./autograd/derivative-history.js";
import { COPY_DERIVATIVE, COPY_SLICES_DERIVATIVE, REBASED_VIEW_DERIVATIVE, IDENTITY_DERIVATIVE, POINTWISE_PASS_DERIVATIVE, MUL_DERIVATIVE, MATMUL_DERIVATIVE, SUM_DERIVATIVE, WHERE_DERIVATIVE, IndexSelectionDerivative, hasCanonicalDerivativeControls } from "./autograd/derivative-recipes.js";
import { MatrixShapeError } from "../execution/matrix-geometry.js";
import { axisReductionGeometry, normalizeAxis } from "../execution/axis-geometry.js";
import { SCALAR_COMPARISONS, TENSOR_COMPARISONS, resolveScalarComparison, tensorComparisonKind,
  type ScalarComparison, type ScalarSource } from "../execution/comparison.js";
import { indexSelectionGeometry } from "../execution/index-selection.js";
import { COORDINATE_DTYPE, coordinatePayloadBytes, type WhereCoordinates } from "../execution/where-coordinates.js";
import { encodeSelectionScalar, selectionKind, selectionScalarType, type TypedSelectionKind, type WrappedSelectionOperand } from "../execution/selection.js";
import { BroadcastCapacityError, type BroadcastGeometry, type ReceivingGeometry } from "../execution/broadcast-geometry.js";
import { pointwiseDerivative, hasCanonicalPointwiseControls, hasCanonicalPointwiseDispatch } from "./autograd/pointwise-derivative.js";
import { planDerivativeResources } from "./autograd/derivative-resource-plan.js";
import { copyTensorShape, equalTensorShapes, inferViewShape, tensorElementCount } from "./tensor-shape.js";
import { createSGD, type SGD, type SGDOptions, type SGDParameterGroup } from "./sgd.js";
import type { OptimizerCapture, OptimizerLease, OptimizerParameterCapture } from "./optimizer-lease.js";
import {
  ExecutableProgram, hasCanonicalProgramDispatch,
  type ProgramProvenance,
} from "../execution/executable-program.js";
import type { RetainedProgram } from "../execution/program-retention.js";
import {
  formExecutableProgram,
  captureForwardVariant, matchForwardVariant, ProgramCallRecord, type ForwardVariant,
  type FormedProgram,
  type Materialization,
} from "./program-formation.js";

import { assertTensorObservationFormat, isTensorDType, tensorByteLength, tensorDType, type ObservationFormat, type TensorData, type TensorDType, type TensorObservation } from "../shared/tensor-dtype.js";
import { captureTensorData, decodeTensorPayload, hostTensorPayload, type HostTensorPayload } from "../execution/tensor-payload.js";
export type { TensorDType } from "../shared/tensor-dtype.js";
export type TensorLayout = "contiguous";

export interface TensorOptions {
  readonly dtype?: TensorDType;
  readonly device?: TensorDevice;
  readonly layout?: TensorLayout;
  readonly shape?: readonly number[];
  readonly requiresGrad?: boolean;
}

export interface RuntimeSessionOptions {
  readonly manifestUrl?: string | URL;
  readonly memoryLimits?: RuntimeMemoryLimits;
}

export interface WebGpuRuntimeSessionOptions extends RuntimeSessionOptions {
  /** Cancels device acquisition only; close the returned session to end its lifetime. */
  readonly setupAbortSignal?: AbortSignal;
}

export interface RuntimeDiagnostics {
  readonly memoryLimits: Readonly<Required<RuntimeMemoryLimits>>;
  readonly cpuMemoryCapacity: CpuMemoryCapacity | null;
  readonly webgpu: WebGpuDiagnostics | null;
  readonly backendLoads: number;
  readonly hostToWasmBytes: number;
  readonly hostToWasmCopies: number;
  readonly wasmToHostBytes: number;
  readonly wasmToHostCopies: number;
  readonly kernelCalls: number;
  readonly liveAllocationBytes: number;
  readonly highWaterAllocationBytes: number;
  readonly reservedAllocationBytes: number;
  readonly highWaterReservedAllocationBytes: number;
  readonly wasmMemoryBytes: number;
  readonly selectedVariant: "scalar" | "simd128" | null;
  readonly timings: Readonly<{
    readonly manifestFetchMilliseconds: number;
    readonly moduleFetchMilliseconds: number;
    readonly integrityCheckMilliseconds: number;
    readonly compilationMilliseconds: number;
    readonly instantiationMilliseconds: number;
  }>;
  readonly liveTensorHandles: number;
  readonly liveTensorValues: number;
  readonly liveOperationRecords: number;
  readonly liveMaterializationRecords: number;
  readonly liveRequestLeases: number;
  readonly liveDerivativeNodes: number;
  readonly liveSavedValues: number;
}

interface AdmittedOperation {
  readonly record: OperationRecord;
  readonly outputMetadata: TensorMetadata;
  readonly broadcast?: BroadcastGeometry;
}

function retainProgramFailureContext(
  error: unknown,
  program: ExecutableProgram,
  fallbackPhase: string,
  fallbackSlot = program.result,
): TabgradError {
  const recordedPhase = error instanceof TabgradError
    ? error.details.phase
    : undefined;
  const phase = typeof recordedPhase === "string"
    ? recordedPhase
    : fallbackPhase;
  const tabgradError = error instanceof TabgradError
    ? new TabgradError(
      error.code,
      error.message,
      { ...error.details, backend: program.domain, phase },
      error.cause ?? error,
    )
    : new TabgradError(
      "BACKEND_STATUS_ERROR",
      `The ${program.domain} request failed.`,
      { backend: program.domain, phase: fallbackPhase },
      error,
    );
  const recordedProgramValueSlot = error instanceof TabgradError
    ? error.details.programValueSlot
    : undefined;
  const programValueSlot = typeof recordedProgramValueSlot === "number"
    && Number.isSafeInteger(recordedProgramValueSlot)
    && program.values.some((value) => value.slot === recordedProgramValueSlot)
    ? recordedProgramValueSlot
    : fallbackSlot;
  const causalValue = program.values.find(
    (candidate) => candidate.slot === programValueSlot,
  );
  const provenance = causalValue?.provenance ?? Object.freeze({
    operation: "tensor",
    source: "RuntimeSession.tensor",
  });
  return retainExecutionFailureContext(tabgradError, {
    operation: provenance.operation,
    programValueSlot,
    provenance,
    program,
    executionDomain: program.domain,
    backendEndpoints: [program.domain],
    phase,
  });
}

function savedValueError(value: TensorValue): "SAVED_DETACHED" | "SAVED_VERSION_MISMATCH" | undefined {
  if (value.detachmentCounter !== null && value.detachmentCounter.value !== value.detachmentVersion) return "SAVED_DETACHED";
  if (value.versionCounter !== null && value.versionCounter.value !== value.version) return "SAVED_VERSION_MISMATCH";
}

/** Decide from invocation owners after preparation. Forward edges are counted
 * by occurrence, so any other live owner or alias requires normal residency. */
function selectActivationReplays(formed: FormedProgram<TensorValue>, retained: boolean[]): Map<TensorValue, TensorValue> | undefined {
  const { program, valuesBySlot } = formed;
  let replays: Map<TensorValue, TensorValue> | undefined;
  for (const { kind, inputs, output } of program.computations) {
    if (kind !== "mul-f32" || inputs[0] !== inputs[1] || !retained[output] || output === program.result) continue;
    const value = valuesBySlot.get(output)!;
    const uses = program.storageUseCounts[output]!;
    if (uses === 0 || value.savedReferences === 0 || value.references !== uses + value.savedReferences
      || value.storage.references !== value.references || value.outcomes.length !== 0) continue;
    // Topological order makes an earlier omission visible here. A replay
    // must stop at an independently saved input, never another recipe.
    const slot = inputs[0]!;
    const input = valuesBySlot.get(slot)!;
    if (!retained[slot] || input.savedReferences === 0 || input.projectionFamily !== undefined
      || input.outcomes.length !== 0 || input.storageValue !== input) continue;
    // A stale save disqualifies reuse. Only an executing VJP may report it.
    if (savedValueError(input) !== undefined || savedValueError(value) !== undefined) continue;
    retained[output] = false;
    (replays ??= new Map()).set(value, input);
  }
  return replays;
}

class MaterializationTable {
  readonly #entries = new Map<StorageState, Materialization>();
  readonly #replays = new Map<StorageState, StorageState>();
  readonly #replayPins = new Map<StorageState, number>();

  get(value: TensorValue): Materialization | undefined {
    return this.#entries.get(value.storage);
  }

  setHost(value: TensorValue, payload: HostTensorPayload): void {
    this.#entries.set(value.storage, payload);
  }

  setResident(
    value: TensorValue,
    allocation: ResidentAllocation,
    backend: ExecutionBackend,
  ): void {
    this.#entries.set(value.storage, { kind: "resident", allocation, backend });
  }

  // A replay needs only the captured allocation. The two ordinary numerical
  // edges still retire together, leaving logical admission unchanged.
  defer(value: TensorValue, input: TensorValue): void {
    this.#replays.set(value.storage, input.storage);
    this.#replayPins.set(input.storage, (this.#replayPins.get(input.storage) ?? 0) + 1);
  }

  releaseReplay(storage: StorageState): boolean {
    const input = this.#replays.get(storage);
    if (input === undefined) return false;
    this.#replays.delete(storage);
    const remaining = this.#replayPins.get(input)! - 1;
    if (remaining > 0) this.#replayPins.set(input, remaining);
    else {
      this.#replayPins.delete(input);
      if (input.references === 0) this.release(input);
    }
    return true;
  }

  release(storage: StorageState): void {
    if (this.#replayPins.has(storage)) return;
    const entry = this.#entries.get(storage);
    this.#entries.delete(storage);
    if (entry?.kind === "resident") entry.backend.release(entry.allocation);
  }

  values(): IterableIterator<Materialization> {
    return this.#entries.values();
  }

  get size(): number {
    return this.#entries.size;
  }

  countResidentProgramReferences(): number {
    let count = 0;
    for (const materialization of this.#entries.values()) {
      if (
        materialization.kind === "resident"
        && Object.hasOwn(materialization, "program")
      ) {
        count += 1;
      }
    }
    return count;
  }

  clear(): void {
    this.#entries.clear();
    this.#replays.clear();
    this.#replayPins.clear();
  }
}

/** Fixed production update capacities; smaller test capacities exercise the same admission. */
type CaptureAdmission = "independent" | "contribution";
type UpdateAdmission = CaptureAdmission | "derivative" | "effect";

interface UpdateLimits {
  readonly pendingCopies: number;
  readonly owners: number;
  readonly backingBytes: number;
}
const DEFAULT_UPDATE_LIMITS: UpdateLimits = Object.freeze({
  pendingCopies: 1024,
  owners: 65536,
  backingBytes: DEFAULT_UPDATE_BACKING_BYTES,
});

interface RuntimeSessionTestConfiguration {
  readonly forceVariant: WasmVariant;
  readonly onProgramFormed?: (program: ExecutableProgram) => void;
  readonly beforeReadback?: () => void;
  readonly beforeCopyPublication?: () => void;
  readonly updateLimits?: Partial<UpdateLimits>;
}

const RUNTIME_SESSION_TEST_CONFIGURATION = Symbol("RuntimeSessionTestConfiguration");
const RUNTIME_SESSION_GPU_BACKEND = Symbol("RuntimeSessionGpuBackend");

interface InternalRuntimeSessionOptions extends RuntimeSessionOptions {
  readonly [RUNTIME_SESSION_TEST_CONFIGURATION]?: RuntimeSessionTestConfiguration;
  readonly [RUNTIME_SESSION_GPU_BACKEND]?: WebGpuExecutionBackend;
}

interface RuntimeOwnership {
  readonly families: number;
  readonly backings: number;
  readonly backingBytes: number;
  readonly valueReferences: number;
  readonly derivativeReferences: number;
  readonly writerOutcomes: number;
  readonly controlReferences: number;
  readonly pendingCopies: number;
  readonly undeliveredEffects: number;
}

interface RuntimeSemanticOwnership {
  readonly identities: number;
  readonly identityReferences: number;
  readonly gradientAssociations: number;
  readonly viewBaseReferences: number;
  readonly leafEndpointOwners: number;
  readonly nonleafEntryOwners: number;
  readonly publicExposures: number;
  readonly optimizerOccurrences: number;
  readonly optimizerRegistrations: number;
  readonly optimizerCaptureOccurrences: number;
  readonly optimizerCaptureScopes: number;
  readonly collectorPasses: number;
  readonly collectorVisitedIdentities: number;
  readonly collectorVisitedHistoryNodes: number;
  readonly collectorVisitedEdges: number;
}

interface RuntimeSessionAccess {
  readonly registerOptimizer: (groups: readonly (readonly Tensor[])[]) => OptimizerLease;
  readonly gradient: (state: TensorState) => Tensor | null;
  readonly ownGradient: (state: TensorState) => Tensor | null;
  readonly completeGradient: (state: TensorState) => void;
  readonly assignGradient: (state: TensorState, value: unknown) => void;
  readonly backward: (state: TensorState, gradient: unknown, options: unknown) => void;
  readonly recordingMode: () => boolean;
  readonly enterNoGrad: () => boolean;
  readonly restoreRecording: (previous: boolean) => void;
  readonly prepare: () => Promise<void>;
  readonly complete: () => Promise<void>;
  readonly residentForward: (declaration: symbol, states: readonly TensorState[], ordinary?: TensorState) => Tensor | null;
  readonly observeSynchronously: (state: TensorState, format: ObservationFormat) => TensorObservation;
  readonly coordinatesSynchronously: (state: TensorState) => Tensor[];
  readonly binary: (definition: BinaryOperationDefinition, left: TensorState, rightHandle: unknown) => Tensor;
  readonly compareScalar: (tensor: TensorState, side: ScalarComparison["side"], source: ScalarSource, low: number, high: number) => Tensor;
  readonly selectScalars: (condition: TensorState, left: TensorState | WrappedSelectionOperand,
    right: TensorState | WrappedSelectionOperand) => Tensor;
  readonly ownership: () => RuntimeOwnership;
  readonly semanticOwnership: () => RuntimeSemanticOwnership;
  readonly programRetention: () => { definitions: number; variants: number };
  readonly copy: (destination: TensorState, source: unknown) => void;
  readonly sum: (source: TensorState) => Tensor;
  readonly argmax: (source: TensorState, dim: number | null, keepDim: boolean) => Tensor;
  readonly indexSelect: (source: TensorState, dim: number, index: Tensor) => Tensor;
  readonly view: (source: TensorState, shape: unknown) => Tensor;
  readonly observe: (state: TensorState, format: ObservationFormat) => Promise<TensorObservation>;
  readonly assertOpen: () => void;
  readonly releaseHandle: (state: TensorState) => void;
  readonly finalizeHandle: (state: TensorState) => void;
  readonly countResidentProgramReferences: () => number;
}

const RUNTIME_SESSION_ACCESS = new WeakMap<RuntimeSession, RuntimeSessionAccess>();

interface OptimizerRegistration {
  closed: boolean;
  groups: readonly (readonly TensorState[])[];
}

interface OptimizerCaptureScope {
  active: boolean;
  readonly registration: OptimizerRegistration;
  readonly parameters: readonly TensorState[];
  readonly occurrences: { readonly parameter: TensorState; readonly gradient: TensorIdentity }[];
}

const COEFFICIENT_ADD_OPERATION: NumericalOperationDefinition = Object.freeze({
  name: "add", provenanceSource: "SGD.step", loweredKind: "add-alpha-f32", pure: true,
});

function runtimeSessionAccess(session: RuntimeSession): RuntimeSessionAccess {
  const access = RUNTIME_SESSION_ACCESS.get(session);
  if (access === undefined) {
    throw new TabgradError(
      "INVALID_TENSOR",
      "The tensor is not attached to a valid runtime session.",
    );
  }
  return access;
}

let constructTensorHandle: ((state: TensorState) => Tensor) | undefined;
const TENSOR_CONSTRUCTION_TOKEN = Symbol("TensorConstructionToken");
const TENSOR_STATES = new WeakMap<Tensor, TensorState>();
const TENSOR_FINALIZER = new FinalizationRegistry<TensorState>((state) => {
  state.finalizerRegistered = false;
  if (!state.closed) {
    state.closed = true;
    runtimeSessionAccess(state.session).finalizeHandle(state);
  }
});

let pendingTensorFinalizers: Array<readonly [Tensor, TensorState]> | undefined;

function enrollTensorFinalizer(handle: Tensor, state: TensorState): void {
  TENSOR_FINALIZER.register(handle, state, state);
  state.finalizerRegistered = true;
}

function registerTensorFinalizer(handle: Tensor, state: TensorState): void {
  if (pendingTensorFinalizers === undefined) enrollTensorFinalizer(handle, state);
  else pendingTensorFinalizers.push([handle, state]);
}

function unregisterTensorFinalizer(state: TensorState): void {
  if (!state.finalizerRegistered) return;
  state.finalizerRegistered = false;
  TENSOR_FINALIZER.unregister(state);
}

function withTensorFinalizerScope<T>(callback: () => T): T {
  const previous = pendingTensorFinalizers;
  const pending: Array<readonly [Tensor, TensorState]> = [];
  pendingTensorFinalizers = pending;
  try { return callback(); }
  finally {
    pendingTensorFinalizers = previous;
    // Synchronous differentiation owns these strong references only until the
    // outer call returns or throws. Reentrant calls transfer open survivors;
    // every survivor is enrolled before control leaves the outermost call.
    for (const [handle, state] of pending) {
      if (state.closed) continue;
      if (previous === undefined) enrollTensorFinalizer(handle, state);
      else previous.push([handle, state]);
    }
  }
}

function createTensorHandle(state: TensorState): Tensor {
  if (constructTensorHandle === undefined) {
    throw new Error("Tensor construction is not initialized.");
  }
  return constructTensorHandle(state);
}

function tensorStateFromHandle(handle: unknown): TensorState | null {
  if (
    (typeof handle !== "object" && typeof handle !== "function")
    || handle === null
  ) {
    return null;
  }
  return TENSOR_STATES.get(handle as Tensor) ?? null;
}

function requireTensorState(handle: unknown): TensorState {
  const state = tensorStateFromHandle(handle);
  if (state === null) {
    throw new TabgradError(
      "INVALID_TENSOR",
      "The value is not a valid Tabgrad tensor handle.",
      { operation: "tensor", contract: "tensor-handle" },
    );
  }
  return state;
}

function assertTensorOpen(state: TensorState): void {
  if (state.closed) {
    throw new TabgradError("CLOSED_TENSOR", "The tensor handle is closed.");
  }
  runtimeSessionAccess(state.session).assertOpen();
}

/** @internal Inspect grad-read metadata without resolving a dirty view entry. */
export function shouldWarnUnretainedGradient(handle: Tensor): boolean {
  const state = requireTensorState(handle);
  assertTensorOpen(state);
  const identity = state.identity;
  return identity.gradient === null && !identity.retained && identity.entry?.recipe != null;
}

export class Tensor {
  private constructor(state: TensorState, token: symbol) {
    if (token !== TENSOR_CONSTRUCTION_TOKEN) {
      throw new TabgradError(
        "INVALID_TENSOR",
        "Tensor handles can only be created by a runtime session.",
      );
    }
    TENSOR_STATES.set(this, state);
    registerTensorFinalizer(this, state);
  }

  static {
    constructTensorHandle = (state) => new Tensor(state, TENSOR_CONSTRUCTION_TOKEN);
  }

  get shape(): readonly number[] {
    const state = requireTensorState(this);
    assertTensorOpen(state);
    return state.value.shape;
  }

  get dtype(): TensorDType {
    const state = requireTensorState(this);
    assertTensorOpen(state);
    return state.value.dtype;
  }

  get device(): TensorDevice {
    const state = requireTensorState(this);
    assertTensorOpen(state);
    return state.value.device;
  }

  /** Advertised tracking, including no-grad views with no derivative accumulator. */
  get requiresGrad(): boolean {
    const state = requireTensorState(this);
    assertTensorOpen(state);
    return state.requiresGrad;
  }

  get grad(): Tensor | null {
    const state = requireTensorState(this);
    assertTensorOpen(state);
    return runtimeSessionAccess(state.session).gradient(state);
  }

  set grad(value: Tensor | null) {
    const state = requireTensorState(this);
    assertTensorOpen(state);
    runtimeSessionAccess(state.session).assignGradient(state, value);
  }

  /** Accumulate first-order CPU gradients, preserving accepted lazy effects. */
  backward(gradient?: Tensor, options?: BackwardOptions): void {
    if (arguments.length > 2) throw new TypeError("backward accepts a seed and options.");
    const state = requireTensorState(this);
    runtimeSessionAccess(state.session).backward(state, gradient, options);
  }

  add(right: Tensor): Tensor {
    const state = requireTensorState(this);
    return runtimeSessionAccess(state.session).binary(ADD_OPERATION, state, right);
  }

  /** Multiply broadcast-compatible tensors without observing them. */
  mul(right: Tensor): Tensor {
    const state = requireTensorState(this);
    if (arguments.length !== 1) {
      throw new TypeError("Tensor.mul() requires exactly one tensor argument.");
    }
    return runtimeSessionAccess(state.session).binary(MUL_OPERATION, state, right);
  }

  /** Multiply two contiguous float32 matrices, retaining deferred ordinary work. */
  matmul(right: Tensor): Tensor {
    const state = requireTensorState(this);
    if (arguments.length !== 1) throw new TypeError("Tensor.matmul() requires exactly one tensor argument.");
    return runtimeSessionAccess(state.session).binary(MATMUL_OPERATION, state, right);
  }

  /** Reduce every input element to one rank-zero tensor without observing it. */
  sum(): Tensor {
    const state = requireTensorState(this);
    if (arguments.length !== 0) {
      throw new TypeError("Tensor.sum() accepts no arguments.");
    }
    return runtimeSessionAccess(state.session).sum(state);
  }

  /** Create an independently owned contiguous shape over the same storage. */
  view(shape: readonly number[]): Tensor {
    const state = requireTensorState(this);
    return runtimeSessionAccess(state.session).view(state, shape);
  }

  /** Replace this alias family's current CPU value and return the same handle. */
  copy_(source: Tensor): this {
    if (arguments.length !== 1) throw new TypeError("copy_ requires exactly one tensor.");
    const state = requireTensorState(this);
    runtimeSessionAccess(state.session).copy(state, source);
    return this;
  }

  /** Compare stored values in their common type and return an untracked boolean mask. */
  gt(right: Tensor): Tensor {
    const state = requireTensorState(this);
    if (arguments.length !== 1) throw new TypeError("Tensor.gt() requires exactly one tensor argument.");
    return runtimeSessionAccess(state.session).binary(GT_OPERATION, state, right);
  }

  argmax(dim: number | null = null, keepDim = false): Tensor {
    const state = requireTensorState(this);
    if (arguments.length > 2 || typeof keepDim !== "boolean") throw new TypeError("Invalid argmax dimension or keepDim argument.");
    return runtimeSessionAccess(state.session).argmax(state, dim, keepDim);
  }

  indexSelect(dim: number, index: Tensor): Tensor {
    const state = requireTensorState(this);
    if (arguments.length !== 2) throw new TypeError("Tensor.indexSelect() requires a dimension and an index tensor.");
    return runtimeSessionAccess(state.session).indexSelect(state, dim, index);
  }

  toArray(): Promise<Float32Array<ArrayBuffer>>;
  toArray(options: { readonly format: "typed" }): Promise<TensorObservation>;
  toArray(options?: { readonly format: "typed" }): Promise<TensorObservation> {
    const state = requireTensorState(this);
    assertTensorOpen(state);
    if (arguments.length > 1 || (arguments.length === 1 && options?.format !== "typed")) {
      throw new TypeError('Tensor.toArray() accepts no arguments or { format: "typed" }.');
    }
    const format = options === undefined ? "numeric" : "typed";
    assertTensorObservationFormat(state.value.dtype, format);
    return runtimeSessionAccess(state.session).observe(state, format);
  }

  close(): void {
    const state = requireTensorState(this);
    if (!state.closed) {
      state.closed = true;
      unregisterTensorFinalizer(state);
      runtimeSessionAccess(state.session).releaseHandle(state);
    }
  }
}

export interface BackwardOptions {
  readonly inputs?: readonly Tensor[];
  readonly retainGraph?: boolean;
  readonly createGraph?: boolean;
}

type BinaryOperationName = "add" | "mul" | "matmul" | "gt";

class BinaryOperationDefinition implements NumericalOperationDefinition {
  readonly pure = true;
  readonly family: Extract<OperationFamily, { geometry: "pointwise" | "matrix" }>;
  readonly typePolicy;

  constructor(
    readonly name: BinaryOperationName,
    readonly provenanceSource: `Tensor.${BinaryOperationName}`,
    readonly loweredKind: ComputationKind,
    readonly description: "addition" | "multiplication" | "matrix multiplication" | "comparison",
    readonly derivative: DerivativeRecipe | null | undefined,
    readonly matrixFlags?: number,
  ) {
    const { operation, family, types } = COMPUTATION_SIGNATURES[loweredKind];
    if (operation !== name || (family.geometry !== "pointwise" && family.geometry !== "matrix")) {
      throw new TypeError("Binary operation requires a matching pointwise or matrix signature.");
    }
    this.family = family;
    this.typePolicy = types;
  }

  admit(
    session: RuntimeSession,
    left: TensorState,
    rightHandle: unknown,
  ): AdmittedOperation & { readonly record: OperationRecord<BinaryOperationDefinition> } {
    const right = tensorStateFromHandle(rightHandle);
    if (right === null) {
      throw new TabgradError(
        "INVALID_TENSOR",
        `Tensor ${this.description} requires another Tabgrad tensor handle.`,
        { operation: this.name, contract: "tensor-handle" },
      );
    }
    if (left.closed || right.closed) {
      throw new TabgradError(
        "CLOSED_TENSOR",
        `Tensor ${this.description} requires open tensor handles.`,
        {
          operation: this.name,
          contract: "open-input",
          operand: left.closed ? "left" : "right",
        },
      );
    }
    if (left.session !== session || right.session !== session) {
      throw new TabgradError(
        "DIFFERENT_SESSION",
        `Both ${this.description} inputs must belong to the same runtime session.`,
        { operation: this.name, contract: "same-session" },
      );
    }
    const leftValue = left.value;
    const rightValue = right.value;
    const inputs = [leftValue, rightValue];
    let definition: BinaryOperationDefinition = this;
    let dtype = resolveTensorType(this.typePolicy, inputs);
    if (dtype === undefined && this === DEFAULT_BINARY_OPERATIONS[this.name]) {
      const variant = this === GT_OPERATION ? tensorComparisonDefinitions.get(tensorComparisonKind(leftValue, rightValue))
        : binarySpecializations[this.name].get(leftValue.dtype)?.get(rightValue.dtype);
      if (variant !== undefined) {
        definition = variant;
        dtype = variant.typePolicy.result;
      }
    }
    if (dtype === undefined) {
      throw new TabgradError(
        "UNSUPPORTED_DTYPE",
        `This ${definition.description} requires its declared matching tensor types.`,
        {
          operation: definition.name,
          contract: "matching-input-types",
          leftDType: leftValue.dtype,
          rightDType: rightValue.dtype,
        },
      );
    }
    if (leftValue.device !== rightValue.device) {
      throw new TabgradError(
        "UNSUPPORTED_DEVICE",
        `Both ${definition.description} inputs must be on the same device.`,
        {
          operation: definition.name,
          contract: "same-device",
          device: "webgpu",
          leftDevice: leftValue.device,
          rightDevice: rightValue.device,
        },
      );
    }
    if (leftValue.layout !== "contiguous" || rightValue.layout !== "contiguous") {
      throw new TabgradError(
        "UNSUPPORTED_LAYOUT",
        `This ${definition.description} definition supports only contiguous inputs.`,
        {
          operation: definition.name,
          contract: "contiguous-inputs",
          leftLayout: leftValue.layout,
          rightLayout: rightValue.layout,
        },
      );
    }
    let outputShape: readonly number[];
    let broadcast: BroadcastGeometry | undefined;
    const family = definition.family;
    if (family.geometry === "matrix") {
      try {
        const geometry = family.plan(leftValue.shape, rightValue.shape, definition.matrixFlags!);
        outputShape = Object.freeze([geometry.rows, geometry.columns]);
      } catch (error) {
        if (!(error instanceof MatrixShapeError)) throw error;
        const shapes = { leftShape: leftValue.shape, rightShape: rightValue.shape };
        if (error.reason === "rank") {
          throw new TabgradError("INVALID_SHAPE", "Matrix multiplication supports only two-dimensional inputs.", {
            operation: definition.name, contract: "two-dimensional-inputs", ...shapes,
          });
        }
        throw new TabgradError("SHAPE_MISMATCH", error.message, {
          operation: definition.name, contract: "matrix-contraction", ...shapes,
        });
      }
    } else {
      try { broadcast = family.plan([leftValue.shape, rightValue.shape]); }
      catch (error) {
        throw new TabgradError(error instanceof BroadcastCapacityError ? "RESOURCE_EXHAUSTED" : "SHAPE_MISMATCH",
          "Pointwise output requires compatible broadcast shapes and safe element arithmetic.", {
            operation: definition.name, contract: "broadcast-shape", leftShape: leftValue.shape, rightShape: rightValue.shape,
          }, error);
      }
      outputShape = broadcast.shape;
    }

    return Object.freeze({
      ...(broadcast === undefined ? {} : { broadcast }),
      record: new OperationRecord(definition, inputs, undefined, definition.matrixFlags),
      outputMetadata: Object.freeze({
        shape: outputShape,
        dtype,
        device: leftValue.device,
        layout: leftValue.layout,
      }),
    });
  }
}

const ADD_OPERATION = Object.freeze(new BinaryOperationDefinition(
  "add", "Tensor.add", "add-f32", "addition", POINTWISE_PASS_DERIVATIVE,
));
const MUL_OPERATION = Object.freeze(new BinaryOperationDefinition(
  "mul", "Tensor.mul", "mul-f32", "multiplication", MUL_DERIVATIVE,
));
const MATMUL_OPERATION = Object.freeze(new BinaryOperationDefinition(
  "matmul", "Tensor.matmul", "matmul-f32", "matrix multiplication", MATMUL_DERIVATIVE, 0,
));
const MATMUL_LEFT_TRANSPOSED_OPERATION = Object.freeze(new BinaryOperationDefinition(
  "matmul", "Tensor.matmul", "matmul-f32", "matrix multiplication", MATMUL_DERIVATIVE, 1,
));
const MATMUL_RIGHT_TRANSPOSED_OPERATION = Object.freeze(new BinaryOperationDefinition(
  "matmul", "Tensor.matmul", "matmul-f32", "matrix multiplication", MATMUL_DERIVATIVE, 2,
));

const GT_OPERATION = Object.freeze(new BinaryOperationDefinition("gt", "Tensor.gt", "gt-f32", "comparison", null));
const tensorComparisonDefinitions = new Map(TENSOR_COMPARISONS.map(kind => [kind,
  kind === GT_OPERATION.loweredKind ? GT_OPERATION : Object.freeze(new BinaryOperationDefinition("gt", "Tensor.gt", kind, "comparison", null)),
]));
const scalarComparisonDefinitions = new Map(SCALAR_COMPARISONS.map(kind => [kind,
  Object.freeze({ name: "gt", provenanceSource: "Tensor.gt", loweredKind: kind, pure: true } as const),
]));
const DEFAULT_BINARY_OPERATIONS = Object.freeze({ add: ADD_OPERATION, mul: MUL_OPERATION, matmul: MATMUL_OPERATION, gt: GT_OPERATION });
type OperandPairIndex = Map<TensorDType, Map<TensorDType, BinaryOperationDefinition>>;

// Build once from the finite catalogue. Default and derivative bindings stay explicit.
const binarySpecializations: Record<BinaryOperationName, OperandPairIndex> = {
  add: new Map(), mul: new Map(), matmul: new Map(), gt: new Map(),
};
for (const kind of Object.keys(COMPUTATION_SIGNATURES) as ComputationKind[]) {
  const { operation, family, types } = COMPUTATION_SIGNATURES[kind];
  if ((operation === "add" || operation === "mul" || operation === "matmul")
    && (family.geometry === "pointwise" || family.geometry === "matrix")) {
    const primary = DEFAULT_BINARY_OPERATIONS[operation];
    const left = types.inputs[0]!;
    const right = types.inputs[1]!;
    const byLeft = binarySpecializations[operation];
    let byRight = byLeft.get(left);
    if (byRight === undefined) {
      byRight = new Map();
      byLeft.set(left, byRight);
    }
    if (byRight.has(right)) throw new TypeError("Ambiguous binary operation signature.");
    const definition = kind === primary.loweredKind ? primary : Object.freeze(new BinaryOperationDefinition(
      operation, primary.provenanceSource, kind, primary.description,
      operation === "add" && isCompactGradientDType(types.result) ? POINTWISE_PASS_DERIVATIVE : undefined, primary.matrixFlags,
    ));
    byRight.set(right, definition);
  }
}

class SumOperationDefinition implements NumericalOperationDefinition {
  readonly name = "sum";
  readonly provenanceSource = "Tensor.sum";
  readonly pure = true;
  readonly shape: readonly number[];
  readonly outputDtype: TensorDType;

  constructor(
    readonly loweredKind: ComputationKind,
    readonly derivative: DerivativeRecipe | undefined,
  ) {
    const { operation, family, types } = COMPUTATION_SIGNATURES[loweredKind];
    if (operation !== "sum" || family.geometry !== "scalar") {
      throw new TypeError("Total sum requires a matching scalar signature.");
    }
    this.shape = family.shape;
    this.outputDtype = types.result;
  }

  admit(value: TensorValue): AdmittedOperation {
    return Object.freeze({
      record: new OperationRecord(this, [value]),
      outputMetadata: Object.freeze({
        shape: this.shape, dtype: this.outputDtype,
        device: value.device, layout: value.layout,
      }),
    });
  }
}

const sumSpecializations = new Map<TensorDType, SumOperationDefinition>();
for (const kind of Object.keys(COMPUTATION_SIGNATURES) as ComputationKind[]) {
  const { operation, types } = COMPUTATION_SIGNATURES[kind];
  if (operation !== "sum") continue;
  const dtype = types.inputs[0]!;
  if (sumSpecializations.has(dtype)) throw new TypeError("Ambiguous total sum signature.");
  sumSpecializations.set(dtype, Object.freeze(new SumOperationDefinition(kind, kind === "sum-f32" ? SUM_DERIVATIVE : undefined)));
}

const EXPAND_OPERATION: NumericalOperationDefinition = Object.freeze({
  name: "expand", provenanceSource: "DerivativeHistory.sum", loweredKind: "expand-f32", pure: true,
});

const argmaxSpecializations = new Map<TensorDType, NumericalOperationDefinition>();
for (const kind of Object.keys(COMPUTATION_SIGNATURES) as ComputationKind[]) {
  const { operation, types } = COMPUTATION_SIGNATURES[kind];
  if (operation !== "argmax") continue;
  const dtype = types.inputs[0]!;
  if (argmaxSpecializations.has(dtype)) throw new TypeError("Ambiguous argmax signature.");
  argmaxSpecializations.set(dtype, Object.freeze({
    name: "argmax", provenanceSource: "Tensor.argmax", loweredKind: kind, pure: true,
  }));
}

const indexSelectionSpecializations = new Map<TensorDType, Map<TensorDType, NumericalOperationDefinition>>();
for (const kind of Object.keys(COMPUTATION_SIGNATURES) as ComputationKind[]) {
  const { operation, types } = COMPUTATION_SIGNATURES[kind];
  if (operation !== "index_select") continue;
  const source = types.inputs[0]!, index = types.inputs[1]!;
  const byIndex = indexSelectionSpecializations.get(source) ?? new Map<TensorDType, NumericalOperationDefinition>();
  if (byIndex.has(index)) throw new TypeError("Ambiguous index_select signature.");
  byIndex.set(index, Object.freeze({ name: operation, provenanceSource: "Tensor.indexSelect", loweredKind: kind, pure: true }));
  indexSelectionSpecializations.set(source, byIndex);
}

const indexSelectionGradientSpecializations = new Map<TensorDType, Map<TensorDType, NumericalOperationDefinition>>();
for (const kind of Object.keys(COMPUTATION_SIGNATURES) as ComputationKind[]) {
  const { operation, types } = COMPUTATION_SIGNATURES[kind];
  if (operation !== "index-selection-gradient") continue;
  const [seed, index] = types.inputs;
  const byIndex = indexSelectionGradientSpecializations.get(seed!) ?? new Map<TensorDType, NumericalOperationDefinition>();
  if (byIndex.has(index!)) throw new TypeError("Ambiguous index selection derivative signature.");
  byIndex.set(index!, Object.freeze({
    name: operation, provenanceSource: "DerivativeHistory.indexSelect", loweredKind: kind, pure: true,
  }));
  indexSelectionGradientSpecializations.set(seed!, byIndex);
}

const RECEIVE_OPERATION: NumericalOperationDefinition = Object.freeze({
  name: "reduce", provenanceSource: "DerivativeHistory.receive", loweredKind: "reduce-f32", pure: true,
});
const orderedReceivingOperations = {
  float32: Object.freeze({ ...RECEIVE_OPERATION, loweredKind: "reduce-ordered-f32" }),
  float16: Object.freeze({ ...RECEIVE_OPERATION, loweredKind: "reduce-ordered-f16" }),
  bfloat16: Object.freeze({ ...RECEIVE_OPERATION, loweredKind: "reduce-ordered-bf16" }),
} as const;

const GRADIENT_CAST_OPERATIONS = new Map(GRADIENT_CASTS.map(kind => [kind, Object.freeze({
  name: "gradient-cast", provenanceSource: "DerivativeHistory.cast", loweredKind: kind, pure: true,
} as const)] as const));

const WHERE_OPERATION = Object.freeze({
  name: "where", provenanceSource: "RuntimeSession.where", loweredKind: "where-f32", pure: true,
} as const satisfies NumericalOperationDefinition);
type MaskGradientKind = `where-${"then" | "else"}-gradient-${"f32" | "f16" | "bf16"}`;
type SelectionOperation = NumericalOperationDefinition & {
  readonly loweredKind: "where-f32" | TypedSelectionKind | MaskGradientKind;
};
const MASK_GRADIENT_SUFFIX = { float32: "f32", float16: "f16", bfloat16: "bf16" } as const;
const maskGradientOperations = new Map<MaskGradientKind, SelectionOperation>();
for (const suffix of Object.values(MASK_GRADIENT_SUFFIX)) for (const branch of ["then", "else"] as const) {
  const loweredKind = `where-${branch}-gradient-${suffix}` as const;
  maskGradientOperations.set(loweredKind, Object.freeze({
    name: "where-mask-gradient", provenanceSource: "DerivativeHistory.where", loweredKind, pure: true,
  }));
}

/** Canonical metadata admission; a view introduces no numerical dependency. */
class ViewOperationDefinition {
  readonly derivative = IDENTITY_DERIVATIVE;
  admit(source: TensorState, shape: unknown): TensorMetadata {
    assertTensorOpen(source);
    const value = source.value;
    return {
      shape: inferViewShape(shape, tensorElementCount(value.shape)),
      dtype: value.dtype, device: value.device, layout: value.layout,
    };
  }
}

const VIEW_OPERATION = Object.freeze(new ViewOperationDefinition());

function isPromiseLike<Result>(value: Result | PromiseLike<Result>): value is PromiseLike<Result> {
  return value !== null && (typeof value === "object" || typeof value === "function")
    && "then" in value && typeof value.then === "function";
}

/** Conservative retain-before-release budget used by ordinary capture admission. */
function capturedAdmissionOwners(inputs: number, extraOwners = 0): number {
  return inputs * 10 + extraOwners + 2;
}

const DERIVATIVE_CAPTURE_POLICY = Object.freeze({
  receivingOwners: capturedAdmissionOwners(1),
  restorationOwners: capturedAdmissionOwners(1, 4),
});

export class RuntimeSession {
  readonly #memoryLimits: Readonly<Required<RuntimeMemoryLimits>>;
  #backend: WebAssemblyCpuBackend;
  readonly #gpuBackend: WebGpuExecutionBackend | undefined;
  readonly #history = new DerivativeHistory<TensorValue>(
    (value) => { this.#retainValue(value); value.savedReferences += 1; },
    (value) => { value.savedReferences -= 1; this.#releaseValue(value); },
    (value) => this.#validateSavedValue(value),
    (value) => value.outcomes,
    (owner) => this.#retainIdentity(owner as TensorIdentity),
    (owner) => this.#releaseIdentity(owner as TensorIdentity),
  );
  #cleanupFailures: unknown[] | undefined;
  readonly #undeliveredEffects = new Set<EffectFailure>();
  #mutationFailure: EffectFailure | undefined;
  readonly #writers = new WriterOutcomeLedger();
  #valueReferences = 0;
  #liveBackingBytes = 0;
  #pendingCopies = 0;
  #unpublishedEffects = 0;
  #gradientSurplus = Infinity;
  #copyCompletion: { readonly promise: Promise<void>; readonly resolve: () => void } | undefined;
  readonly #updateLimits: UpdateLimits;
  readonly #beforeCopyPublication: (() => void) | undefined;
  #programs: RetainedProgram[] | undefined;
  #forwardVariants: ForwardVariant[] | undefined;
  readonly #materializations = new MaterializationTable();
  readonly #states = new Set<TensorState>();
  readonly #identities = new Set<TensorIdentity>();
  readonly #optimizers = new Set<OptimizerRegistration>();
  #optimizerOccurrences = 0;
  readonly #optimizerCaptures = new Set<OptimizerCaptureScope>();
  #optimizerCaptureOccurrences = 0;
  readonly #retainedEntries = new WeakMap<DerivativeNode<TensorValue>, WeakRef<TensorIdentity>>();
  #associationOwners = 0;
  #identityReferences = 0;
  #collectorPasses = 0;
  #collectorVisitedIdentities = 0;
  #collectorVisitedHistoryNodes = 0;
  #collectorVisitedEdges = 0;
  #collectionScheduled = false;
  #traceRequired = false;
  #historyLost = false;
  #gradientDepth = 0;
  #retiring = false;
  readonly #retirementQueue: (TensorIdentity | TensorValue)[] = [];
  readonly #values = new Set<TensorValue>();
  #requestHead: QueuedExecutionRequest | undefined;
  #requestTail: QueuedExecutionRequest | undefined;
  #advancing = false;
  #drainCompletion: { readonly promise: Promise<void>; readonly resolve: () => void } | undefined;
  #preparation: Promise<void> | undefined;
  #closed = false;
  #recording = true;
  #closePromise: Promise<void> | null = null;
  #operationRecords = 0;
  #requestLeases = 0;
  #onProgramFormed: ((program: ExecutableProgram) => void) | undefined;
  #beforeReadback: (() => void) | undefined;

  constructor(options: RuntimeSessionOptions = {}) {
    const memoryLimits = resolveRuntimeMemoryLimits(options.memoryLimits);
    this.#gpuBackend = (options as InternalRuntimeSessionOptions)[RUNTIME_SESSION_GPU_BACKEND];
    this.#programs = this.#gpuBackend?.synchronousObservation ? [] : undefined;
    if (this.#programs !== undefined) {
      this.#forwardVariants = [];
      this.#gpuBackend?.retirement?.addEventListener("abort", () => this.#clearPrograms(), { once: true });
    }
    const testConfiguration = (options as InternalRuntimeSessionOptions)[
      RUNTIME_SESSION_TEST_CONFIGURATION
    ];
    // Preserve the original distribution-root URL base, including empty,
    // query-only and fragment-only strings. This anchor is not a module import.
    const manifestBaseUrl = new URL("../runtime.js", import.meta.url);
    const manifestUrl = options.manifestUrl === undefined
      ? new URL("./manifest.json", manifestBaseUrl)
      : new URL(options.manifestUrl, manifestBaseUrl);
    this.#backend = new WebAssemblyCpuBackend(
      manifestUrl,
      testConfiguration?.forceVariant,
      memoryLimits.cpuLinearMemoryBytes,
    );
    this.#onProgramFormed = testConfiguration?.onProgramFormed;
    this.#beforeReadback = testConfiguration?.beforeReadback;
    this.#beforeCopyPublication = testConfiguration?.beforeCopyPublication;
    this.#updateLimits = Object.freeze({ ...DEFAULT_UPDATE_LIMITS,
      backingBytes: memoryLimits.updateBackingBytes, ...testConfiguration?.updateLimits });
    for (const limit of Object.values(this.#updateLimits)) {
      if (!Number.isSafeInteger(limit) || limit < 0) throw new TypeError("Update limits must be nonnegative safe integers.");
    }
    this.#memoryLimits = Object.freeze({ ...memoryLimits, updateBackingBytes: this.#updateLimits.backingBytes });
    RUNTIME_SESSION_ACCESS.set(this, Object.freeze({
      registerOptimizer: (groups: readonly (readonly Tensor[])[]) => this.#registerOptimizer(groups),
      gradient: (state: TensorState) => state.identity.gradient === null ? null : this.#expose(state.identity.gradient),
      ownGradient: (state: TensorState) => {
        const identity = state.identity.gradient;
        if (identity === null) return null;
        const canonical = identity.canonical?.deref();
        return this.#expose(identity, canonical === undefined || requireTensorState(canonical).closed);
      },
      assignGradient: (state: TensorState, value: unknown) => this.#assignGradient(state, value),
      backward: (state: TensorState, gradient: unknown, options: unknown) => this.#backward(state, gradient, options),
      recordingMode: () => { this.#assertOpen(); return this.#recording; },
      enterNoGrad: () => this.#enterNoGrad(),
      restoreRecording: (previous: boolean) => { this.#recording = previous; },
      prepare: () => this.#prepare(),
      complete: () => this.#complete(),
      residentForward: (declaration: symbol, states: readonly TensorState[], ordinary?: TensorState) =>
        this.#residentForward(declaration, states, ordinary),
      observeSynchronously: (state: TensorState, format: ObservationFormat) => this.#observeSynchronously(state, format),
      coordinatesSynchronously: (state: TensorState) => this.#coordinateRequest(state, true).read(),
      binary: (definition: BinaryOperationDefinition, left: TensorState, rightHandle: unknown) => (
        this.#binary(definition, left, rightHandle)
      ),
      ownership: () => this.#ownership(),
      compareScalar: (tensor: TensorState, side: ScalarComparison["side"], source: ScalarSource, low: number, high: number) =>
        this.#compareScalar(tensor, side, source, low, high),
      selectScalars: (condition: TensorState, left: TensorState | WrappedSelectionOperand,
        right: TensorState | WrappedSelectionOperand) => this.#selectScalars(condition, left, right),
      semanticOwnership: () => this.#semanticOwnership(),
      programRetention: () => ({
        definitions: this.#programs?.reduce((bytes, entry) => bytes + entry.bytes, 0) ?? 0,
        variants: this.#forwardVariants?.reduce((bytes, entry) => bytes + entry.bytes, 0) ?? 0,
      }),
      copy: (destination: TensorState, source: unknown) => this.#copy(destination, source),
      sum: (source: TensorState) => this.#sum(source),
      argmax: (source: TensorState, dim: number | null, keepDim: boolean) => this.#argmax(source, dim, keepDim),
      indexSelect: (source: TensorState, dim: number, index: Tensor) => this.#indexSelect(source, dim, index),
      view: (source: TensorState, shape: unknown) => this.#view(source, shape),
      observe: (state: TensorState, format: ObservationFormat) => this.#observe(state, format),
      assertOpen: () => this.#assertOpen(),
      completeGradient: (state: TensorState) => this.#completeGradient(state),
      releaseHandle: (state: TensorState) => this.#releaseHandle(state),
      finalizeHandle: (state: TensorState) => {
        try { this.#releaseHandle(state); }
        catch (error) { (this.#cleanupFailures ??= []).push(error); }
      },
      countResidentProgramReferences: () => (
        this.#materializations.countResidentProgramReferences()
      ),
    }));
  }

  /** Construct basic SGD without copying parameter payloads. */
  sgd(parameters: Tensor[] | SGDParameterGroup[], options?: SGDOptions): SGD {
    this.#assertOpen();
    if (arguments.length > 2) throw new TypeError("sgd requires parameters and optional options.");
    return createSGD(parameters, options, (groups, capture) => this.#registerOptimizer(groups, capture));
  }

  #registerOptimizer(groups: readonly (readonly Tensor[])[], capture?: OptimizerParameterCapture): OptimizerLease {
    this.#assertOpen();
    const previousGroups = new Set<TensorIdentity>();
    const states = groups.map((group, groupIndex) => {
      const identities = new Set<TensorIdentity>();
      const members: TensorState[] = [];
      const length = group.length;
      for (let index = 0; index < length; index += 1) {
        // Preserve ordered property access, but validate missing positions too.
        const handle = index in group ? group[index] : undefined;
        const state = requireTensorState(handle);
        assertTensorOpen(state);
        if (state.session !== this) throw new TabgradError("DIFFERENT_SESSION", "SGD parameters must belong to this session.");
        const backend = this.#backendFor(state.value.device, "SGD");
        if (!backend.capabilities.gradients || state.value.dtype !== SGD_PARAMETER_TYPES.inputs[0]) {
          throw new TabgradError("UNSUPPORTED_GRADIENT", "The selected backend does not support gradients.",
            { operation: "SGD", device: state.value.device });
        }
        if (state.history?.recipe !== null && state.history !== null && !state.identity.retained) {
          throw new TabgradError("INVALID_TENSOR", "Cannot optimize a non-leaf tensor without retained gradients.");
        }
        if (previousGroups.has(state.identity)) throw new TabgradError("INVALID_TENSOR", "A parameter appears in more than one group.");
        identities.add(state.identity);
        members.push(state);
        capture?.(groupIndex, handle!);
      }
      for (const identity of identities) previousGroups.add(identity);
      return Object.freeze(members);
    });
    // Returned lease closures share this scope; release its frontend capture.
    capture = undefined;
    // Duplicate admission scratch must not become a second parameter owner.
    previousGroups.clear();
    // Later getters can close earlier exposures. Recheck captured internal
    // states before acquisition; no caller code runs between here and publication.
    this.#assertOpen();
    for (const group of states) for (const state of group) assertTensorOpen(state);
    const occurrences = states.reduce((count, group) => count + group.length, 0);
    this.#checkUpdateCapacity(occurrences + 1);
    const registration: OptimizerRegistration = { closed: false, groups: Object.freeze(states) };
    for (const group of states) for (const state of group) this.#retainIdentity(state.identity);
    this.#optimizerOccurrences += occurrences;
    this.#optimizers.add(registration);
    const assertOpen = () => this.#assertOptimizerOpen(registration);
    return Object.freeze({
      assertOpen,
      beginStep: () => { assertOpen(); return this.#enterNoGrad(); },
      setRecording: (recording: boolean) => { this.#recording = recording; },
      hasGradients: (index: number) => {
        assertOpen();
        const parameters = registration.groups[index];
        if (parameters === undefined) throw new TypeError("Invalid SGD group.");
        return parameters.some((state) => state.identity.gradient !== null);
      },
      stepGroup: (index: number, alphaBits: number) => {
        assertOpen();
        const parameters = registration.groups[index];
        if (parameters === undefined) throw new TypeError("Invalid SGD group.");
        // Native setup collects identities, while each arithmetic operation
        // captures the current numerical values in sequential parameter order.
        const gradients = parameters.map((state) => state.identity.gradient);
        const boundary = parameters.length > 1 ? Symbol() : undefined;
        try {
          for (let occurrence = 0; occurrence < parameters.length; occurrence += 1) {
            const gradient = gradients[occurrence];
            if (gradient !== null && gradient !== undefined) {
              this.#optimizerUpdate(parameters[occurrence]!, gradient, alphaBits, boundary);
            }
          }
        } finally { this.#advanceRequests(); }
      },
      withGroup: <Result>(index: number, callback: (capture: OptimizerCapture) => Result) => (
        this.#withOptimizerGroup(registration, index, callback)
      ),
      zeroGrad: (setToNone: boolean) => {
        assertOpen();
        for (let index = 0; index < registration.groups.length; index += 1) {
          this.#zeroOptimizerGroup(registration, index, setToNone);
        }
      },
      zeroGradGroup: (index: number, setToNone: boolean) => this.#zeroOptimizerGroup(registration, index, setToNone),
      close: () => this.#retireOptimizer(registration),
      finalize: () => {
        try { this.#retireOptimizer(registration); }
        catch (error) { (this.#cleanupFailures ??= []).push(error); }
      },
    });
  }

  #assertOptimizerOpen(registration: OptimizerRegistration): void {
    this.#assertOptimizerActive(registration);
    for (const group of registration.groups) for (const state of group) assertTensorOpen(state);
  }

  #assertOptimizerActive(registration: OptimizerRegistration): void {
    this.#assertOpen();
    if (registration.closed) throw new TabgradError("CLOSED_OPTIMIZER", "The optimizer is closed.");
  }

  #zeroOptimizerGroup(registration: OptimizerRegistration, index: number, setToNone: boolean): void {
    this.#assertOptimizerActive(registration);
    const parameters = registration.groups[index];
    if (!Number.isSafeInteger(index) || parameters === undefined) throw new TypeError("Invalid SGD group.");
    // Frontend dictionary access can change associations or close a target.
    // Select each current gradient only when its occurrence is admitted.
    for (const state of parameters) {
      assertTensorOpen(state);
      if (setToNone) this.#replaceGradient(state.identity, null);
      else if (state.identity.gradient !== null) this.#resetGradient(state.identity.gradient);
    }
  }

  #assertCaptureOpen(scope: OptimizerCaptureScope): void {
    this.#assertOpen();
    if (scope.registration.closed) throw new TabgradError("CLOSED_OPTIMIZER", "The optimizer is closed.");
    if (!scope.active) throw new TypeError("The SGD capture scope has expired.");
  }

  #captureParameter(scope: OptimizerCaptureScope, occurrence: number): TensorState {
    this.#assertCaptureOpen(scope);
    const parameter = scope.parameters[occurrence];
    if (!Number.isSafeInteger(occurrence) || parameter === undefined) throw new TypeError("Invalid SGD occurrence.");
    assertTensorOpen(parameter);
    return parameter;
  }

  #captureOptimizerGradient(scope: OptimizerCaptureScope, occurrence: number): boolean {
    const parameter = this.#captureParameter(scope, occurrence);
    const gradient = parameter.identity.gradient;
    if (gradient === null) return false;
    this.#checkUpdateCapacity(1);
    // Publish the root only after checked acquisition; no caller code runs here.
    scope.occurrences.push({ parameter, gradient });
    this.#retainIdentity(gradient);
    this.#optimizerCaptureOccurrences += 1;
    return true;
  }

  #applyOptimizerCaptures(scope: OptimizerCaptureScope, alphaBits: number): void {
    this.#assertCaptureOpen(scope);
    // All registered handles are checked at group update admission. Capturing
    // each occurrence checks its own handle rather than rescanning every group.
    this.#assertOptimizerOpen(scope.registration);
    const boundary = scope.occurrences.length > 1 ? Symbol() : undefined;
    try {
      for (const { parameter, gradient } of scope.occurrences) {
        this.#assertCaptureOpen(scope);
        assertTensorOpen(parameter);
        this.#optimizerUpdate(parameter, gradient, alphaBits, boundary);
      }
    } finally { this.#advanceRequests(); }
  }

  #withOptimizerGroup<Result>(registration: OptimizerRegistration, index: number,
    callback: (capture: OptimizerCapture) => Result): Result {
    this.#assertOptimizerOpen(registration);
    const parameters = registration.groups[index];
    if (!Number.isSafeInteger(index) || parameters === undefined || typeof callback !== "function") {
      throw new TypeError("Invalid SGD group callback.");
    }
    this.#checkUpdateCapacity(1);
    const scope: OptimizerCaptureScope = { active: true, registration, parameters, occurrences: [] };
    this.#optimizerCaptures.add(scope);
    const view: OptimizerCapture = Object.freeze({
      hasGradient: (occurrence: number) => this.#captureParameter(scope, occurrence).identity.gradient !== null,
      capture: (occurrence: number) => this.#captureOptimizerGradient(scope, occurrence),
      apply: (alphaBits: number) => this.#applyOptimizerCaptures(scope, alphaBits),
    });
    let result!: Result;
    let failures: unknown[] | undefined;
    try { result = callback(view); }
    catch (error) { (failures ??= []).push(error); }
    try { this.#retireOptimizerCapture(scope); }
    catch (error) { (failures ??= []).push(error); }
    throwCleanupFailures(failures, "SGD group processing and capture retirement failed.");
    return result;
  }

  #retireOptimizerCapture(scope: OptimizerCaptureScope): void {
    if (!scope.active) return;
    scope.active = false;
    this.#optimizerCaptures.delete(scope);
    const occurrences = scope.occurrences.splice(0);
    let failures: unknown[] | undefined;
    for (const { gradient } of occurrences) {
      this.#optimizerCaptureOccurrences -= 1;
      try { this.#releaseIdentity(gradient); }
      catch (error) { (failures ??= []).push(error); }
    }
    this.#scheduleCollection();
    throwCleanupFailures(failures, "SGD capture retirement failed.");
  }

  #retireOptimizer(registration: OptimizerRegistration): void {
    if (registration.closed) return;
    registration.closed = true;
    this.#optimizers.delete(registration);
    const groups = registration.groups;
    registration.groups = [];
    let failures: unknown[] | undefined;
    for (const scope of [...this.#optimizerCaptures]) if (scope.registration === registration) {
      try { this.#retireOptimizerCapture(scope); }
      catch (error) { (failures ??= []).push(error); }
    }
    for (const group of groups) for (const state of group) {
      this.#optimizerOccurrences -= 1;
      try { this.#releaseIdentity(state.identity); }
      catch (error) { (failures ??= []).push(error); }
    }
    this.#scheduleCollection();
    throwCleanupFailures(failures, "Optimizer occurrence retirement failed.");
  }

  #optimizerUpdate(parameter: TensorState, gradient: TensorIdentity, alphaBits: number, boundary: symbol | undefined): void {
    const inputs = [parameter.value, gradient.value];
    const dtype = this.#requireComputation(inputs, COEFFICIENT_ADD_OPERATION);
    this.#checkCapturedAdmission("independent", inputs, parameter.shape);
    const result = this.#recordOperation({
      record: new OperationRecord(COEFFICIENT_ADD_OPERATION, inputs, alphaBits),
      outputMetadata: { shape: inputs[0]!.shape, dtype, device: inputs[0]!.device, layout: inputs[0]!.layout },
    });
    let failures: unknown[] | undefined;
    const eligible = boundary !== undefined && inputs[0]!.device === "webgpu" && !parameter.isView && !gradient.isView
      && parameter.identity.projectScalar === undefined && gradient.projectScalar === undefined
      && parameter.family.identities === 1 && !this.#recording;
    try { this.#write(parameter, result, "copy", "independent", eligible ? boundary : undefined); }
    catch (error) { (failures ??= []).push(error); }
    try { result.close(); }
    catch (error) { (failures ??= []).push(error); }
    throwCleanupFailures(failures, "SGD update and temporary retirement failed.");
  }

  #resetGradient(identity: TensorIdentity): void {
    // Gradient admission/assignment establishes the float32 state domain.
    const state = new TensorState(this, identity, (state) => this.#resolveHistory(state));
    const history = state.history;
    if (this.#recording && state.specialView && state.requiresGrad) {
      throw new TabgradError("INPLACE_VIEW", "A view created in no_grad cannot change gradient metadata while recording.");
    }
    if (history !== null && history.recipe !== null) {
      if (identity.isView) throw new TabgradError("INPLACE_VIEW", "Cannot detach a gradient view in place.");
      identity.detachmentCounter.value += 1;
      this.#moveRetention(identity, history, null);
      identity.entry = null;
      identity.requiresGrad = false;
      if (identity.formerAccumulator !== undefined) identity.formerAccumulator.moved = false;
      this.#history.release(history);
    }
    identity.requiresGrad = false;
    const scalarFill = identity.projectScalar !== undefined && tensorElementCount(identity.shape) > 1;
    const scalar = this.tensor([0], { device: identity.family.current.device,
      ...(scalarFill ? { shape: identity.family.current.shape } : {}) });
    let zeros: Tensor | undefined;
    let failures: unknown[] | undefined;
    try {
      if (!scalarFill) zeros = this.#expand(scalar, identity.shape);
      const previous = this.#enterNoGrad();
      try {
        if (scalarFill) this.#write(state, scalar, "scalar-fill");
        else this.#copy(state, zeros);
      }
      finally { this.#recording = previous; }
    } catch (error) { (failures ??= []).push(error); }
    try { zeros?.close(); } catch (error) { (failures ??= []).push(error); }
    try { scalar.close(); } catch (error) { (failures ??= []).push(error); }
    throwCleanupFailures(failures, "Gradient reset and temporary retirement failed.");
  }

  /** Disable new derivative recording until this callback returns or settles. */
  noGrad<Result>(callback: () => PromiseLike<Result>): Promise<Result>;
  noGrad<Result>(callback: () => Result): Result;
  noGrad<Result>(callback: () => Result | PromiseLike<Result>): Result | Promise<Result> {
    this.#assertOpen();
    if (arguments.length !== 1 || typeof callback !== "function") {
      throw new TypeError("noGrad requires exactly one callback.");
    }
    const previous = this.#enterNoGrad();
    try {
      const result = callback();
      if (isPromiseLike(result)) return this.#settleNoGrad(result, previous);
      this.#recording = previous;
      return result;
    } catch (error) {
      this.#recording = previous;
      throw error;
    }
  }

  #settleNoGrad<Result>(result: PromiseLike<Result>, previous: boolean): Promise<Result> {
    // This continuation captures the mode owner and previous boolean, not the
    // callback or its arguments. Restoration also works after session close.
    return Promise.resolve(result).finally(() => { this.#recording = previous; });
  }

  #enterNoGrad(): boolean {
    this.#assertOpen();
    const previous = this.#recording;
    this.#recording = false;
    return previous;
  }

  /** Resolve the ordered coordinates of a condition on its current device. */
  where(condition: Tensor): Promise<Tensor[]>;
  /** Select from two tensors with a broadcast-compatible boolean mask. */
  where(condition: Tensor, input: Tensor, other: Tensor): Tensor;
  where(condition: Tensor, input?: Tensor, other?: Tensor): Tensor | Promise<Tensor[]> {
    this.#assertOpen();
    if (arguments.length === 1) return this.#coordinateRequest(requireTensorState(condition), false).asPromise();
    if (arguments.length !== 3) throw new TypeError("RuntimeSession.where() requires one or three tensor arguments.");
    return this.#select(requireTensorState(condition), requireTensorState(input), requireTensorState(other));
  }

  #coordinateRequest(state: TensorState, synchronous: boolean): ExecutionRequest<Tensor[]> {
    assertTensorOpen(state);
    if (state.session !== this) throw new TabgradError("DIFFERENT_SESSION", "The condition must belong to this session.");
    const captured = state.value;
    this.#checkCapturedAdmission("independent", [captured]);
    const backend = this.#selectBackend(captured.device, "where-coordinates");
    this.#retainValue(captured);
    if (synchronous) {
      try {
        if (backend.synchronousObservation) {
          while (this.#requestHead !== undefined && this.#requestHead.advanceSynchronously()) {}
        }
        const failedWriter = this.#requestHead === undefined && failedWriterOutcome(captured.outcomes) !== undefined;
        if (!failedWriter) {
          backend.assertAvailable();
          if (!backend.synchronousObservation || !backend.ready || this.#requestHead !== undefined) {
            throw new TabgradError("SYNCHRONOUS_OBSERVATION_UNAVAILABLE",
              "Coordinate selection requires a ready synchronous backend and no asynchronous predecessor.");
          }
        }
      } catch (error) {
        this.#releaseValue(captured);
        throw error;
      }
    }
    return this.#enqueue(this.#collectCoordinates(captured, backend), () => this.#releaseValue(captured));
  }

  *#collectCoordinates(value: TensorValue, backend: ExecutionBackend): Generator<ExecutionStep, Tensor[], unknown> {
    this.#assertOpen();
    const failure = failedWriterOutcome(value.outcomes);
    if (failure !== undefined) {
      this.#deliverFailure(failure);
      throw failure.error;
    }
    const formed = this.#formProgram(value);
    try {
      yield* this.#prepareBackend(backend, formed.program);
      this.#assertOpen();
      yield* this.#materialize(value, formed, backend);
      this.#assertOpen();
      const resident = this.#materializations.get(value);
      if (resident?.kind !== "resident") {
        throw new TabgradError("BACKEND_STATUS_ERROR", "Coordinate selection requires a resident condition.");
      }
      const result = yield* awaitBackendResult(backend.whereCoordinates(resident.allocation, value.dtype, value.shape));
      return this.#publishCoordinates(backend, value, result);
    } catch (error) {
      throw retainProgramFailureContext(error, formed.program, "execution");
    }
  }

  #publishCoordinates(backend: ExecutionBackend, condition: TensorValue, result: WhereCoordinates): Tensor[] {
    const outputs: Tensor[] = [];
    let adopted = 0;
    try {
      this.#assertOpen();
      const rank = Math.max(1, condition.shape.length);
      if (result.axes.length !== rank || new Set(result.axes).size !== rank) {
        throw new TabgradError("BACKEND_STATUS_ERROR", "Coordinate selection returned an invalid group of axes.");
      }
      coordinatePayloadBytes(result.count, tensorElementCount(condition.shape), rank, backend.capabilities.maximumTensorBytes);
      for (const allocation of result.axes) {
        const value = new TensorValue({ dtype: COORDINATE_DTYPE, layout: "contiguous", device: condition.device,
          shape: [result.count] }, null);
        this.#registerValue(value);
        this.#materializations.setResident(value, allocation, backend);
        adopted++;
        outputs.push(this.#createHandle(value));
      }
      return outputs;
    } catch (error) {
      const failures = [error];
      for (const output of outputs) {
        try { output.close(); } catch (cleanup) { failures.push(cleanup); }
      }
      for (const allocation of result.axes.slice(adopted)) {
        try { backend.release(allocation); } catch (cleanup) { failures.push(cleanup); }
      }
      throwCleanupFailures(failures, "Coordinate selection publication failed.");
      throw error;
    }
  }

  #select(mask: TensorState, left: TensorState, right: TensorState, scalarForm = false): Tensor {
    const states = [mask, left, right];
    for (const state of states) {
      assertTensorOpen(state);
      if (state.session !== this) throw new TabgradError("DIFFERENT_SESSION", "Selection inputs must belong to this session.");
    }
    const loweredKind = selectionKind(left.value, right.value);
    const definition = loweredKind === "where-f32" ? WHERE_OPERATION : { ...WHERE_OPERATION, loweredKind };
    const admitted = this.#admitSelection(definition, states.map(state => state.value));
    const history = this.#recording && (left.requiresGrad || right.requiresGrad)
      ? this.#history.record(admitted.outputMetadata.shape, pointwiseDerivative(WHERE_DERIVATIVE, admitted.broadcast,
        false, loweredKind === "where-f32" && !scalarForm ? "standard" : "pytorch"),
        [null, left.history, right.history], admitted.record.inputs, [], admitted.outputMetadata.dtype) : null;
    return this.#recordOperation(admitted, history);
  }

  #selectScalars(mask: TensorState, left: TensorState | WrappedSelectionOperand,
    right: TensorState | WrappedSelectionOperand): Tensor {
    this.#assertOpen();
    assertTensorOpen(mask);
    if (mask.session !== this) throw new TabgradError("DIFFERENT_SESSION", "Selection inputs must belong to this session.");
    const tensorOperand = (candidate: TensorState | WrappedSelectionOperand) => "category" in candidate ? candidate : candidate.value;
    const dtype = selectionScalarType(tensorOperand(left), tensorOperand(right));
    const owned: Tensor[] = [];
    const admit = (operand: TensorState | WrappedSelectionOperand) => {
      if (!("category" in operand)) return operand;
      const payload = hostTensorPayload(dtype, 1, encodeSelectionScalar(operand, dtype));
      const handle = this.#importTensor(payload, [], mask.value.device, false);
      owned.push(handle);
      return requireTensorState(handle);
    };
    let result: Tensor | undefined, failures: unknown[] | undefined;
    try { result = this.#select(mask, admit(left), admit(right), true); }
    catch (error) { failures = [error]; }
    for (const handle of owned) {
      try { handle.close(); } catch (error) { (failures ??= []).push(error); }
    }
    if (failures !== undefined) {
      try { result?.close(); } catch (error) { failures.push(error); }
      throwCleanupFailures(failures, "Scalar selection and cleanup failed.");
    }
    return result!;
  }

  tensor(data: Iterable<number> | ArrayLike<number>, options?: TensorOptions): Tensor;
  tensor(data: TensorData<number | boolean>, options: TensorOptions & { readonly dtype: "bool" }): Tensor;
  tensor(data: TensorData<number | bigint>, options: TensorOptions & { readonly dtype: "int32" | "int64" }): Tensor;
  tensor(data: TensorData, options: TensorOptions = {}): Tensor {
    this.#assertOpen();
    if (options.requiresGrad !== undefined && typeof options.requiresGrad !== "boolean") {
      throw new TypeError("requiresGrad must be a boolean.");
    }
    const dtype = options.dtype === undefined ? "float32" : options.dtype;
    if (!isTensorDType(dtype)) {
      throw new TabgradError(
        "UNSUPPORTED_DTYPE",
        "Tensor creation requires a supported explicit dtype.",
        { operation: "tensor", contract: "supported-dtype", dtype },
      );
    }
    const device = options.device ?? "cpu";
    const backend = this.#backendFor(device, "tensor");
    if (options.requiresGrad === true) this.#requireGradients(backend, "tensor", dtype);
    if (options.layout !== undefined && options.layout !== "contiguous") {
      throw new TabgradError(
        "UNSUPPORTED_LAYOUT",
        "This runtime slice supports only contiguous tensors.",
        {
          operation: "tensor",
          contract: "contiguous-layout",
          layout: options.layout,
        },
      );
    }

    assertBackendStorage(backend.capabilities, dtype, "tensor");
    const payload = captureTensorData(data, dtype);
    if (device === "webgpu" && payload.bytes.byteLength > backend.capabilities.maximumTensorBytes) {
      throw new TabgradError("RESOURCE_EXHAUSTED", "Tensor exceeds the selected device's buffer limit.", {
        operation: "tensor", device, byteLength: payload.bytes.byteLength,
        maximumTensorBytes: backend.capabilities.maximumTensorBytes,
      });
    }
    const shape = copyTensorShape(options.shape, payload.elements);
    return this.#importTensor(payload, shape, device, options.requiresGrad === true);
  }

  #importTensor(payload: HostTensorPayload, shape: readonly number[], device: TensorDevice, tracked: boolean): Tensor {
    const value = new TensorValue({
      shape,
      dtype: payload.dtype,
      device,
      layout: "contiguous",
    }, null);
    this.#registerValue(value);
    this.#materializations.setHost(value, payload);
    const handle = this.#createHandle(value, null, tracked);
    if (tracked) {
      const identity = requireTensorState(handle).identity;
      identity.entry = this.#history.leaf(value.shape, identity, value.dtype);
    }
    return handle;
  }

  /** Return lazy first-order gradients without automatic leaf accumulation. */
  grad(output: Tensor, inputs: readonly Tensor[], gradient?: Tensor): Tensor[] {
    const argumentCount = arguments.length;
    return this.#withGradientScope(() => this.#gradImpl(output, inputs, gradient, argumentCount));
  }

  #withGradientScope<T>(callback: () => T): T {
    const outermost = this.#gradientSurplus === Infinity;
    this.#gradientDepth += 1;
    try { return withTensorFinalizerScope(callback); }
    finally {
      this.#gradientDepth -= 1;
      // Nested calls can leave live owners behind. Only the outer call
      // releases unspent headroom, including on a failed prefix.
      if (outermost) this.#gradientSurplus = Infinity;
    }
  }

  #gradImpl(output: Tensor, inputs: readonly Tensor[], gradient: Tensor | undefined, argumentCount: number): Tensor[] {
    this.#assertOpen();
    if (argumentCount < 2 || argumentCount > 3 || !Array.isArray(inputs) || inputs.length === 0) {
      throw new TypeError("grad requires one output and a nonempty array of input tensors, plus an optional seed.");
    }
    const result = this.#gradientInput(output);
    // Preserve array methods' single ToLength conversion and allocation phase.
    const length = +inputs.length;
    const inputCount = Math.min(Math.max(Math.trunc(length) || 0, 0), Number.MAX_SAFE_INTEGER);
    const requested: TensorState[] = new Array(inputCount);
    for (let index = 0; index < inputCount; index += 1) {
      requested[index] = this.#gradientInput(index in inputs ? inputs[index] : undefined);
    }
    if (result.history === null || requested.some((input) => !input.requiresGrad)) {
      throw new TabgradError("GRADIENT_NOT_TRACKED", "Output and requested inputs must require gradients.");
    }
    const explicitSeed = gradient === undefined ? undefined : this.#gradientInput(gradient, result.value.dtype);
    if (explicitSeed !== undefined) {
      if (explicitSeed.requiresGrad) {
        throw new TabgradError("UNSUPPORTED_GRADIENT", "The gradient seed must not require gradients.");
      }
      if (!equalTensorShapes(result.value.shape, explicitSeed.value.shape)) {
        throw new TabgradError("SHAPE_MISMATCH", "The gradient seed must match the output shape.");
      }
      if (result.value.device !== explicitSeed.value.device) {
        throw new TabgradError("UNSUPPORTED_DEVICE", "The gradient seed must match the output device.", {
          operation: "grad", device: explicitSeed.value.device,
        });
      }
    } else if (tensorElementCount(result.value.shape) !== 1) {
      throw new TabgradError("INVALID_GRADIENT", "An implicit gradient requires an output with exactly one element.");
    }
    // A tracked no-grad view is an unused input, never a fabricated leaf.
    if (requested.some((input) => input.history === null)) {
      throw new TabgradError("UNUSED_INPUT", "A requested input has no derivative accumulator.");
    }
    const plan = this.#history.plan(result.history, requested.map((input) => input.history!));
    const destinations = new Set<TensorIdentity>();
    const effects = this.#reserveGradientEffects(plan.order, destinations);
    const effectControls = this.#gradientControlBound(plan.order, destinations, effects);
    const outcomes = captureWriterOutcomes([result.value.outcomes, ...plan.outcomes, explicitSeed?.value.outcomes ?? []]);
    if (outcomes.length !== 0 || effects !== 0) {
      this.#checkGradientCapacity(plan, explicitSeed, requested.length * 4, outcomes.length + effectControls, effects, destinations,
        result.value.device, "grad");
    }
    const seed = this.#gradientSeed(result, explicitSeed, false);
    this.#attachTensorControls(seed, [result.value.outcomes, explicitSeed?.value.outcomes ?? []]);
    try {
      const gradients = this.#history.execute(plan, seed, this.#derivativeOperations(result.value.device),
        effects === 0 && this.#writers.references === 0 ? undefined
          : (node, incoming, traversed) => this.#receiveGradient(node, incoming, traversed, destinations));
      for (const gradient of gradients) {
        this.#attachTensorControls(gradient, [outcomes]);
      }
      return gradients;
    } finally { seed.close(); }
  }

  #gradientInput(handle: unknown, seedFor?: TensorDType): TensorState {
    const state = requireTensorState(handle);
    assertTensorOpen(state);
    if (state.session !== this) {
      throw new TabgradError("DIFFERENT_SESSION", "Gradient tensors must belong to this session.");
    }
    const backend = this.#backendFor(state.value.device, "grad");
    const dtype = state.value.dtype;
    if (seedFor !== undefined && seedFor !== dtype) {
      if (!isCompactGradientDType(seedFor) || !supportsBackendComputation(backend.capabilities, gradientCastKind(dtype, seedFor))) {
        throw new TabgradError("UNSUPPORTED_GRADIENT", "The gradient seed dtype is not supported for this output.");
      }
    } else this.#requireGradients(backend, "grad", dtype);
    return state;
  }

  #gradientSeed(result: TensorState, explicit: TensorState | undefined, backward: boolean): Tensor {
    const { shape, dtype, device } = result.value;
    if (explicit === undefined) return this.tensor([1], { shape, dtype, device });
    if (explicit.value.dtype !== dtype) return this.#castGradient(explicit.value, dtype);
    const seed = backward ? this.#borrowValue(explicit.value) : this.#detachedAlias(explicit.identity, false, true);
    const identity = requireTensorState(seed).identity;
    this.#bindIncomingIdentity(identity, explicit.identity);
    if (backward) {
      identity.acquisitionFamily = explicit.family;
      identity.acquisitionProjection = explicit.identity.projectScalar;
      identity.incomingDense = explicit.identity.incomingDense;
      identity.incomingZeroStride = explicit.identity.incomingZeroStride;
    }
    return seed;
  }

  #castGradient(source: TensorValue, target: TensorDType): Tensor {
    const definition = isGradientDType(target) && GRADIENT_CAST_OPERATIONS.get(gradientCastKind(source.dtype, target));
    if (!definition) throw new TabgradError("UNSUPPORTED_GRADIENT", "The derivative cannot be converted to its receiver dtype.");
    const inputs = [source];
    this.#requireComputation(inputs, definition);
    const outputMetadata = { dtype: target, shape: source.shape, device: source.device, layout: source.layout };
    this.#checkOutputCapacity(definition, outputMetadata);
    this.#checkCapturedAdmission("contribution", inputs, source.shape, 0, target);
    return this.#recordOperation({ record: new OperationRecord(definition, inputs), outputMetadata });
  }

  #assignGradient(owner: TensorState, handle: unknown): void {
    let assigned: TensorIdentity | null = null;
    if (handle !== null) {
      const state = this.#gradientInput(handle);
      this.#requireGradientState(owner.value, "grad assignment");
      this.#requireGradientState(state.value, "grad assignment");
      if (state.identity === owner.identity) throw new TabgradError("INVALID_GRADIENT", "A tensor cannot be its own gradient.");
      if (owner.value.device !== state.value.device) {
        throw new TabgradError("UNSUPPORTED_DEVICE", "Assigned gradient must match its owner's device.", {
          operation: "grad assignment", device: state.value.device,
        });
      }
      if (!equalTensorShapes(owner.shape, state.shape)) throw new TabgradError("SHAPE_MISMATCH", "Assigned gradient must match its owner's shape.");
      if (owner.value.dtype !== state.value.dtype) {
        throw new TabgradError("INVALID_GRADIENT", "Assigned gradient is outside the supported default type relation.");
      }
      assigned = state.identity;
    }
    if (assigned !== null && assigned !== owner.identity.gradient) this.#checkUpdateCapacity(1);
    this.#replaceGradient(owner.identity, assigned);
  }

  #replaceGradient(owner: TensorIdentity, assigned: TensorIdentity | null): void {
    const previous = owner.gradient;
    if (previous === assigned) return;
    if (assigned !== null) { this.#retainIdentity(assigned); this.#associationOwners += 1; }
    owner.gradient = assigned;
    if (owner.exposures !== 0) {
      if (previous !== null) previous.exposedGradientOwners -= 1;
      if (assigned !== null) assigned.exposedGradientOwners += 1;
    } else if (assigned !== null) {
      // The source itself may be unreachable even if the new target is public.
      this.#traceRequired = true;
    }
    if (previous !== null) {
      this.#associationOwners -= 1;
      try { this.#releaseIdentity(previous); }
      finally { this.#scheduleCollection(); }
    }
  }

  #moveRetention(identity: TensorIdentity, previous: DerivativeNode<TensorValue> | null,
    next: DerivativeNode<TensorValue> | null): void {
    if (previous === next) return;
    if (previous !== null && this.#associationOwners !== 0) this.#historyLost = true;
    if (!identity.retained) return;
    if (previous !== null) this.#retainedEntries.delete(previous);
    if (next !== null) this.#retainedEntries.set(next, new WeakRef(identity));
  }

  #backward(result: TensorState, seedHandle: unknown, options: unknown): void {
    this.#withGradientScope(() => this.#backwardImpl(result, seedHandle, options));
  }

  #backwardImpl(result: TensorState, seedHandle: unknown, options: unknown): void {
    assertTensorOpen(result);
    this.#requireGradientState(result.value, "backward");
    if (options !== undefined && (options === null || typeof options !== "object" || Array.isArray(options))) {
      throw new TypeError("backward options must be an object.");
    }
    const selected = options as BackwardOptions | undefined;
    if (selected !== undefined) {
      for (const key of Object.keys(selected)) {
        if (!["inputs", "retainGraph", "createGraph"].includes(key)) throw new TypeError("Unknown backward option.");
      }
      for (const mode of [selected.retainGraph, selected.createGraph]) {
        if (mode !== undefined && typeof mode !== "boolean") throw new TypeError("Backward mode options must be booleans.");
        if (mode === true) throw new TabgradError("UNSUPPORTED_GRADIENT", "Retained and higher-order backward are unsupported.");
      }
      if (selected.inputs !== undefined && (!Array.isArray(selected.inputs) || selected.inputs.length === 0)) {
        throw new TypeError("backward inputs must be a nonempty array.");
      }
    }
    const explicitSeed = seedHandle === undefined ? undefined : this.#gradientInput(seedHandle, result.value.dtype);
    if (explicitSeed !== undefined && !equalTensorShapes(result.shape, explicitSeed.shape)) {
      throw new TabgradError("SHAPE_MISMATCH", "Gradient seed must match output shape.");
    }
    if (explicitSeed !== undefined && result.value.device !== explicitSeed.value.device) {
      throw new TabgradError("UNSUPPORTED_DEVICE", "The gradient seed must match the output device.", {
        operation: "backward", device: explicitSeed.value.device,
      });
    }
    if (explicitSeed === undefined && tensorElementCount(result.shape) !== 1) {
      throw new TabgradError("INVALID_GRADIENT", "An implicit gradient requires an output with exactly one element.");
    }
    const output = result.history;
    if (output === null) throw new TabgradError("GRADIENT_NOT_TRACKED", "Output must require gradients and have derivative history.");
    const destinations = new Set<TensorIdentity>();
    const targets: DerivativeNode<TensorValue>[] = [];
    if (selected?.inputs !== undefined) {
      for (const handle of selected.inputs) {
        const state = this.#gradientInput(handle);
        this.#requireGradientState(state.value, "grad");
        if (!state.requiresGrad) throw new TabgradError("GRADIENT_NOT_TRACKED", "Requested input must require gradients.");
        const entry = state.history;
        if (!state.identity.trueLeaf && entry !== null) {
          state.identity.retained = true;
          this.#retainedEntries.set(entry, new WeakRef(state.identity));
        }
        destinations.add(state.identity);
      }
    }
    if (selected?.inputs === undefined) {
      const seen = new Set<DerivativeNode<TensorValue>>();
      const pending = [output];
      while (pending.length !== 0) {
        const node = pending.pop()!;
        if (seen.has(node)) continue;
        seen.add(node);
        if (node.leafOwner instanceof TensorIdentity) destinations.add(node.leafOwner);
        // A path ending at a former accumulator or disconnected view still
        // executes saved-value checks and retention hooks.
        let terminal = true;
        for (const input of node.inputs) if (input !== null) {
          terminal = false;
          pending.push(input);
        }
        if (terminal && node.leafOwner === undefined) targets.push(node);
      }
    }
    const requestedCount = destinations.size + targets.length;
    for (const identity of destinations) if (identity.entry !== null) targets.push(identity.entry);
    const plan = this.#history.plan(output, targets, true);
    if (plan.order.length === 0) return;
    if (this.#mutationFailure !== undefined) {
      throw new TabgradError("MUTATION_FAILED", "A failed write prevents further updates in this session.", {}, this.#mutationFailure.error);
    }
    const effects = this.#reserveGradientEffects(plan.order, destinations);
    const controls = captureWriterOutcomes([result.value.outcomes, explicitSeed?.value.outcomes ?? []]).length
      + this.#gradientControlBound(plan.order, destinations, effects);
    this.#checkGradientCapacity(plan, explicitSeed, requestedCount * 10, controls, effects, destinations, result.value.device, "backward");
    const seed = this.#gradientSeed(result, explicitSeed, true);
    // PyTorch retains its root seed during backward. A pass-through edge
    // must not acquire it, while a true derivative view owns a new identity.
    const borrowedSeed = isCompactGradientDType(result.value.dtype) ? requireTensorState(seed).identity.incomingIdentity : undefined;
    this.#attachTensorControls(seed, [result.value.outcomes, explicitSeed?.value.outcomes ?? []]);
    try {
      const returned = this.#history.execute(plan, seed, this.#derivativeOperations(result.value.device),
        (node, incoming, traversed) => this.#receiveGradient(node, incoming, traversed, destinations, borrowedSeed), true, false);
      for (const handle of returned) handle.close();
    } finally { seed.close(); }
  }

  #checkGradientCapacity(plan: DerivativePlan<TensorValue>, explicitSeed: TensorState | undefined,
    requestedOwners: number, controls: number, effects: number, destinations: ReadonlySet<TensorIdentity>,
    device: TensorDevice, mode: "grad" | "backward"): void {
    const demand = planDerivativeResources(plan, effects, DERIVATIVE_CAPTURE_POLICY);
    const output = plan.order.at(-1)!;
    const seedBytes = explicitSeed === undefined ? tensorByteLength(output.dtype, 1)
      : explicitSeed.value.dtype !== output.dtype ? tensorByteLength(output.dtype, tensorElementCount(output.shape)) : 0;
    const additionalBytes = seedBytes + demand.backingBytes;
    const slots = demand.ownerSlots + requestedOwners + 10;
    let additionalOwners = slots * (controls + 1);
    const refinedOwners = slots * (controls - effects + 1) + effects * 4;
    const owners = this.#updateOwnerCount();
    // Only reconsider an owner refusal. Ordinary admission must not inspect
    // mutable dispatch or walk the selected plan again.
    if (owners + additionalOwners > this.#updateLimits.owners
      && owners + refinedOwners <= this.#updateLimits.owners
      && this.#liveBackingBytes + additionalBytes <= this.#updateLimits.backingBytes
      && (device === "cpu" || (mode === "backward" && explicitSeed === undefined && controls === effects
        && this.#gradientSurplus === Infinity))
      && this.#requestHead === undefined && !this.#advancing
      && this.#onProgramFormed === undefined && this.#beforeCopyPublication === undefined
      && hasCanonicalRuntimeDispatch(this) && hasCanonicalWriterDispatch(this.#writers)) {
      const isolated = device === "cpu"
        ? hasCanonicalCpuDispatch(this.#backend)
          && plan.order.every(node => node.dtype === "float32")
          && plan.order.every(node => hasCanonicalDerivativeControls(node.recipe)
            || hasCanonicalPointwiseControls(node.recipe!))
          && (isPreparedCanonicalCpuBackend(this.#backend)
            || this.#hostAliasGradientPlan(plan, destinations, explicitSeed))
        : this.#isolatedGpuGradientPlan(plan, destinations, effects);
      if (isolated) additionalOwners = refinedOwners;
    }
    this.#checkUpdateCapacity(additionalOwners, additionalBytes, "derivative");
  }

  #isolatedGpuGradientPlan(plan: DerivativePlan<TensorValue>, destinations: ReadonlySet<TensorIdentity>,
    effects: number): boolean {
    // Failed writes already bar backward. Without pending copies, older
    // writers count as live owners but success never enters a new capture.
    // Deferred materialization can spend only surplus owners on optional pins.
    // A published local read may still own drain pins. Connected progress can
    // retire requests synchronously, so require both ledgers idle there.
    if (this.#pendingCopies !== 0 || this.#retiring || this.#beforeReadback !== undefined
      || !hasCanonicalGradientClassDispatch() || !hasCanonicalPointwiseDispatch()
      || !hasCanonicalHistoryDispatch(this.#history) || !hasCanonicalTensorDispatch() || !hasCanonicalValueDispatch()
      || !hasCanonicalProgramDispatch() || !hasCanonicalRequestDispatch() || !hasCanonicalTicketDispatch()
      || this.#gpuBackend === undefined || !hasCanonicalWebGpuDispatch(this.#gpuBackend)
      || (this.#gpuBackend.synchronousObservation && this.#requestLeases !== 0)) return false;

    // A fresh leaf installs its writer on a separate gradient identity *after*
    // source capture. No edge or returned result reads that identity. Even
    // suspended acquisitions therefore fit the existing four slots per effect.
    if (effects !== destinations.size) return false;
    let leafEdges = 0;
    for (const node of plan.order) {
      const receiver = this.#gradientReceiver(node, destinations);
      if (node.recipe === null) {
        if (!receiver?.trueLeaf || receiver.retired || receiver.entry !== node || receiver.gradient !== null) return false;
        continue;
      }
      if (receiver !== undefined || (node.recipe !== MATMUL_DERIVATIVE && node.recipe !== SUM_DERIVATIVE
        && !(hasCanonicalPointwiseControls(node.recipe) && node.recipe.pointwise?.aliasesIncoming === false))) return false;
      for (const input of node.inputs) {
        if (input === null) continue;
        if (!plan.needed.has(input)) return false;
        if (input.recipe === null) leafEdges += 1;
      }
    }
    // Each reachable leaf has at least one edge. Equality excludes repeated
    // leaf inputs without allocating another set proportional to the graph.
    return leafEdges === effects;
  }

  #hostAliasGradientPlan(plan: DerivativePlan<TensorValue>, destinations: ReadonlySet<TensorIdentity>,
    explicitSeed: TensorState | undefined): boolean {
    if (explicitSeed !== undefined && this.#materializations.get(explicitSeed.value)?.kind !== "host") return false;
    let edges = 0;
    for (const node of plan.order) {
      const pointwise = node.recipe?.pointwise;
      if (pointwise !== undefined && (!pointwise.aliasesIncoming || node.inputs.some((input, position) =>
        input !== null && plan.needed.has(input) && !pointwise.receivers[position]!.exact))) return false;
      if (pointwise === undefined && node.recipe !== null && node.recipe !== IDENTITY_DERIVATIVE
        && node.recipe !== COPY_DERIVATIVE && node.recipe !== COPY_SLICES_DERIVATIVE) return false;
      const owner = this.#gradientReceiver(node, destinations);
      if (owner !== undefined && owner.gradient !== null) return false;
      for (const input of node.inputs) if (input !== null && plan.needed.has(input)) edges += 1;
    }
    // A selected DAG with M-1 input positions needs no contribution combines.
    return edges === plan.order.length - 1;
  }

  #reserveGradientEffects(nodes: readonly DerivativeNode<TensorValue>[], destinations: ReadonlySet<TensorIdentity>): number {
    let effects = 0;
    for (const node of nodes) if (this.#gradientReceiver(node, destinations) !== undefined) effects += 1;
    if (this.#pendingCopies + effects > this.#updateLimits.pendingCopies) {
      throw new TabgradError("RESOURCE_EXHAUSTED", "Differentiation exceeds pending-effect capacity.");
    }
    return effects;
  }

  #gradientControlBound(nodes: readonly DerivativeNode<TensorValue>[], destinations: ReadonlySet<TensorIdentity>, effects: number): number {
    // Live plan/gradient captures retain ledger references. Without any such
    // captures, only the newly planned writers contribute to this bound.
    if (this.#writers.references === 0) return effects;
    // Include existing node/prior-gradient controls and one new writer per
    // destination. Declared construction/topology demand bounds captures;
    // the current twenty-slot policy floor remains independently conservative.
    const groups = nodes.flatMap(node => [node.outcomes, this.#gradientReceiver(node, destinations)?.gradient?.value.outcomes ?? []]);
    return captureWriterOutcomes(groups).length + effects;
  }

  #receiveGradient(node: DerivativeNode<TensorValue>, incoming: Tensor, traversed: boolean,
    destinations: ReadonlySet<TensorIdentity>, borrowedSeed?: TensorIdentity["incomingIdentity"]): void {
    // Earlier ready leaves may already have published their contributions.
    if (node.formerAccumulator?.moved) {
      throw new TabgradError("INVALID_GRADIENT", "leaf variable has been moved into the graph interior");
    }
    if (traversed) this.#attachTensorControls(incoming, [node.outcomes]);
    const owner = this.#gradientReceiver(node, destinations);
    if (owner !== undefined && !owner.retired) this.#accumulateGradient(owner, incoming,
      owner.trueLeaf && this.#canAcquireIncoming(requireTensorState(incoming).identity, borrowedSeed));
  }

  #gradientReceiver(node: DerivativeNode<TensorValue>, destinations: ReadonlySet<TensorIdentity>): TensorIdentity | undefined {
    return node.leafOwner instanceof TensorIdentity && destinations.has(node.leafOwner)
      ? node.leafOwner.requiresGrad ? node.leafOwner : undefined : this.#retainedEntries.get(node)?.deref();
  }

  #detachedAlias(source: TensorIdentity, acquire = false, preserveView = false): Tensor {
    const family = acquire ? source.acquisitionFamily ?? source.family : source.family;
    family.identities += 1;
    const base = preserveView ? source.base : null;
    if (base !== null) this.#retainIdentity(base);
    const identity = new TensorIdentity(family, source.value, null, false, base, preserveView && source.specialView);
    identity.projectScalar = acquire ? source.acquisitionProjection ?? source.projectScalar : source.projectScalar;
    identity.acquisitionProjection = source.acquisitionProjection;
    identity.incomingDense = source.incomingDense;
    identity.incomingZeroStride = source.incomingZeroStride;
    if (acquire || preserveView) this.#setIdentityControls(identity, source.value.outcomes);
    this.#identities.add(identity);
    return this.#expose(identity);
  }

  #noGradContribution<T>(operation: (admission: CaptureAdmission) => T): T {
    // A replacement noGrad can retain or repeat the supplied callback.
    // The recipe pays for just one synchronous call.
    let admission: CaptureAdmission = "contribution";
    try {
      return this.noGrad(() => {
        const current = admission;
        admission = "independent";
        return operation(current);
      });
    } finally { admission = "independent"; }
  }

  // Only the operation selected by the derivative recipe can draw on its
  // reservation. Preserve mutable dispatch without lending the reservation
  // to unrelated calls made by an override or by a publication callback.
  #derivativeBinary(name: "mul" | "add", left: Tensor, right: Tensor): Tensor {
    return this.#noGradContribution(admission => {
      const method = left[name];
      if (method !== canonicalTensorMethods[name]) return Reflect.apply(method, left, [right]);
      return this.#binary(DEFAULT_BINARY_OPERATIONS[name], requireTensorState(left), right, admission);
    });
  }

  #derivativeView(value: Tensor, shape: readonly number[]): Tensor {
    return this.#noGradContribution(admission => {
      const method = value.view;
      if (method !== canonicalTensorMethods.view) return Reflect.apply(method, value, [shape]);
      return this.#view(requireTensorState(value), shape, admission);
    });
  }

  #derivativeOperations(device: TensorDevice = "cpu") {
    return {
      shape: (value: Tensor) => requireTensorState(value).shape,
      receive: (value: Tensor, projection: ReceivingGeometry, rule: ReceivingRule) => this.#receivePointwise(value, projection, rule),
      normalize: (value: Tensor, dtype: TensorDType) => {
        const source = requireTensorState(value).value;
        return source.dtype === dtype ? value : this.#castGradient(source, dtype);
      },
      borrow: (value: TensorValue) => this.#borrowValue(value),
      clone: (value: Tensor, shape: readonly number[]) => this.#cloneDerivative(value, shape),
      rebase: (value: Tensor, shape: readonly number[]) => this.#rebaseDerivative(value, shape),
      add: (left: Tensor, right: Tensor) => this.#combineIncoming(left, right),
      mul: (left: Tensor, right: Tensor) => this.#derivativeBinary("mul", left, right),
      selectMask: (mask: Tensor, incoming: Tensor, whenTrue: boolean) => {
        const seed = requireTensorState(incoming).value;
        if (!isGradientDType(seed.dtype)) throw new TabgradError("UNSUPPORTED_GRADIENT", "Selection requires a floating gradient.");
        const kind = `where-${whenTrue ? "then" : "else"}-gradient-${MASK_GRADIENT_SUFFIX[seed.dtype]}` as const;
        return this.#recordOperation(this.#admitSelection(maskGradientOperations.get(kind)!,
          [requireTensorState(mask).value, seed], "contribution"));
      },
      indexSelectionGradient: (incoming: Tensor, indices: Tensor, shape: readonly number[], axis: number) =>
        this.#indexSelectionGradient(incoming, indices, shape, axis),
      matmul: (left: Tensor, right: Tensor, transpose: "left" | "right") => this.#noGradContribution(admission => this.#binary(
        transpose === "left" ? MATMUL_LEFT_TRANSPOSED_OPERATION : MATMUL_RIGHT_TRANSPOSED_OPERATION,
        requireTensorState(left), right, admission,
      )),
      view: (value: Tensor, shape: readonly number[]) => this.#derivativeView(value, shape),
      pass: (value: Tensor, shape: readonly number[]) => {
        const state = requireTensorState(value);
        if (!equalTensorShapes(state.shape, shape)) return this.#derivativeView(value, shape);
        const source = state.identity;
        const result = this.#detachedAlias(source, false, true);
        const identity = requireTensorState(result).identity;
        this.#bindIncomingIdentity(identity, source);
        identity.incomingDense = source.incomingDense;
        identity.acquisitionFamily = source.acquisitionFamily;
        identity.acquisitionProjection = source.acquisitionProjection;
        return result;
      },
      expand: (value: Tensor, shape: readonly number[]) => this.#expandIncoming(value, shape),
      zeros: (shape: readonly number[]) => this.#zeros(shape, device),
      close: (value: Tensor) => value.close(),
      inherit: (value: Tensor, source: Tensor) => this.#attachTensorControls(value, [requireTensorState(source).value.outcomes]),
    };
  }

  #receivePointwise(value: Tensor, projection: ReceivingGeometry, rule: ReceivingRule): Tensor {
    const state = requireTensorState(value);
    const inputs = [state.value];
    const definition = rule === "pytorch" && isGradientDType(state.value.dtype)
      ? orderedReceivingOperations[state.value.dtype] : RECEIVE_OPERATION;
    const dtype = this.#requireComputation(inputs, definition);
    this.#checkCapturedAdmission("contribution", inputs, projection.shape, 0, dtype);
    const base = this.#recordOperation({ record: new OperationRecord(definition, inputs),
      outputMetadata: { shape: projection.shape, dtype, device: state.value.device, layout: state.value.layout } });
    if (equalTensorShapes(projection.shape, projection.originalShape)) return base;
    // Scalars are plain; non-scalar rank restoration has a fresh no-grad base.
    let result: Tensor | undefined, failures: unknown[] | undefined;
    try { result = projection.originalShape.length === 0 ? this.#cloneDerivative(base, [])
      : this.#derivativeView(base, projection.originalShape); }
    catch (error) { failures = [error]; }
    try { base.close(); }
    catch (error) { (failures ??= []).push(error); }
    if (failures !== undefined) {
      if (result !== undefined) try { result.close(); } catch (error) { failures.push(error); }
      throwCleanupFailures(failures, "Receiving reduction and shape restoration failed.");
    }
    return result!;
  }

  #zeros(shape: readonly number[], device: TensorDevice): Tensor {
    if (device === "cpu") return this.tensor(new Float32Array(tensorElementCount(shape)), { shape });
    const scalar = this.tensor([0], { shape: [], device });
    try { return this.#expand(scalar, shape); }
    finally { scalar.close(); }
  }

  #cloneDerivative(value: Tensor, shape: readonly number[], version: 0 | 1 = 0): Tensor {
    const result = this.#borrowValue(requireTensorState(value).value, shape);
    const identity = requireTensorState(result).identity;
    identity.family.version = version;
    identity.family.current.version = version;
    return result;
  }

  #rebaseDerivative(value: Tensor, shape: readonly number[]): Tensor {
    const count = tensorElementCount(shape);
    // Empty native rebasing is plain; nonempty rebasing is a no-grad view.
    const cloned = this.#cloneDerivative(value, count === 0 ? shape : [count], 1);
    if (count === 0) return cloned;
    let result: Tensor | undefined, failures: unknown[] | undefined;
    try { result = this.#derivativeView(cloned, shape); }
    catch (error) { failures = [error]; }
    try { cloned.close(); }
    catch (error) { (failures ??= []).push(error); }
    if (failures !== undefined && result !== undefined) {
      try { result.close(); }
      catch (error) { failures.push(error); }
    }
    throwCleanupFailures(failures, "Rebased derivative construction or cleanup failed.");
    return result!;
  }

  #bindIncomingIdentity(identity: TensorIdentity, source: TensorIdentity): void {
    identity.incomingIdentity.owners -= identity.references;
    identity.incomingIdentity = source.incomingIdentity;
    identity.incomingIdentity.owners += identity.references;
  }

  #canAcquireIncoming(identity: TensorIdentity, borrowed?: TensorIdentity["incomingIdentity"]): boolean {
    return identity.incomingDense && identity.incomingIdentity.owners === 1 && identity.incomingIdentity !== borrowed;
  }

  #combineIncoming(left: Tensor, right: Tensor): Tensor {
    if (!equalTensorShapes(requireTensorState(left).shape, requireTensorState(right).shape)) {
      throw new TabgradError("SHAPE_MISMATCH", "Incoming gradient accumulation requires exact shapes.");
    }
    const source = requireTensorState(left).identity;
    const reusable = this.#canAcquireIncoming(source) && source.family.identities === 1;
    const result = this.#derivativeBinary("add", left, right);
    if (reusable) {
      const identity = requireTensorState(result).identity;
      identity.family.version = source.family.version + 1;
      identity.family.current.version = identity.family.version;
    }
    return result;
  }

  #attachTensorControls(handle: Tensor, groups: readonly (readonly WriterOutcome[])[]): void {
    const identity = requireTensorState(handle).identity;
    if (identity.controls.length === 0 && groups.every(group => group.length === 0)) return;
    this.#installIdentityControls(identity, captureWriterOutcomes([identity.controls, ...groups]));
  }

  #setIdentityControls(identity: TensorIdentity, controls: readonly WriterOutcome[]): void {
    if (identity.controls.length === 0 && controls.length === 0) return;
    this.#installIdentityControls(identity, captureWriterOutcomes([controls]));
  }

  // Install a fresh capture before any callback or suspension. Retain it
  // before releasing the old snapshot, which must be released as acquired.
  #installIdentityControls(identity: TensorIdentity, captured: readonly WriterOutcome[]): void {
    retainWriterOutcomes(captured);
    releaseWriterOutcomes(identity.controls);
    identity.controls = captured;
  }

  #accumulateGradient(owner: TensorIdentity, incoming: Tensor, share: boolean): void {
    if (this.#mutationFailure !== undefined) {
      throw new TabgradError("MUTATION_FAILED", "A failed write prevents further updates in this session.", {}, this.#mutationFailure.error);
    }
    if (!equalTensorShapes(owner.shape, requireTensorState(incoming).shape)) {
      throw new TabgradError("SHAPE_MISMATCH", "A gradient must have its receiver's exact shape.");
    }
    let acquired: Tensor;
    const prior = owner.gradient;
    if (prior !== null && owner.trueLeaf) {
      const state = new TensorState(this, prior, (state) => this.#resolveHistory(state));
      const next = this.#noGradContribution(admission => this.#binary(ADD_OPERATION, state, incoming, admission));
      try { this.#noGradContribution(admission => this.#write(state, next, "gradient", admission)); }
      finally { next.close(); }
      return;
    }
    if (prior !== null) {
      const state = new TensorState(this, prior, (state) => this.#resolveHistory(state));
      acquired = this.#noGradContribution(admission => this.#binary(ADD_OPERATION, state, incoming, admission));
    } else if (share) {
      acquired = this.#detachedAlias(requireTensorState(incoming).identity, true);
    } else {
      acquired = this.#borrowValue(requireTensorState(incoming).value);
      // Leaf detached-clone acquisition starts at one; retained nonleaf
      // cloning starts at zero. Captured metadata must match its new counter.
      const version = owner.trueLeaf ? 1 : 0;
      requireTensorState(acquired).family.version = version;
      requireTensorState(acquired).family.current.version = version;
    }
    try {
      // Acquisition is mandatory too: clearing the slot cannot cancel it.
      const source = requireTensorState(acquired).value;
      const prerequisites = captureWriterOutcomes([source.outcomes]);
      const outcome = this.#writers.create();
      this.#retainValue(source);
      retainWriterOutcomes(prerequisites);
      this.#installIdentityControls(requireTensorState(acquired).identity,
        captureWriterOutcomes([requireTensorState(acquired).identity.controls, [outcome]]));
      this.#pendingCopies += 1;
      this.#enqueueEffect(this.#copyEffect(source, prerequisites, outcome),
        () => this.#retireCopyEffect(source, prerequisites, "Gradient acquisition retirement failed."),
        () => this.#replaceGradient(owner, requireTensorState(acquired).identity));
    } finally { acquired.close(); }
  }

  #backendFor(device: TensorDevice, operation: string): ExecutionBackend {
    const backend = this.#selectBackend(device, operation);
    backend.assertAvailable();
    return backend;
  }

  #selectBackend(device: TensorDevice, operation: string): ExecutionBackend {
    const backend = device === "cpu" ? this.#backend : device === "webgpu" ? this.#gpuBackend : undefined;
    if (backend === undefined) {
      throw new TabgradError("UNSUPPORTED_DEVICE", "The selected device is not enabled in this session.", {
        operation, device, contract: "enabled-device",
      });
    }
    return backend;
  }

  #requireGradients(backend: ExecutionBackend, operation: string, dtype: TensorDType): void {
    if (!backend.capabilities.gradients || !isGradientDType(dtype)) {
      throw new TabgradError("UNSUPPORTED_GRADIENT", "The selected backend does not support gradients.", {
        operation, device: backend.capabilities.device,
      });
    }
  }

  #requireGradientState(value: TensorMetadata, operation: string): void {
    const backend = this.#backendFor(value.device, operation);
    this.#requireGradients(backend, operation, value.dtype);
  }

  #requireBackendComputation(value: TensorValue, definition: NumericalOperationDefinition): void {
    const backend = this.#backendFor(value.device, definition.name);
    if (!supportsBackendComputation(backend.capabilities, definition.loweredKind)) {
      throw new TabgradError("BACKEND_CAPABILITY_MISMATCH", "The selected backend does not support this operation.", {
        operation: definition.name, source: definition.provenanceSource, device: value.device,
      });
    }
  }

  #requireComputation(inputs: readonly TensorValue[], definition: NumericalOperationDefinition): TensorDType {
    const dtype = resolveTensorType(COMPUTATION_SIGNATURES[definition.loweredKind].types, inputs);
    if (dtype === undefined) throw new TabgradError("UNSUPPORTED_DTYPE", "Operation requires its declared tensor types.", {
      operation: definition.name,
    });
    this.#requireBackendComputation(inputs[0]!, definition);
    return dtype;
  }

  #resolveHistory(state: TensorState): DerivativeNode<TensorValue> | null {
    if (!state.isView) return state.identity.activeEntry;
    if (state.specialView && state.requiresGrad && state.historyVersion !== state.family.version) {
      throw new TabgradError("INPLACE_VIEW", "A view created in no_grad was modified in place, or its base was modified while recording.");
    }
    // Creation provenance survives an active child view and is independent
    // of its bound derivative entry. Keep the original epoch even while plain.
    if (state.specialView) return state.viewHistory;
    if (state.historyVersion === state.family.version) return state.viewHistory;
    const previous = state.viewHistory;
    state.viewHistory = state.requiresGrad
      ? this.#history.record(state.shape, REBASED_VIEW_DERIVATIVE, [this.#familyBase(state.identity).activeEntry], [state.value], [], state.value.dtype)
      : null;
    state.historyVersion = state.family.version;
    this.#moveRetention(state.identity, previous, state.viewHistory);
    if (previous !== null) this.#history.release(previous);
    return state.viewHistory;
  }

  #validateSavedValue(value: TensorValue): void {
    const error = savedValueError(value);
    if (error === "SAVED_DETACHED") {
      throw new TabgradError(error, "A saved tensor was detached in place.");
    }
    if (error === "SAVED_VERSION_MISMATCH") {
      throw new TabgradError(error, "A tensor saved for differentiation was modified in place.", {
        expectedVersion: value.version, actualVersion: value.versionCounter!.value,
      });
    }
  }

  #borrowValue(value: TensorValue, shape: readonly number[] = value.shape): Tensor {
    const captured = new TensorValue({ ...value, shape }, null, value.storage);
    captured.references = 0;
    // The common fresh-owner path filters completed controls before retaining.
    // No user callback or suspension occurs between capture and ownership.
    captured.outcomes = value.outcomes;
    this.#retainValue(captured);
    return this.#createHandle(captured);
  }

  #copy(destination: TensorState, sourceHandle: unknown): void {
    this.#write(destination, sourceHandle, "copy");
  }

  #write(destination: TensorState, sourceHandle: unknown, kind: "copy" | "scalar-fill" | "gradient",
    admission: CaptureAdmission = "independent", boundary?: symbol): void {
    assertTensorOpen(destination);
    const source = requireTensorState(sourceHandle);
    assertTensorOpen(source);
    if (source.session !== this) throw new TabgradError("DIFFERENT_SESSION", "Copy tensors must belong to this session.");
    if (destination.value.device !== source.value.device) {
      throw new TabgradError("UNSUPPORTED_DEVICE", "Persistent copy requires tensors on the same device.");
    }
    const validTypes = kind === "gradient" ? isGradientDType(destination.value.dtype) && destination.value.dtype === source.value.dtype
      : resolveTensorType(PERSISTENT_COPY_TYPES, [destination.value, source.value]) !== undefined;
    if (!validTypes) {
      throw new TabgradError("UNSUPPORTED_DTYPE", "Persistent copy requires its supported tensor type relation.");
    }
    if (this.#recording && destination.specialView && (destination.requiresGrad || source.requiresGrad)) {
      throw new TabgradError("INPLACE_VIEW", "A view created in no_grad cannot be updated while recording gradients.");
    }
    // A detached base has no entry but is still leaf-like for its tracked views.
    if (this.#recording && destination.requiresGrad && (this.#familyBase(destination.identity).entry?.recipe ?? null) === null) {
      throw new TabgradError("INPLACE_GRADIENT", "A leaf requiring gradients, or its view, cannot be updated while recording.");
    }
    if (this.#mutationFailure !== undefined) {
      throw new TabgradError("MUTATION_FAILED", "A failed write prevents further updates in this session.", {}, this.#mutationFailure.error);
    }
    if (kind !== "scalar-fill" && destination.identity.projectScalar !== undefined && tensorElementCount(destination.shape) > 1
      && !(source.identity.projectScalar !== undefined && source.family === destination.family && equalTensorShapes(destination.shape, source.shape))) {
      throw new TabgradError("OVERLAPPING_COPY", "Copy destination has overlapping elements referring to a single memory location.");
    }
    const receivingShape = kind === "scalar-fill" ? destination.family.current.shape : destination.shape;
    if (!equalTensorShapes(receivingShape, source.shape)) {
      throw new TabgradError("SHAPE_MISMATCH", "Copy requires equal tensor shapes.");
    }
    const previous = destination.family.current;
    const versionOnly = kind !== "scalar-fill" && destination.identity.projectScalar !== undefined;
    const sourceValue = source.value;
    const captured = versionOnly && tensorElementCount(destination.shape) > 1 ? previous : sourceValue;
    const prerequisites = captureWriterOutcomes([previous.outcomes, destination.identity.controls, sourceValue.outcomes]);
    const base = this.#familyBase(destination.identity);
    const previousHistory = base.entry;
    const previousInput = base.activeEntry;
    const tracked = this.#recording && (destination.requiresGrad || source.requiresGrad);
    // New family and source pins, writer, request, possible failure. A
    // fresh snapshot also retains its own unresolved controls.
    const sourceControls = captured.references === 0 && captured.outcomes.length !== 0
      ? captureWriterOutcomes([captured.outcomes]).length : 0;
    let owners = 5 + prerequisites.length + sourceControls;
    if (tracked) {
      // Copy entry, new writer, prior controls, old destination edge and
      // source edge with a possible first leaf-owner acquisition.
      owners += 2 + prerequisites.length + Number(previousInput !== null) + (source.requiresGrad ? 2 : 0);
      if (destination.isView) owners += 3; // Rebased entry, base edge and new writer.
      if (source.isView && source.requiresGrad && source.historyVersion !== source.family.version) {
        owners += 3 + prerequisites.length; // Resolve the stale source before recording the copy.
      }
    }
    this.#checkUpdateCapacity(Math.max(9 + prerequisites.length * 2, owners), 0,
      admission === "contribution" ? "contribution" : "effect");
    if (this.#pendingCopies >= this.#updateLimits.pendingCopies || destination.family.version >= Number.MAX_SAFE_INTEGER) {
      throw new TabgradError("RESOURCE_EXHAUSTED", "Persistent copy admission exceeds its pending-count or version capacity.");
    }
    const outcome = this.#writers.create();
    const history = tracked
      ? this.#history.record(base.shape, destination.isView ? COPY_SLICES_DERIVATIVE : COPY_DERIVATIVE, [previousInput, source.history], [previous, captured], [outcome])
      : previousHistory;
    const next = new TensorValue({ ...previous, shape: previous.shape }, null, versionOnly ? previous.storage : captured.storage);
    next.storage.references += 1;
    next.versionCounter = destination.family.versionCounter;
    next.version = destination.family.version + 1;
    next.detachmentCounter = destination.identity.detachmentCounter;
    next.detachmentVersion = destination.identity.detachmentCounter.value;
    next.outcomes = [outcome];
    retainWriterOutcomes(next.outcomes);
    this.#retainValue(captured);
    retainWriterOutcomes(prerequisites);
    this.#values.add(next);
    this.#valueReferences += 1;
    this.#pendingCopies += 1;
    if (history !== previousHistory) {
      if (previousHistory?.recipe === null) base.formerAccumulator = this.#history.moveLeaf(previousHistory);
      else if (base.formerAccumulator !== undefined) base.formerAccumulator.moved = true;
      base.entry = history;
      base.requiresGrad = destination.requiresGrad || source.requiresGrad;
      this.#moveRetention(base, previousHistory, history);
    }
    const oldProjectionCache = destination.family.projectionCache;
    destination.family.projectionCache = undefined;
    destination.family.projectionMetadata = undefined;
    destination.family.current = next;
    destination.family.version = next.version;
    this.#setIdentityControls(destination.identity, []);
    let failures: unknown[] | undefined;
    if (destination.isView && this.#recording) {
      // Rebasing installs the current history before retiring the old one.
      // A retirement failure cannot abandon this already committed write.
      try { this.#resolveHistory(destination); }
      catch (error) { (failures ??= []).push(error); }
    }
    this.#enqueueEffect(this.#copyEffect(captured, prerequisites, outcome),
      () => this.#retireCopyEffect(captured, prerequisites, "Copy effect retirement failed."), undefined,
      boundary === undefined ? undefined : { boundary, source: captured, previous, prerequisites });
    if (history !== previousHistory && previousHistory !== null && previousHistory.recipe !== null) {
      try { this.#history.release(previousHistory); } catch (error) { (failures ??= []).push(error); }
    }
    if (oldProjectionCache !== undefined) {
      try { this.#releaseValue(oldProjectionCache); } catch (error) { (failures ??= []).push(error); }
    }
    try { this.#releaseValue(previous); } catch (error) { (failures ??= []).push(error); }
    throwCleanupFailures(failures, "Committed copy predecessor retirement failed.");
  }

  #updateOwnerCount(): number {
    return this.#identityReferences + this.#valueReferences + this.#history.references + this.#writers.references
      + this.#requestLeases + this.#undeliveredEffects.size + this.#optimizers.size + this.#optimizerCaptures.size;
  }

  #availableUpdateOwners(owners: number, kind: UpdateAdmission = "independent"): number {
    // FIFO publication installs a sticky mutation barrier on first failure.
    // All successors then share that error. Successful but undrained work
    // still owns its lease, but can no longer publish a failure.
    const failure = kind === "independent" && this.#unpublishedEffects !== 0 && this.#mutationFailure === undefined ? 1 : 0;
    const remaining = this.#updateLimits.owners - owners - failure;
    return kind === "contribution" ? remaining : Math.min(remaining, this.#gradientSurplus);
  }

  #checkUpdateCapacity(additionalOwners: number, additionalBytes = 0, kind: UpdateAdmission = "independent"): void {
    const owners = this.#updateOwnerCount();
    const available = this.#availableUpdateOwners(owners, kind);
    if (additionalOwners > available || this.#liveBackingBytes + additionalBytes > this.#updateLimits.backingBytes) {
      throw new TabgradError("RESOURCE_EXHAUSTED", "Persistent update captures exceed the session capacity.", {
        capacityDomain: this.#liveBackingBytes + additionalBytes > this.#updateLimits.backingBytes ? "update-backing" : "update-owners",
        phase: "admission",
        owners, additionalOwners, maximumOwners: this.#updateLimits.owners,
        backingBytes: this.#liveBackingBytes, additionalBytes, maximumBackingBytes: this.#updateLimits.backingBytes,
      });
    }
    if (kind === "derivative" || (kind !== "contribution" && this.#gradientSurplus !== Infinity)) {
      this.#gradientSurplus = available - additionalOwners;
    }
  }

  #retireCopyEffect(captured: TensorValue, prerequisites: readonly WriterOutcome[], context: string): void {
    this.#pendingCopies -= 1;
    if (this.#pendingCopies === 0) {
      this.#copyCompletion?.resolve();
      this.#copyCompletion = undefined;
    }
    let failures: unknown[] | undefined;
    try { this.#releaseValue(captured); } catch (error) { (failures ??= []).push(error); }
    try { releaseWriterOutcomes(prerequisites); } catch (error) { (failures ??= []).push(error); }
    throwCleanupFailures(failures, context);
  }

  *#copyEffect(source: TensorValue, prerequisites: readonly WriterOutcome[], outcome: WriterOutcome): Generator<ExecutionStep, void, unknown> {
    try {
      const priorFailure = failedWriterOutcome(prerequisites) ?? this.#mutationFailure;
      if (priorFailure !== undefined) {
        outcome.state = { kind: "failure", failure: priorFailure };
        return;
      }
      const head = this.#requestHead!;
      const grouped = head.write !== undefined && head.write.shared === undefined && this.#gpuBackend !== undefined
        ? formIndependentWrites(head, this.#materializations, this.#gpuBackend,
          this.#updateLimits.backingBytes - this.#liveBackingBytes) : undefined;
      const formed = grouped ?? (head.write?.shared === undefined ? this.#formProgram(source) : undefined);
      if (grouped !== undefined) this.#onProgramFormed?.(grouped.program);
      const backend = this.#backendFor(source.device, "copy_");
      if (formed !== undefined && this.#materializations.get(source)?.kind !== "host") {
        yield* this.#prepareBackend(backend, formed.program);
        yield* this.#materialize(source, formed, backend, grouped !== undefined);
      }
      const shared = head.write?.shared;
      if (shared !== undefined) {
        // Retiring a predecessor may itself fail. Each write owns that failure
        // at its FIFO position, even though its allocation arrived earlier.
        if (this.#materializations.get(source)?.kind !== "resident") {
          throw new TabgradError("BACKEND_STATUS_ERROR", "A shared submission omitted a required result.");
        }
        this.#releaseDependencies(source);
      }
      backend.assertAvailable();
      this.#beforeCopyPublication?.();
      outcome.state = { kind: "success" };
    } catch (error) {
      const shared = this.#requestHead!.write?.shared;
      const cause = shared !== undefined && inspectExecutionFailureContext(error) === undefined
        ? retainProgramFailureContext(error, shared.program, "execution", shared.slot) : error;
      const failure: EffectFailure = { error: cause, delivered: false };
      outcome.state = { kind: "failure", failure };
      this.#undeliveredEffects.add(failure);
      this.#mutationFailure ??= failure;
    } finally {
      this.#unpublishedEffects -= 1;
    }
  }

  #deliverFailure(failure: EffectFailure): void {
    failure.delivered = true;
    this.#undeliveredEffects.delete(failure);
  }

  async #complete(): Promise<void> {
    // Managed entry must join its mandatory effects, while an unrelated
    // failed GPU observation may still own a separately supervised drain lease.
    if (this.#pendingCopies !== 0) {
      if (this.#copyCompletion === undefined) {
        let resolve!: () => void;
        const promise = new Promise<void>((completed) => { resolve = completed; });
        this.#copyCompletion = { promise, resolve };
      }
      await this.#copyCompletion.promise;
    }
    const failures = [...this.#undeliveredEffects];
    for (const failure of failures) this.#deliverFailure(failure);
    throwCleanupFailures(failures.map((failure) => failure.error), "Runtime effects failed.");
  }

  #checkCapturedAdmission(admission: CaptureAdmission, values: readonly TensorValue[], shape?: readonly number[],
    extraOwners = 0, dtype: TensorDType = "float32"): void {
    if (this.#writers.references === 0) return;
    const outcomes = captureWriterOutcomes(values.map(value => value.outcomes));
    if (outcomes.length !== 0) {
      this.#checkUpdateCapacity(capturedAdmissionOwners(values.length, extraOwners) * (outcomes.length + 1),
        shape === undefined ? 0 : tensorByteLength(dtype, tensorElementCount(shape)), admission);
    }
  }

  #sum(source: TensorState): Tensor {
    assertTensorOpen(source);
    const definition = sumSpecializations.get(source.value.dtype);
    if (definition === undefined) throw new TabgradError("UNSUPPORTED_DTYPE", "Sum requires its declared tensor type.");
    if (definition.derivative === undefined && this.#recording && source.requiresGrad) {
      throw new TabgradError("UNSUPPORTED_GRADIENT", "This sum signature has no derivative.");
    }
    this.#requireBackendComputation(source.value, definition);
    const admitted = definition.admit(source.value);
    this.#checkCapturedAdmission("independent", admitted.record.inputs, admitted.outputMetadata.shape);
    const history = !this.#recording || !source.requiresGrad || definition.derivative === undefined ? null
      : this.#history.record(admitted.outputMetadata.shape, definition.derivative, [source.history], admitted.record.inputs);
    return this.#recordOperation(admitted, history);
  }

  #argmax(source: TensorState, dim: number | null, keepDim: boolean): Tensor {
    this.#assertOpen();
    assertTensorOpen(source);
    const value = source.value;
    const definition = argmaxSpecializations.get(value.dtype);
    if (definition === undefined) throw new TabgradError("UNSUPPORTED_DTYPE", `Argmax does not support ${value.dtype} input.`);
    const reduction = { axis: dim === null ? null : normalizeAxis(dim, value.shape.length), keepDim };
    const { shape } = axisReductionGeometry(value.shape, reduction);
    const inputs = [value];
    const dtype = this.#requireComputation(inputs, definition);
    const outputMetadata = { shape, dtype, device: value.device, layout: value.layout };
    this.#checkOutputCapacity(definition, outputMetadata);
    this.#checkCapturedAdmission("independent", inputs, shape);
    return this.#recordOperation({ record: new OperationRecord(definition, inputs, undefined, undefined, reduction), outputMetadata });
  }

  #indexSelect(source: TensorState, dim: number, index: Tensor): Tensor {
    this.#assertOpen();
    assertTensorOpen(source);
    const indices = requireTensorState(index);
    assertTensorOpen(indices);
    if (indices.session !== this) throw new TabgradError("DIFFERENT_SESSION", "index_select tensors must belong to the same session.");
    const value = source.value;
    const indicesValue = indices.value;
    if (indicesValue.device !== value.device) {
      throw new TabgradError("UNSUPPORTED_DEVICE", "index_select tensors must use the same device.");
    }
    const axis = normalizeAxis(dim, value.shape.length);
    const definition = indexSelectionSpecializations.get(value.dtype)?.get(indicesValue.dtype);
    if (definition === undefined) {
      throw new TabgradError("UNSUPPORTED_DTYPE", "index_select requires its declared data and index dtypes.");
    }
    const { shape } = indexSelectionGeometry(value.shape, indicesValue.shape, axis);
    const inputs = [value, indicesValue];
    const dtype = this.#requireComputation(inputs, definition);
    const outputMetadata = { shape, dtype, device: value.device, layout: value.layout };
    this.#checkOutputCapacity(definition, outputMetadata);
    this.#checkCapturedAdmission("independent", inputs, shape, 0, dtype);
    const history = this.#recording && source.requiresGrad
      ? this.#history.record(shape, new IndexSelectionDerivative(axis), [source.history, null], inputs, [], dtype) : null;
    return this.#recordOperation({
      record: new OperationRecord(definition, inputs, undefined, undefined, undefined, axis), outputMetadata,
    }, history);
  }

  #indexSelectionGradient(incoming: Tensor, indices: Tensor, shape: readonly number[], axis: number): Tensor {
    const seed = requireTensorState(incoming).value;
    const index = requireTensorState(indices).value;
    const definition = indexSelectionGradientSpecializations.get(seed.dtype)?.get(index.dtype);
    if (definition === undefined) throw new TabgradError("UNSUPPORTED_GRADIENT", "Index selection requires signed integer indices.");
    const inputs = [seed, index];
    const dtype = this.#requireComputation(inputs, definition);
    const outputMetadata = { shape, dtype, device: seed.device, layout: seed.layout };
    this.#checkOutputCapacity(definition, outputMetadata);
    this.#checkCapturedAdmission("contribution", inputs, shape, 0, dtype);
    return this.#recordOperation({
      record: new OperationRecord(definition, inputs, undefined, undefined, undefined, axis), outputMetadata,
    });
  }

  #expandIncoming(source: Tensor, shape: readonly number[]): Tensor {
    const state = requireTensorState(source);
    const count = tensorElementCount(shape);
    if (count === 1) {
      const result = this.#derivativeView(source, shape);
      requireTensorState(result).identity.incomingDense = shape.length === 0;
      requireTensorState(result).identity.incomingZeroStride = shape.length !== 0;
      return result;
    }
    const family = state.identity.acquisitionFamily ?? state.family;
    this.#checkCapturedAdmission("contribution", [state.value], shape, 4);
    // Metadata-only projection; ordinary execution still consumes dense values.
    const metadata = new TensorValue({ ...state.value, shape }, null, state.value.storage);
    metadata.references = 0;
    family.identities += 1;
    this.#retainIdentity(state.identity);
    const identity = new TensorIdentity(family, metadata, null, false, state.identity, true);
    identity.incomingDense = false;
    identity.incomingZeroStride = true;
    identity.projectScalar = owner => this.#scalarProjection(owner);
    this.#setIdentityControls(identity, state.value.outcomes);
    this.#identities.add(identity);
    return this.#expose(identity);
  }

  #scalarProjection(identity: TensorIdentity): TensorValue {
    const family = identity.family, current = family.current;
    const count = tensorElementCount(identity.shape);
    let origin = family.projectionMetadata?.deref();
    if (origin === undefined || origin.projectionSource?.deref() !== current || tensorElementCount(origin.shape) !== count
      || (origin.storage.references === 0 && origin.producer === null)) {
      const inputs = [current];
      const dtype = resolveTensorType(COMPUTATION_SIGNATURES[EXPAND_OPERATION.loweredKind].types, inputs);
      if (dtype === undefined) throw new TabgradError("UNSUPPORTED_DTYPE", "Gradient projection requires its declared tensor type.");
      origin = new TensorValue({ ...current, dtype, shape: [count] }, new OperationRecord(EXPAND_OPERATION, inputs));
      origin.references = 0;
      origin.storage.references = 0;
      origin.projectionFamily = new WeakRef(family);
      origin.projectionSource = new WeakRef(current);
      origin.versionCounter = family.versionCounter;
      origin.version = family.version;
      origin.outcomes = current.outcomes;
      family.projectionMetadata = new WeakRef(origin);
    }
    return origin;
  }

  #expand(source: Tensor, shape: readonly number[]): Tensor {
    const value = requireTensorState(source).value;
    if (tensorElementCount(value.shape) !== 1) {
      throw new TabgradError("INVALID_GRADIENT", "Scalar expansion requires a one-element input.");
    }
    const inputs = [value];
    const dtype = this.#requireComputation(inputs, EXPAND_OPERATION);
    this.#checkCapturedAdmission("independent", inputs, shape);
    const result = this.#recordOperation({
      record: new OperationRecord(EXPAND_OPERATION, inputs),
      outputMetadata: { shape, dtype, device: value.device, layout: value.layout },
    });
    requireTensorState(result).identity.incomingDense = false;
    return result;
  }

  #admitSelection(definition: SelectionOperation, inputs: readonly TensorValue[],
    admission: CaptureAdmission = "independent"): AdmittedOperation & { readonly broadcast: BroadcastGeometry } {
    const { device, layout } = inputs[0]!;
    for (const input of inputs) {
      if (input.device !== device) throw new TabgradError("UNSUPPORTED_DEVICE", "Selection inputs must use the same device.");
      if (input.layout !== "contiguous") throw new TabgradError("UNSUPPORTED_LAYOUT", "Selection inputs must be contiguous.");
    }
    const dtype = this.#requireComputation(inputs, definition);
    const shapes = inputs.map(input => input.shape);
    let broadcast: BroadcastGeometry;
    try { broadcast = COMPUTATION_SIGNATURES[definition.loweredKind].family.plan(shapes); }
    catch (error) {
      throw new TabgradError(error instanceof BroadcastCapacityError ? "RESOURCE_EXHAUSTED" : "SHAPE_MISMATCH",
        "Selection requires broadcast-compatible shapes and safe element arithmetic.", { operation: definition.name, shapes }, error);
    }
    const outputMetadata = { shape: broadcast.shape, dtype, device, layout };
    this.#checkOutputCapacity(definition, outputMetadata);
    this.#checkCapturedAdmission(admission, inputs, broadcast.shape, 0, dtype);
    return { broadcast, record: new OperationRecord(definition, inputs), outputMetadata };
  }

  #checkOutputCapacity(definition: NumericalOperationDefinition, metadata: TensorMetadata): void {
    const backend = this.#backendFor(metadata.device, definition.name);
    const bytes = tensorElementCount(metadata.shape) * tensorDType(metadata.dtype).bytesPerElement;
    if (!Number.isSafeInteger(bytes) || bytes > backend.capabilities.maximumTensorBytes) {
      throw new TabgradError("RESOURCE_EXHAUSTED", "Operation output exceeds the selected device's tensor limit.", {
        operation: definition.name, device: metadata.device, byteLength: bytes,
        maximumTensorBytes: backend.capabilities.maximumTensorBytes,
      });
    }
  }

  #binary(definition: BinaryOperationDefinition, left: TensorState, rightHandle: unknown,
    admission: CaptureAdmission = "independent"): Tensor {
    this.#assertOpen();
    const admitted = definition.admit(this, left, rightHandle);
    definition = admitted.record.definition;
    this.#requireBackendComputation(admitted.record.inputs[0]!, definition);
    if (definition.matrixFlags !== undefined || admitted.broadcast !== undefined) {
      // Capacity admission owns unrepresentable extents before a physical span exists.
      this.#checkOutputCapacity(definition, admitted.outputMetadata);
    }
    const right = requireTensorState(rightHandle);
    this.#checkCapturedAdmission(admission, admitted.record.inputs, admitted.outputMetadata.shape);
    let history: DerivativeNode<TensorValue> | null = null;
    if (this.#recording && (left.requiresGrad || right.requiresGrad) && definition.derivative !== null) {
      if (definition.derivative === undefined) throw new TabgradError("UNSUPPORTED_GRADIENT", "This tensor signature has no derivative.");
      const geometry = admitted.broadcast;
      if (geometry !== undefined && isCompactGradientDType(admitted.outputMetadata.dtype)
        && ((left.requiresGrad && !equalTensorShapes(geometry.operands[0]!.shape, geometry.shape))
          || (right.requiresGrad && !equalTensorShapes(geometry.operands[1]!.shape, geometry.shape)))) {
        throw new TabgradError("UNSUPPORTED_GRADIENT", "Compact gradient broadcasting requires its reduction rule.");
      }
      history = this.#history.record(admitted.outputMetadata.shape, admitted.broadcast === undefined ? definition.derivative
        : pointwiseDerivative(definition.derivative, admitted.broadcast, definition.derivative === POINTWISE_PASS_DERIVATIVE),
        [left.history, right.history], admitted.record.inputs, [], admitted.outputMetadata.dtype);
    }
    return this.#recordOperation(admitted, history);
  }

  #compareScalar(state: TensorState, side: ScalarComparison["side"], source: ScalarSource, low: number, high: number): Tensor {
    this.#assertOpen();
    assertTensorOpen(state);
    const input = state.value;
    const { kind, words } = resolveScalarComparison(input, side, source, low, high);
    const definition = scalarComparisonDefinitions.get(kind);
    if (definition === undefined) throw new TypeError("Scalar comparison has no typed signature.");
    const dtype = this.#requireComputation([input], definition);
    const outputMetadata = { dtype, shape: input.shape, layout: input.layout, device: input.device };
    this.#checkOutputCapacity(definition, outputMetadata);
    this.#checkCapturedAdmission("independent", [input], input.shape, 0, dtype);
    return this.#recordOperation({ record: new OperationRecord(definition, [input], undefined, undefined, undefined, undefined, words), outputMetadata });
  }

  #recordOperation(admitted: AdmittedOperation, history: DerivativeNode<TensorValue> | null = null): Tensor {
    for (const input of admitted.record.inputs) {
      this.#retainValue(input);
    }
    const result = new TensorValue(admitted.outputMetadata, admitted.record);
    result.outcomes = captureWriterOutcomes(admitted.record.inputs.map((input) => input.outcomes));
    this.#registerValue(result);
    return this.#createHandle(result, history);
  }

  #view(source: TensorState, shape: unknown, admission: CaptureAdmission = "independent"): Tensor {
    const metadata = VIEW_OPERATION.admit(source, shape);
    const backend = this.#backendFor(source.value.device, "view");
    if (source.requiresGrad) this.#requireGradients(backend, "view", source.value.dtype);
    const captured = source.value;
    this.#checkCapturedAdmission(admission, [captured], undefined, 4);
    const value = new TensorValue(metadata, null, captured.storage);
    value.references = 0;
    value.versionCounter = source.family.versionCounter;
    value.version = source.family.version;
    value.outcomes = captured.outcomes;
    const requiresGrad = source.requiresGrad;
    const history = !this.#recording || !requiresGrad ? null
      : this.#history.record(value.shape, VIEW_OPERATION.derivative, [source.history], [captured], [], value.dtype);
    source.family.identities += 1;
    this.#retainIdentity(source.identity);
    const identity = new TensorIdentity(source.family, value, history, requiresGrad,
      source.identity, !this.#recording || source.specialView);
    this.#setIdentityControls(identity, source.identity.controls);
    identity.projectScalar = source.identity.projectScalar;
    identity.incomingZeroStride = source.identity.incomingZeroStride
      && metadata.shape.length !== 0
      && !(tensorElementCount(source.shape) === 0 && !equalTensorShapes(source.shape, metadata.shape));
    identity.incomingDense = source.identity.incomingZeroStride ? !identity.incomingZeroStride : source.identity.incomingDense;
    identity.acquisitionFamily = source.identity.acquisitionFamily;
    identity.acquisitionProjection = source.identity.acquisitionProjection;
    this.#identities.add(identity);
    return this.#expose(identity);
  }

  #prepare(): Promise<void> {
    this.#assertOpen();
    // Preparation shares the session's drain ownership, but has no tensor
    // operation or executable program to attach to a setup failure.
    this.#preparation ??= this.#enqueue(this.#prepareBackend()).asPromise();
    return this.#preparation;
  }

  *#prepareBackend(backend: ExecutionBackend = this.#backend, program?: ExecutableProgram): Generator<ExecutionStep, void, unknown> {
    const preparation = backend.prepare(program);
    if (preparation !== undefined) yield preparation;
  }

  #observe(state: TensorState, format: ObservationFormat): Promise<TensorObservation> {
    this.#assertOpen();
    const captured = state.value;
    this.#checkCapturedAdmission("independent", [captured]);
    this.#retainValue(captured);
    return this.#enqueue(this.#observation(captured, format), () => this.#releaseValue(captured)).asPromise();
  }

  #completeGradient(state: TensorState): void {
    this.#assertOpen();
    const captured = state.value.outcomes;
    this.#checkUpdateCapacity(captured.length);
    const retained: WriterOutcome[] = [];
    let failures: unknown[] | undefined;
    try {
      for (const outcome of captured) {
        const references = outcome.references;
        try { outcome.ledger.retain(outcome); }
        finally {
          // A fallible dispatch can throw after taking its ordinary reference.
          if (outcome.references > references) retained.push(outcome);
        }
      }
      while (this.#requestHead !== undefined && this.#requestHead.advanceSynchronously()) {}
      if (this.#requestHead !== undefined) {
        throw new TabgradError("SYNCHRONOUS_OBSERVATION_UNAVAILABLE",
          "Gradient dependencies require synchronous managed progress.");
      }
      const failure = failedWriterOutcome(captured);
      if (failure !== undefined) { this.#deliverFailure(failure); throw failure.error; }
    } catch (error) { failures = [error]; }
    for (const outcome of retained) {
      try { outcome.ledger.release(outcome); }
      catch (error) { (failures ??= []).push(error); }
    }
    throwCleanupFailures(failures, "Gradient dependencies or cleanup failed.");
  }

  #residentForward(declaration: symbol, states: readonly TensorState[], ordinary?: TensorState): Tensor | null {
    this.#assertOpen();
    const backend = this.#gpuBackend, entries = this.#forwardVariants;
    // Leave pending effects and asynchronous predecessors to ordinary demand.
    if (entries === undefined || backend === undefined || !backend.ready
      || this.#requestHead !== undefined || this.#advancing || this.#requestLeases !== 0) return null;
    const inputs: TensorValue[] = [], allocations: ResidentAllocation[] = [];
    const storage = new Set<StorageState>();
    for (const state of states) {
      if (state.session !== this || state.closed || state.requiresGrad || state.isView) return null;
      const value = state.value, binding = this.#materializations.get(value);
      if (value.device !== "webgpu" || value.layout !== "contiguous" || value.storageValue !== value
        || value.outcomes.some(outcome => outcome.state.kind !== "success") || storage.has(value.storage)
        || binding?.kind !== "resident" || binding.backend !== backend) return null;
      storage.add(value.storage);
      inputs.push(value);
      allocations.push(binding.allocation);
    }
    const recording = this.#recording;
    if (ordinary !== undefined) {
      if (ordinary.session !== this || ordinary.closed || ordinary.requiresGrad || ordinary.isView) return null;
      const value = ordinary.value, terminal = value.producer?.definition;
      if (terminal === undefined || value.device !== "webgpu" || value.outcomes.length !== 0) return null;
      const formed = this.#formProgram(value);
      this.#finishForward(value, formed, backend);
      if (!this.#closed && backend.ready) captureForwardVariant(entries, declaration, recording, inputs, terminal, formed);
      return null;
    }
    const variant = matchForwardVariant(entries, declaration, recording, inputs);
    if (variant === undefined) return null;
    const { program } = variant;
    const outputMetadata = program.values[program.result]!;
    this.#checkCapturedAdmission("independent", inputs, outputMetadata.shape, 0, outputMetadata.dtype);
    const record = new ProgramCallRecord(variant, inputs);
    const handle = this.#recordOperation({ record, outputMetadata });
    try {
      const value = requireTensorState(handle).value;
      this.#finishForward(value, record.bind(allocations, value), backend);
      return handle;
    } catch (error) {
      try { handle.close(); }
      catch (cleanup) { throw new AggregateError([error, cleanup], "Forward execution and cleanup failed."); }
      throw error;
    }
  }

  #finishForward(value: TensorValue, formed: FormedProgram<TensorValue>, backend: ExecutionBackend): void {
    this.#retainValue(value);
    this.#enqueue(this.#executeProgram(value, formed, backend), () => this.#releaseValue(value)).read();
  }

  *#executeProgram(value: TensorValue, formed: FormedProgram<TensorValue>, backend: ExecutionBackend): Generator<ExecutionStep, void, unknown> {
    try {
      yield* this.#prepareBackend(backend, formed.program);
      yield* this.#materialize(value, formed, backend);
    } catch (error) {
      throw retainProgramFailureContext(error, formed.program, "execution");
    }
  }

  #observeSynchronously(state: TensorState, format: ObservationFormat): TensorObservation {
    this.#assertOpen();
    const host = this.#materializations.get(state.value)?.kind === "host";
    const backend = this.#selectBackend(state.value.device, "observe");
    if (backend.synchronousObservation) {
      while (this.#requestHead !== undefined && this.#requestHead.advanceSynchronously()) {
        // Each terminal predecessor unlinks itself through common publication.
      }
    }
    // A terminal writer failure is observable without a ready numerical backend.
    // Let the ordinary observation owner deliver it, including loss before entry
    // or while waiting. Pending predecessors still prevent ordered observation.
    const failedWriter = this.#requestHead === undefined && failedWriterOutcome(state.value.outcomes) !== undefined;
    if (!failedWriter) {
      backend.assertAvailable();
      if (!backend.synchronousObservation || this.#requestHead !== undefined || (!host && !backend.ready)) {
        throw new TabgradError(
          "SYNCHRONOUS_OBSERVATION_UNAVAILABLE",
          "Synchronous observation requires local readiness and no pending asynchronous predecessor.",
        );
      }
    }
    const captured = state.value;
    this.#checkCapturedAdmission("independent", [captured]);
    this.#retainValue(captured);
    return this.#enqueue(this.#observation(captured, format), () => this.#releaseValue(captured)).read();
  }

  *#observation(value: TensorValue, format: ObservationFormat): Generator<ExecutionStep, TensorObservation, unknown> {
    const formed = this.#formProgram(value);
    const writerFailure = failedWriterOutcome(value.outcomes);
    if (writerFailure !== undefined) {
      this.#deliverFailure(writerFailure);
      // A follower's own graph cannot identify the slot of a failed sibling.
      const error = writerFailure.error;
      throw inspectExecutionFailureContext(error) === undefined
        ? retainProgramFailureContext(error, formed.program, "execution") : error;
    }
    try {
      const backend = this.#backendFor(value.device, "observe");
      const host = this.#materializations.get(value);
      if (host?.kind === "host" && value.device === "cpu") {
        try {
          this.#beforeReadback?.();
          return decodeTensorPayload(host, value.dtype, tensorElementCount(value.shape), "copy", format);
        } catch (error) {
          throw retainProgramFailureContext(error, formed.program, "readback");
        }
      }
      yield* this.#executeProgram(value, formed, backend);
      const materialization = this.#materializations.get(value);
      if (materialization?.kind !== "resident") {
        throw new TabgradError("BACKEND_STATUS_ERROR", "Observation has no resident result.");
      }
      try {
        this.#beforeReadback?.();
        const elements = tensorElementCount(value.shape);
        const payload = yield* awaitBackendResult(backend.read(materialization.allocation, elements, value.dtype));
        return decodeTensorPayload(payload, value.dtype, elements, "view", format);
      } catch (error) {
        throw retainProgramFailureContext(error, formed.program, "readback");
      }
    } catch (error) {
      throw retainProgramFailureContext(error, formed.program, "execution");
    }
  }

  #semanticOwnership(): RuntimeSemanticOwnership {
    this.#collectCycles();
    const identities = [...this.#identities];
    const identityReferences = identities.reduce((total, identity) => total + identity.references, 0);
    const gradientAssociations = identities.filter(identity => identity.gradient !== null).length;
    const viewBaseReferences = identities.filter(identity => identity.base !== null).length;
    const leafEndpointOwners = this.#history.leafOwners;
    const nonleafEntryOwners = identities.filter(identity => !identity.trueLeaf && identity.entry !== null).length;
    const publicExposures = this.#states.size;
    const incoming = new Set(identities.map(identity => identity.incomingIdentity));
    const incomingReferences = [...incoming].reduce((total, token) => total + token.owners, 0);
    if (identityReferences !== this.#identityReferences || incomingReferences !== identityReferences ||
      gradientAssociations !== this.#associationOwners ||
      identityReferences !== publicExposures + gradientAssociations + viewBaseReferences + leafEndpointOwners
        + this.#optimizerOccurrences + this.#optimizerCaptureOccurrences) {
      throw new TabgradError("BACKEND_STATUS_ERROR", "Semantic ownership and its occurrence accounting disagree.");
    }
    return { identities: identities.length, identityReferences, gradientAssociations, viewBaseReferences,
      leafEndpointOwners, nonleafEntryOwners, publicExposures, optimizerOccurrences: this.#optimizerOccurrences,
      optimizerRegistrations: this.#optimizers.size,
      optimizerCaptureOccurrences: this.#optimizerCaptureOccurrences, optimizerCaptureScopes: this.#optimizerCaptures.size,
      collectorPasses: this.#collectorPasses, collectorVisitedIdentities: this.#collectorVisitedIdentities,
      collectorVisitedHistoryNodes: this.#collectorVisitedHistoryNodes, collectorVisitedEdges: this.#collectorVisitedEdges };
  }

  #ownership(): RuntimeOwnership {
    this.#collectCycles();
    const families = new Set([...this.#identities].map((identity) => identity.family));
    const backings = new Set([...this.#values].map((value) => value.storage));
    const valueReferences = [...this.#values].reduce((total, value) => total + value.references, 0);
    const backingBytes = [...backings].reduce((total, backing) => total + tensorByteLength(backing.value.dtype, tensorElementCount(backing.value.shape)), 0);
    const controlReferences = [...this.#writers.live].reduce((total, outcome) => total + outcome.references, 0);
    if (valueReferences !== this.#valueReferences || backingBytes !== this.#liveBackingBytes || controlReferences !== this.#writers.references) {
      throw new TabgradError("BACKEND_STATUS_ERROR", "Live ownership and its admission accounting disagree.");
    }
    return { families: families.size, backings: backings.size, backingBytes, valueReferences,
      derivativeReferences: this.#history.references, writerOutcomes: this.#writers.live.size,
      controlReferences, pendingCopies: this.#pendingCopies, undeliveredEffects: this.#undeliveredEffects.size };
  }

  diagnostics(): RuntimeDiagnostics {
    this.#collectCycles();
    return Object.freeze({
      ...this.#backend.diagnostics(),
      memoryLimits: this.#memoryLimits,
      webgpu: this.#gpuBackend?.diagnostics() ?? null,
      ...this.#history.diagnostics(),
      liveTensorHandles: this.#states.size,
      liveTensorValues: this.#values.size,
      liveOperationRecords: this.#operationRecords,
      liveMaterializationRecords: this.#materializations.size,
      liveRequestLeases: this.#requestLeases,
    });
  }

  close(): Promise<void> {
    if (this.#closePromise !== null) {
      return this.#closePromise;
    }
    this.#closed = true;
    let resolve!: () => void;
    let reject!: (error: unknown) => void;
    // Install the join before invoking fallible or reentrant backend cleanup.
    this.#closePromise = new Promise<void>((onClosed, onFailure) => {
      resolve = onClosed;
      reject = onFailure;
    });
    const failures = this.#cleanupFailures ??= [];
    for (const optimizer of [...this.#optimizers]) {
      try { this.#retireOptimizer(optimizer); }
      catch (error) { failures.push(error); }
    }
    for (const state of [...this.#states]) {
      if (!state.closed) {
        state.closed = true;
        unregisterTensorFinalizer(state);
        try { this.#releaseHandle(state); }
        catch (error) { failures.push(error); }
      }
    }
    try { this.#collectCycles(); }
    catch (error) { failures.push(error); }
    void this.#finishClose(failures).then(resolve, reject);
    return this.#closePromise;
  }

  async #finishClose(failures: unknown[]): Promise<void> {
    await this.#drainRequests();
    for (const failure of this.#undeliveredEffects) { failures.push(failure.error); failure.delivered = true; }
    this.#undeliveredEffects.clear();
    for (const materialization of this.#materializations.values()) {
      if (materialization.kind === "resident") {
        try { materialization.backend.release(materialization.allocation); }
        catch (error) { failures.push(error); }
      }
    }
    this.#materializations.clear();
    this.#clearPrograms();
    try { await this.#backend.close(); }
    catch (error) { failures.push(error); }
    try { await this.#gpuBackend?.close(); }
    catch (error) { failures.push(error); }
    throwCleanupFailures(failures, "Runtime session cleanup failed.");
  }

  #clearPrograms(): void {
    // A later failed observation can still form a program for error context.
    // Revoke admission as well as dropping the connection's retained metadata.
    this.#programs = undefined;
    this.#forwardVariants = undefined;
  }

  #assertOpen(): void {
    if (this.#closed) {
      throw new TabgradError("CLOSED_SESSION", "The runtime session is closed.");
    }
  }

  #releaseHandle(state: TensorState): void {
    this.#states.delete(state);
    state.identity.exposures -= 1;
    if (state.identity.exposures === 0 && state.identity.gradient !== null) {
      state.identity.gradient.exposedGradientOwners -= 1;
    }
    try { this.#releaseIdentity(state.identity); }
    finally { this.#scheduleCollection(); }
  }

  #createHandle(value: TensorValue, history: DerivativeNode<TensorValue> | null = null,
    requiresGrad: boolean = history !== null): Tensor {
    const identity = new TensorIdentity(new TensorFamily(value), value, history, requiresGrad,
      null, false);
    value.detachmentCounter = identity.detachmentCounter;
    this.#identities.add(identity);
    return this.#expose(identity);
  }

  #expose(identity: TensorIdentity, canonical = true): Tensor {
    const existing = canonical ? identity.canonical?.deref() : undefined;
    if (existing !== undefined && !requireTensorState(existing).closed) return existing;
    const state = new TensorState(this, identity, (state) => this.#resolveHistory(state));
    this.#retainIdentity(identity);
    identity.exposures += 1;
    if (identity.exposures === 1 && identity.gradient !== null) identity.gradient.exposedGradientOwners += 1;
    this.#states.add(state);
    const handle = createTensorHandle(state);
    if (canonical) identity.canonical = new WeakRef(handle);
    return handle;
  }

  #familyBase(identity: TensorIdentity): TensorIdentity {
    return identity.familyBase;
  }

  #releaseIdentity(identity: TensorIdentity): void {
    if (identity.retired) return;
    identity.references -= 1;
    identity.incomingIdentity.owners -= 1;
    this.#identityReferences -= 1;
    if (identity.references < 0) throw new TabgradError("BACKEND_STATUS_ERROR", "A semantic tensor owner was released twice.");
    if (identity.references !== 0) {
      // A surviving public root, or its current gradient, has an independent
      // path. Losing that path later goes through this same check.
      if (this.#associationOwners !== 0 && identity.exposures === 0 && identity.exposedGradientOwners === 0) {
        if (identity.gradient !== null || (identity.base !== null && identity.base.exposures === 0)) {
          this.#traceRequired = true;
        } else if (!identity.trueLeaf && identity.entry !== null) this.#historyLost = true;
      }
      return;
    }
    this.#retirementQueue.push(identity);
    if (this.#retiring) return;
    this.#retiring = true;
    let failures: unknown[] | undefined;
    try {
      let current: TensorIdentity | TensorValue | undefined;
      while ((current = this.#retirementQueue.pop()) !== undefined) {
        if (current instanceof TensorValue) {
          try { this.#releaseValue(current); } catch (error) { (failures ??= []).push(error); }
          continue;
        }
        if (current.retired) continue;
        const pendingOffset = this.#retirementQueue.length;
        current.retired = true;
        this.#identities.delete(current);
        const gradient = current.gradient;
        current.gradient = null;
        if (gradient !== null) {
          this.#associationOwners -= 1;
          try { this.#releaseIdentity(gradient); } catch (error) { (failures ??= []).push(error); }
        }
        if (current.base !== null) {
          try { this.#releaseIdentity(current.base); } catch (error) { (failures ??= []).push(error); }
        }
        if (current.entry !== null && !current.trueLeaf) {
          this.#retainedEntries.delete(current.entry);
          if (this.#associationOwners !== 0 && !this.#traceRequired && !this.#historyLost) {
            this.#historyLost = !this.#canRetireHistory(current, current.entry);
          }
          try { this.#history.release(current.entry); } catch (error) { (failures ??= []).push(error); }
        }
        current.entry = null;
        releaseWriterOutcomes(current.controls);
        current.controls = [];
        current.family.identities -= 1;
        if (current.projectScalar !== undefined) current.family.projectionIdentities -= 1;
        // Retire children in the order their owning releases were scheduled,
        // before this identity's final numerical pin. Keep constant stack depth.
        const children = this.#retirementQueue.splice(pendingOffset);
        if (current.projectScalar !== undefined && current.family.projectionIdentities === 0) {
          current.family.projectionMetadata = undefined;
          if (current.family.projectionCache !== undefined) {
            this.#retirementQueue.push(current.family.projectionCache);
            current.family.projectionCache = undefined;
          }
        }
        if (current.family.identities === 0) this.#retirementQueue.push(current.family.current);
        for (let index = children.length - 1; index >= 0; index -= 1) this.#retirementQueue.push(children[index]!);
      }
    } finally { this.#retiring = false; }
    throwCleanupFailures(failures, "Semantic tensor retirement failed.");
  }

  // Inspect inputs only when destroying their unique recipe. Shared
  // recipes can have many owners, so never rescan their inputs here.
  #canRetireHistory(identity: TensorIdentity, node: DerivativeNode<TensorValue>): boolean {
    if (node.references !== 1) return false;
    for (const input of node.inputs) {
      if (input === null) continue;
      if (input.leafOwner instanceof TensorIdentity && input.leafOwner.exposures !== 0) continue;
      if (input.recipe !== null && identity.base !== null) {
        if (identity.base.exposures !== 0 && identity.base.entry === input) continue;
        if (identity.familyBase.exposures !== 0 && identity.familyBase.entry === input) continue;
      }
      return false;
    }
    return true;
  }

  #retainIdentity(identity: TensorIdentity): void {
    if (identity.references === 0 && identity.projectScalar !== undefined) identity.family.projectionIdentities += 1;
    identity.references += 1;
    identity.incomingIdentity.owners += 1;
    this.#identityReferences += 1;
  }

  #scheduleCollection(): void {
    if (this.#associationOwners === 0 || this.#collectionScheduled) return;
    this.#collectionScheduled = true;
    queueMicrotask(() => {
      try { this.#collectCycles(); }
      catch (error) { (this.#cleanupFailures ??= []).push(error); }
    });
  }

  /** Mark actual semantic roots; retire logical owners before fallible payload cleanup. */
  #collectCycles(): void {
    if (!this.#collectionScheduled && !this.#closed) return;
    this.#collectionScheduled = false;
    this.#collectorPasses += 1;
    // Keep the notification in its original queue position. An observation
    // during differentiation can preserve a root that disappears on exit.
    const active = this.#gradientDepth !== 0;
    const trace = this.#closed || this.#retiring || active || this.#traceRequired
      || (this.#historyLost && this.#history.references !== 0);
    this.#traceRequired = active;
    this.#historyLost = false;
    if (!trace) return;
    const live = new Set<TensorIdentity>();
    const histories = new Set<DerivativeNode<TensorValue>>();
    const pending: (TensorIdentity | DerivativeNode<TensorValue>)[] = [...this.#states].map(state => state.identity);
    for (const optimizer of this.#optimizers) for (const group of optimizer.groups) {
      for (const state of group) pending.push(state.identity);
    }
    for (const scope of this.#optimizerCaptures) {
      for (const { gradient } of scope.occurrences) pending.push(gradient);
    }
    while (pending.length !== 0) {
      const owner = pending.pop()!;
      if (owner instanceof TensorIdentity) {
        if (live.has(owner) || owner.retired) continue;
        live.add(owner);
        this.#collectorVisitedIdentities += 1;
        if (owner.gradient !== null) { pending.push(owner.gradient); this.#collectorVisitedEdges += 1; }
        if (owner.base !== null) { pending.push(owner.base); this.#collectorVisitedEdges += 1; }
        if (!owner.trueLeaf && owner.entry !== null) { pending.push(owner.entry); this.#collectorVisitedEdges += 1; }
      } else {
        if (histories.has(owner)) continue;
        histories.add(owner);
        this.#collectorVisitedHistoryNodes += 1;
        if (owner.leafOwner instanceof TensorIdentity) { pending.push(owner.leafOwner); this.#collectorVisitedEdges += 1; }
        for (const input of owner.inputs) if (input !== null) { pending.push(input); this.#collectorVisitedEdges += 1; }
      }
    }
    const unreachable = [...this.#identities].filter(identity => !live.has(identity));
    // Break every association occurrence first. Other releases use ordinary
    // reference ownership; requests continue owning their captured values.
    const released: TensorIdentity[] = [];
    for (const identity of unreachable) {
      if (identity.gradient !== null) {
        released.push(identity.gradient);
        identity.gradient = null;
        this.#associationOwners -= 1;
      }
    }
    let failures: unknown[] | undefined;
    for (const identity of released) {
      try { this.#releaseIdentity(identity); } catch (error) { (failures ??= []).push(error); }
    }
    throwCleanupFailures(failures, "Semantic cycle retirement failed.");
  }

  #registerValue(value: TensorValue): void {
    this.#values.add(value);
    this.#valueReferences += 1;
    if (value.storage.value === value && value.storage.references === 1) {
      this.#liveBackingBytes += tensorByteLength(value.dtype, tensorElementCount(value.shape));
    }
    retainWriterOutcomes(value.outcomes);
    if (value.producer !== null) {
      this.#operationRecords += 1;
    }
  }

  #retainValue(value: TensorValue): void {
    const origin = value.storage.value;
    if (value.storage.references === 0 && origin.projectionFamily !== undefined) {
      if (origin.producer === null) throw new TabgradError("BACKEND_STATUS_ERROR", "An unowned scalar projection lost its producer.");
      for (const input of origin.producer.inputs) this.#retainValue(input);
      this.#operationRecords += 1;
      this.#liveBackingBytes += tensorByteLength(origin.dtype, tensorElementCount(origin.shape));
    }
    if (value.references === 0) {
      // A fresh owner needs unresolved/failed controls, not completed writes.
      // Existing owners keep the exact snapshot paired with their release.
      if (value.outcomes.some(outcome => outcome.state.kind === "success")) {
        value.outcomes = captureWriterOutcomes([value.outcomes]);
      }
      this.#values.add(value);
      retainWriterOutcomes(value.outcomes);
    }
    value.references += 1;
    this.#valueReferences += 1;
    value.storage.references += 1;
  }

  #releaseValue(value: TensorValue): void {
    // Entries represent owning references, not distinct values: repeated
    // input positions must each be released, even when they share a value.
    const pending = [value];
    let failures: unknown[] | undefined;
    while (pending.length > 0) {
      const current = pending.pop()!;
      current.references -= 1;
      this.#valueReferences -= 1;
      current.storage.references -= 1;
      if (current.references < 0) {
        throw new TabgradError(
          "BACKEND_STATUS_ERROR",
          "A tensor value was released more times than it was retained.",
        );
      }
      if (current.references === 0) { this.#values.delete(current); releaseWriterOutcomes(current.outcomes); }
      if (current.storage.references > 0) continue;
      this.#liveBackingBytes -= tensorByteLength(current.storage.value.dtype, tensorElementCount(current.storage.value.shape));
      try { this.#materializations.release(current.storage); }
      catch (error) { (failures ??= []).push(error); }
      let producer: OperationRecord | null;
      try { producer = this.#detachProducer(current); }
      catch (error) { (failures ??= []).push(error); continue; }
      if (producer !== null) {
        // Reverse insertion preserves depth-first, left-to-right release.
        for (let index = producer.inputs.length - 1; index >= 0; index -= 1) {
          pending.push(producer.inputs[index]!);
        }
      }
    }
    throwCleanupFailures(failures, "Tensor value cleanup failed.");
  }

  #detachProducer(value: TensorValue): OperationRecord | null {
    const producer = value.producer;
    if (producer === null) {
      return null;
    }
    // Sever the strong edge as well as its logical ownership. Keeping a
    // released record attached would retain its entire upstream object graph.
    value.storage.producer = null;
    this.#operationRecords -= 1;
    return this.#materializations.releaseReplay(value.storage) ? null : producer;
  }

  #releaseDependencies(value: TensorValue, replayInput?: TensorValue): void {
    const producer = replayInput === undefined ? this.#detachProducer(value) : value.producer;
    if (replayInput !== undefined) this.#materializations.defer(value, replayInput);
    if (producer === null) return;
    let failures: unknown[] | undefined;
    for (const input of producer.inputs) {
      try { this.#releaseValue(input); }
      catch (error) { (failures ??= []).push(error); }
    }
    throwCleanupFailures(failures, "Completed tensor dependency cleanup failed.");
  }

  #cacheProjectionInputs(formed: FormedProgram<TensorValue>): void {
    const seen = new Set<TensorValue>();
    for (const value of formed.valuesBySlot.values()) {
      const origin = value.storage.value;
      if (seen.has(origin)) continue;
      seen.add(origin);
      const family = origin.projectionFamily?.deref();
      if (family === undefined || family.projectionIdentities === 0 || origin.projectionSource?.deref() !== family.current
        || family.projectionCache === origin) continue;
      // Charge overlap before releasing the old pin. A saved numerical
      // dependency need not appear in the selected derivative graph.
      const cost = 1 + captureWriterOutcomes([origin.outcomes]).length;
      if (cost > this.#availableUpdateOwners(this.#updateOwnerCount())) continue;
      this.#gradientSurplus -= cost;
      this.#retainValue(origin);
      const previous = family.projectionCache;
      family.projectionCache = origin;
      if (previous !== undefined) this.#releaseValue(previous);
    }
  }

  *#materialize(value: TensorValue, formed: FormedProgram<TensorValue>, backend: ExecutionBackend, shared = false): Generator<ExecutionStep, void, unknown> {
    try {
      this.#cacheProjectionInputs(formed);
      const existing = this.#materializations.get(value);
      if (existing?.kind === "resident") return;
      // Preparation can suspend. Capture current external owners only at this
      // synchronous admission boundary, not in immutable program formation.
      const retainedSlots = new Array<boolean>(formed.program.values.length);
      for (const [slot, selectedValue] of formed.valuesBySlot) {
        if (formed.program.values[slot]!.storageSlot === slot) {
          const origin = selectedValue.storage.value;
          const family = origin.projectionFamily?.deref();
          const canCaptureProjection = family !== undefined && family.projectionIdentities > 0
            && family.projectionMetadata?.deref() === origin && origin.projectionSource?.deref() === family.current;
          retainedSlots[slot] = canCaptureProjection || selectedValue.storage.references > formed.program.storageUseCounts[slot]!;
        }
      }
      const replays = !shared && backend === this.#gpuBackend && formed.newlyComputed.length > 1
        ? selectActivationReplays(formed, retainedSlots) : undefined;
      const allocations = yield* awaitBackendResult(backend.execute(formed.program, formed.bindings, retainedSlots));
      for (const [slot, allocation] of allocations) {
        const boundValue = formed.valuesBySlot.get(slot);
        if (boundValue === undefined) {
          throw new TabgradError(
            "BACKEND_STATUS_ERROR",
            "The backend returned an allocation for an unknown program slot.",
            { backend: formed.program.domain, phase: "execution", slot },
          );
        }
        const existingMaterialization = this.#materializations.get(boundValue);
        if (existingMaterialization?.kind === "resident") {
          if (existingMaterialization.allocation !== allocation) {
            throw new TabgradError(
              "BACKEND_STATUS_ERROR",
              "The backend replaced a live resident allocation.",
              {
                backend: formed.program.domain,
                phase: "execution",
                slot,
              },
            );
          }
          continue;
        }
        this.#materializations.setResident(boundValue, allocation, backend);
      }
      if (!shared) this.#releaseCompletedDependencies(formed.newlyComputed, replays);
      const result = this.#materializations.get(value);
      if (result?.kind !== "resident") {
        throw new TabgradError(
          "BACKEND_STATUS_ERROR",
          "Execution completed without materializing the demanded result.",
          { backend: formed.program.domain, phase: "execution" },
        );
      }
    } catch (error) {
      throw retainProgramFailureContext(error, formed.program, "execution");
    }
  }

  #formProgram(root: TensorValue): FormedProgram<TensorValue> {
    const formed = formExecutableProgram(root, this.#materializations, this.#programs);
    this.#onProgramFormed?.(formed.program);
    return formed;
  }

  #releaseCompletedDependencies(values: readonly TensorValue[], replays?: ReadonlyMap<TensorValue, TensorValue>): void {
    let failures: unknown[] | undefined;
    for (const value of values) {
      try { this.#releaseDependencies(value, replays?.get(value)); }
      catch (error) { (failures ??= []).push(error); }
    }
    throwCleanupFailures(failures, "Completed program dependency cleanup failed.");
  }

  #enqueueEffect(steps: Generator<ExecutionStep, void, unknown>, release: () => void,
    admit?: () => void, write?: PendingWrite): void {
    this.#unpublishedEffects += 1;
    this.#enqueue(steps, release, admit, write).startAsyncProgress();
  }

  #enqueue<T>(steps: Generator<ExecutionStep, T, unknown>, release?: () => void,
    admit?: () => void, write?: PendingWrite): ExecutionRequest<T> {
    const request = new ExecutionRequest(
      steps,
      () => this.#advanceRequests(),
      () => this.#publishRequest(request),
      () => {
        // Publication is already authoritative. Report pin retirement failures
        // at session close without replacing the result or stranding drain.
        try { release?.(); }
        catch (error) { (this.#cleanupFailures ??= []).push(error); }
        this.#requestLeases -= 1;
        if (this.#requestLeases === 0) {
          this.#drainCompletion?.resolve();
          this.#drainCompletion = undefined;
        }
      },
      write,
    );
    this.#requestLeases += 1;
    if (this.#requestTail === undefined) this.#requestHead = request;
    else this.#requestTail.next = request;
    this.#requestTail = request;
    // Register mandatory work before logical publication can retire an old
    // owner. Its physical cleanup may fail, but cannot cancel accepted work.
    try { admit?.(); }
    // Only the synchronous producer of a run can defer its first advance.
    // Its finally block flushes even a partially admitted prefix.
    finally { if (write === undefined) this.#advanceRequests(); }
    return request;
  }

  #advanceRequests(): void {
    if (this.#advancing) return;
    this.#advancing = true;
    try {
      while (this.#requestHead !== undefined) {
        const current = this.#requestHead;
        current.advance();
        if (this.#requestHead === current) break;
      }
    } finally {
      this.#advancing = false;
    }
  }

  #publishRequest(request: QueuedExecutionRequest): void {
    this.#requestHead = request.next;
    request.next = undefined;
    if (this.#requestHead === undefined) {
      this.#requestTail = undefined;
    }
  }

  #drainRequests(): Promise<void> {
    if (this.#requestLeases === 0) return Promise.resolve();
    if (this.#drainCompletion === undefined) {
      let resolve!: () => void;
      const promise = new Promise<void>((onDrained) => { resolve = onDrained; });
      this.#drainCompletion = { promise, resolve };
    }
    return this.#drainCompletion.promise;
  }
}

export function createRuntimeSession(options: RuntimeSessionOptions = {}): RuntimeSession {
  return new RuntimeSession(options);
}

/** Acquire a ready, session-owned WebGPU device while preserving the CPU default. */
export async function createWebGpuRuntimeSession(
  options: WebGpuRuntimeSessionOptions = {},
): Promise<RuntimeSession> {
  const { manifestUrl, setupAbortSignal } = options;
  const memoryLimits = resolveRuntimeMemoryLimits(options.memoryLimits);
  const device = await acquireWebGpuDevice(setupAbortSignal);
  try {
    const backend = new WebGpuBackend(device);
    // Observe a loss already delivered with acquisition before publishing readiness.
    await Promise.resolve();
    assertWebGpuSetupActive(setupAbortSignal);
    backend.assertAvailable();
    return new RuntimeSession({ ...(manifestUrl === undefined ? {} : { manifestUrl }), memoryLimits,
      [RUNTIME_SESSION_GPU_BACKEND]: backend } as InternalRuntimeSessionOptions);
  } catch (error) {
    device.destroy();
    throw error;
  }
}

/** Yield only an actual suspension; prepared local CPU work remains synchronous. */
function* awaitBackendResult<T>(result: T | ExecutionTicket<T>): Generator<ExecutionStep, T, unknown> {
  if (!(result instanceof ExecutionTicket)) return result;
  return (yield result) as T;
}

/** @internal Read the mode before Python assigns its native context capture. */
export function getRecordingMode(session: RuntimeSession): boolean {
  return runtimeSessionAccess(session).recordingMode();
}

/** @internal Enter a Python scope on the same recording owner as JavaScript. */
export function enterNoGradScope(session: RuntimeSession): boolean {
  return runtimeSessionAccess(session).enterNoGrad();
}

/** @internal Restore a captured scope mode, including after its owner closes. */
export function restoreRecordingMode(session: RuntimeSession, previous: boolean): void {
  if (typeof previous !== "boolean") throw new TypeError("A captured recording mode must be boolean.");
  runtimeSessionAccess(session).restoreRecording(previous);
}

/** @internal Python binding retains its own groups and language objects. */
export function registerOptimizerLease(session: RuntimeSession, groups: readonly (readonly Tensor[])[]): OptimizerLease {
  return runtimeSessionAccess(session).registerOptimizer(groups);
}

/** @internal Native registration eligibility without exposing autograd metadata. */
export function isOptimizableParameter(handle: Tensor): boolean {
  const state = requireTensorState(handle);
  assertTensorOpen(state);
  return state.history === null || state.history.recipe === null || state.identity.retained;
}

/** @internal Prepare the owned backend before entering a synchronous frontend. */
export function prepareRuntimeSession(session: RuntimeSession): Promise<void> {
  return runtimeSessionAccess(session).prepare();
}

/** @internal Join mandatory effects at managed entry completion. */
export function completeRuntimeSession(session: RuntimeSession): Promise<void> {
  return runtimeSessionAccess(session).complete();
}

/** @internal Automatic frontend retirement preserves fallible cleanup for close. */
export function finalizeTensorExposure(handle: Tensor): void {
  const state = requireTensorState(handle);
  if (state.closed) return;
  state.closed = true;
  unregisterTensorFinalizer(state);
  runtimeSessionAccess(state.session).finalizeHandle(state);
}

/** @internal Bind current managed inputs or finish an ordinary discovery call. */
export function residentForward(session: RuntimeSession, declaration: symbol, inputs: readonly Tensor[], ordinary?: Tensor): Tensor | null {
  return runtimeSessionAccess(session).residentForward(declaration, inputs.map(requireTensorState),
    ordinary === undefined ? undefined : requireTensorState(ordinary));
}

/** @internal Attach a library-owned physical connection, not a public backend SPI. */
export function createConnectedRuntimeSession(backend: WebGpuExecutionBackend, memoryLimits: RuntimeMemoryLimits = {}): RuntimeSession {
  return new RuntimeSession({ memoryLimits, [RUNTIME_SESSION_GPU_BACKEND]: backend } as InternalRuntimeSessionOptions);
}

/** @internal Admit a captured Python number without creating a tensor for it. */
export function compareTensorScalar(session: RuntimeSession, handle: unknown, side: ScalarComparison["side"],
  source: ScalarSource, low: number, high: number): Tensor {
  const state = requireTensorState(handle);
  if (state.session !== session) throw new TabgradError("DIFFERENT_SESSION", "Comparison requires a tensor from this session.");
  return runtimeSessionAccess(session).compareScalar(state, side, source, low, high);
}

/** @internal Admit managed Python scalar branches on the condition's device. */
export function selectTensorScalars(session: RuntimeSession, condition: Tensor,
  left: Tensor | WrappedSelectionOperand, right: Tensor | WrappedSelectionOperand): Tensor {
  return runtimeSessionAccess(session).selectScalars(requireTensorState(condition),
    "category" in left ? left : requireTensorState(left), "category" in right ? right : requireTensorState(right));
}

/** @internal Resolve exact coordinates while the managed interpreter is parked. */
export function whereTensorCoordinatesSynchronously(session: RuntimeSession, condition: Tensor): Tensor[] {
  return runtimeSessionAccess(session).coordinatesSynchronously(requireTensorState(condition));
}

/** @internal Observe an opaque handle through its owning session's common request path. */
export function observeTensorSynchronously(session: RuntimeSession, handle: unknown,
  format: ObservationFormat = "numeric"): TensorObservation {
  const state = requireTensorState(handle);
  assertTensorOpen(state);
  if (state.session !== session) {
    throw new TabgradError("DIFFERENT_SESSION", "Observation requires a tensor from this session.");
  }
  return runtimeSessionAccess(session).observeSynchronously(state, format);
}

/** @internal */
export function createRuntimeSessionForTesting(
  options: RuntimeSessionOptions & { readonly forceVariant: WasmVariant },
  onProgramFormed?: (program: ExecutableProgram) => void,
  beforeReadback?: () => void,
  beforeCopyPublication?: () => void,
  updateLimits?: Partial<UpdateLimits>,
): RuntimeSession {
  const testConfiguration: RuntimeSessionTestConfiguration = {
    forceVariant: options.forceVariant,
    ...(onProgramFormed === undefined ? {} : { onProgramFormed }),
    ...(beforeReadback === undefined ? {} : { beforeReadback }),
    ...(beforeCopyPublication === undefined ? {} : { beforeCopyPublication }),
    ...(updateLimits === undefined ? {} : { updateLimits }),
  };
  return new RuntimeSession({
    ...options,
    [RUNTIME_SESSION_TEST_CONFIGURATION]: testConfiguration,
  } as InternalRuntimeSessionOptions);
}

/** @internal */
export function countResidentProgramReferencesForTesting(
  session: RuntimeSession,
): number {
  return runtimeSessionAccess(session).countResidentProgramReferences();
}

/** @internal Inspect actual strong dependency edges, including closed handles. */
export function inspectTensorAncestryForTesting(handle: Tensor): {
  readonly values: number;
  readonly operations: number;
  readonly releasedValues: number;
} {
  const pending = [requireTensorState(handle).value];
  const seen = new Set<TensorValue>();
  let operations = 0;
  let releasedValues = 0;
  while (pending.length > 0) {
    const value = pending.pop()!;
    if (seen.has(value)) continue;
    seen.add(value);
    if (value.references === 0) releasedValues += 1;
    if (value.producer !== null) {
      operations += 1;
      pending.push(...value.producer.inputs);
    }
  }
  return { values: seen.size, operations, releasedValues };
}

/** @internal Inspect actual descriptor reachability, beyond live-owner counters. */
export function inspectTensorReachabilityForTesting(handle: Tensor): { readonly values: number; readonly families: number } {
  const pending: object[] = [requireTensorState(handle).value];
  const seen = new Set<object>();
  let values = 0;
  let families = 0;
  while (pending.length !== 0) {
    const object = pending.pop()!;
    if (seen.has(object)) continue;
    seen.add(object);
    if (object instanceof TensorValue) values += 1;
    if (object instanceof TensorFamily) families += 1;
    for (const key of Object.keys(object)) {
      // Control outcomes and causal diagnostics are separate from numeric reachability.
      if (key === "outcomes" || key === "provenance") continue;
      const child: unknown = Reflect.get(object, key);
      if (typeof child === "object" && child !== null) pending.push(child);
    }
  }
  return { values, families };
}

/** @internal Inspect production owners, without retaining inspected objects. */
export function inspectRuntimeOwnershipForTesting(session: RuntimeSession): RuntimeOwnership {
  return runtimeSessionAccess(session).ownership();
}

/** @internal Snapshot semantic owning occurrences and cumulative collector work. */
export function inspectRuntimeSemanticOwnershipForTesting(session: RuntimeSession): RuntimeSemanticOwnership {
  return runtimeSessionAccess(session).semanticOwnership();
}

/** @internal Retained logical bytes outlive the transient tensor owners. */
export function inspectProgramRetentionForTesting(session: RuntimeSession): { definitions: number; variants: number } {
  return runtimeSessionAccess(session).programRetention();
}

/** @internal Native version-counter diagnostic, outside the supported public API. */
export function inspectTensorVersionForTesting(handle: Tensor): number {
  return requireTensorState(handle).family.version;
}

// Compare descriptors, never getters, after public argument normalization.
const canonicalTensorMethods = {
  add: Tensor.prototype.add, mul: Tensor.prototype.mul, view: Tensor.prototype.view, close: Tensor.prototype.close,
};
const canonicalTensorEntries = Object.entries(canonicalTensorMethods);
const canonicalSessionMethods = ["noGrad", "tensor"].map(
  name => [name, Object.getOwnPropertyDescriptor(RuntimeSession.prototype, name)!] as const);

function hasCanonicalGradientClassDispatch(): boolean {
  // Synchronous failure publication assigns the inherited name and may
  // read an absent cause while other receivers are still being constructed.
  return hasCanonicalInstanceCheck(TensorIdentity) && hasCanonicalInstanceCheck(TensorValue)
    && hasCanonicalInstanceCheck(ExecutionTicket) && hasCanonicalInstanceCheck(IndexSelectionDerivative)
    && hasCanonicalInstanceCheck(TabgradError, Error) && Object.getPrototypeOf(TabgradError.prototype) === Error.prototype
    && !Object.hasOwn(TabgradError.prototype, "name") && !Object.hasOwn(TabgradError.prototype, "cause")
    && hasCanonicalInstanceCheck(MatrixShapeError, TypeError)
    && hasCanonicalInstanceCheck(BroadcastCapacityError, TypeError);
}

function hasCanonicalRuntimeDispatch(session: RuntimeSession): boolean {
  if (Object.getPrototypeOf(session) !== RuntimeSession.prototype
    || Object.getPrototypeOf(RuntimeSession.prototype) !== Object.prototype
    || Object.getPrototypeOf(Tensor.prototype) !== Object.prototype
    || Object.getPrototypeOf(Object.prototype) !== null
    || Object.hasOwn(Tensor.prototype, "then") || Object.hasOwn(Object.prototype, "then")) return false;
  for (const [name, expected] of canonicalSessionMethods) {
    const actual = Object.getOwnPropertyDescriptor(RuntimeSession.prototype, name);
    if (Object.hasOwn(session, name) || actual === undefined
      || actual.value !== expected.value || actual.get !== expected.get || actual.set !== expected.set) return false;
  }
  for (const [name, expected] of canonicalTensorEntries) {
    const actual = Object.getOwnPropertyDescriptor(Tensor.prototype, name);
    if (actual === undefined || !Object.hasOwn(actual, "value") || actual.value !== expected) return false;
  }
  return true;
}


/** @internal Incoming equivalence is independent of storage and JS occurrence identity. */
export function getTensorIncomingIdentity(handle: Tensor): object {
  const state = requireTensorState(handle);
  assertTensorOpen(state);
  return state.identity.incomingIdentity;
}

/** @internal Canonical frontend lookup may contain a host-closed exposure. */
export function isTensorExposureOpen(handle: Tensor): boolean {
  return !requireTensorState(handle).closed;
}


/** @internal Python conversion retires only its own gradient-property lease. */
export function acquireGradientExposure(handle: Tensor): Tensor | null {
  const state = requireTensorState(handle);
  assertTensorOpen(state);
  return runtimeSessionAccess(state.session).ownGradient(state);
}


/** @internal Reusing another exposure must not discard its additional causal error. */
export function gradientExposureNeedsCompletion(result: Tensor, canonical: Tensor): boolean {
  const state = requireTensorState(result), existing = requireTensorState(canonical);
  assertTensorOpen(state); assertTensorOpen(existing);
  if (state.session !== existing.session) throw new TabgradError("DIFFERENT_SESSION", "Gradient exposures must share their session.");
  const incoming = state.value.outcomes;
  if (incoming.length === 0) return false;
  const present = new Set(existing.value.outcomes);
  return incoming.some(outcome => outcome.state.kind !== "success" && !present.has(outcome));
}

/** @internal Complete compact causal controls without demanding gradient payload. */
export function completeGradientExposure(session: RuntimeSession, handle: Tensor): void {
  const state = requireTensorState(handle);
  assertTensorOpen(state);
  if (state.session !== session) throw new TabgradError("DIFFERENT_SESSION", "Gradient completion requires its owning session.");
  runtimeSessionAccess(session).completeGradient(state);
}
