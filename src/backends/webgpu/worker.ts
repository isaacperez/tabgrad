import { PROGRAM_BYTE_LIMIT, PROGRAM_ENTRY_LIMIT, programDefinitionBytes, type RetainedProgram } from "../../execution/program-retention.js";
import { GPU_PROGRESS_ACKNOWLEDGED, GPU_PROGRESS_FLAGS, isGpuProgressPath, markGpuProgress, type GpuProgressPath } from "./webgpu-progress-notification.js";
import { wakeGpuObservers } from "./webgpu-connection.js";
import { WebGpuBackend } from "./webgpu-backend.js";
import type { ProgramBinding, ResidentAllocation } from "../../execution/backend.js";
import { ExecutableProgram } from "../../execution/executable-program.js";
import { assertTensorPayload, type HostTensorPayload } from "../../execution/tensor-payload.js";
import { isTensorDType, type TensorDType } from "../../shared/tensor-dtype.js";
import { ExecutionTicket } from "../../execution/execution-ticket.js";
import { acquireWebGpuDevice } from "./webgpu-device.js";
import { WEBGPU_PAYLOAD_PROTOCOL_VERSION, GPU_ACCOUNTED, GPU_CONTROL_LENGTH, GPU_METRIC_LENGTH, assertGpuConnectionActive, retireGpuConnection, writeGpuMetrics } from "./webgpu-connection.js";
import { publishSharedGpuDrain, publishSharedGpuFailure, publishSharedGpuSuccess, sharedGpuPayload } from "./webgpu-shared-completion.js";
import { TabgradError } from "../../shared/errors.js";
import { isRecord } from "../../shared/object-shape.js";
import { encodeGpuFailure } from "./webgpu-failure-diagnostic.js";
import { coordinateGeometry, type WhereCoordinates } from "../../execution/where-coordinates.js";

function invalidRegistration(): TabgradError {
  return new TabgradError("BACKEND_STATUS_ERROR", "Invalid GPU program registration.", {
    backend: "webgpu", phase: "transport-program",
  });
}

interface PhysicalRequest {
  install?: number;
  progress: GpuProgressPath | undefined;
}

interface PhysicalWorkerScope {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: unknown): void;
}

/** The packaged entry owns device acquisition even after the host cancels. */
class PhysicalGpuWorker {
  readonly #scope: PhysicalWorkerScope;
  #backend: WebGpuBackend | undefined;
  #control: Int32Array | undefined;
  #port: MessagePort | undefined;
  #acquisition: Promise<void> | undefined;
  #closing: Promise<void> | undefined;
  #metrics: SharedArrayBuffer | undefined;
  readonly #pending = new Set<Promise<void>>();
  readonly #requests = new Map<number, PhysicalRequest>();
  readonly #allocations = new Map<number, ResidentAllocation>();
  readonly #identities = new WeakMap<ResidentAllocation, number>();
  readonly #programs = new Map<number, RetainedProgram & { ready: boolean }>();
  #lastProgramId = 0;
  #nextAllocation = 0;

  constructor(scope: PhysicalWorkerScope) {
    this.#scope = scope;
    scope.addEventListener("message", this.#onMessage);
  }

  readonly #onMessage = (event: MessageEvent<unknown>): void => {
    if (!isRecord(event.data)) return;
    const message = event.data;
    if (message.kind === "initialize" && this.#acquisition === undefined && this.#closing === undefined
      && message.port instanceof MessagePort && message.control instanceof SharedArrayBuffer
      && message.control.byteLength === GPU_CONTROL_LENGTH * Int32Array.BYTES_PER_ELEMENT
      && message.metrics instanceof SharedArrayBuffer && message.metrics.byteLength === GPU_METRIC_LENGTH * 8) {
      this.#control = new Int32Array(message.control);
      this.#port = message.port;
      this.#metrics = message.metrics;
      if (message.protocolVersion !== WEBGPU_PAYLOAD_PROTOCOL_VERSION) {
        this.#scope.postMessage({ kind: "failure", diagnostic: encodeGpuFailure(new TabgradError(
          "BACKEND_LOAD_FAILED", "The GPU worker payload protocol does not match this package.",
        )) });
        this.#closing = this.#close();
        return;
      }
      this.#port.addEventListener("message", this.#onBackendMessage);
      this.#port.start();
      this.#acquisition = this.#acquire();
    } else if (message.kind === "close") {
      if (this.#control !== undefined) retireGpuConnection(this.#control);
      this.#closing ??= this.#close();
    }
  };

  readonly #onBackendMessage = (event: MessageEvent<unknown>): void => {
    if (!isRecord(event.data)) return;
    const message = event.data;
    if (message.kind === "close") {
      this.#closing ??= this.#close();
      return;
    }
    if (message.kind === "watch-drain") { this.#watchDrain(message); return; }
    if (!(message.completion instanceof SharedArrayBuffer)) return;
    const completion = message.completion;
    const request: PhysicalRequest = { progress: undefined };
    const requestId = validRequestId(message.requestId) ? message.requestId : undefined;
    if (requestId !== undefined) this.#requests.set(requestId, request);
    const work = this.#run(message, completion, request);
    this.#pending.add(work);
    void work.finally(() => {
      this.#pending.delete(work);
      if (requestId !== undefined && this.#requests.get(requestId) === request) this.#requests.delete(requestId);
    });
  };

  #watchDrain(message: Record<string, unknown>): void {
    if (!validRequestId(message.requestId) || !(message.completion instanceof SharedArrayBuffer)
      || message.completion.byteLength < 16 || !isGpuProgressPath(message.progress)) return;
    const request = this.#requests.get(message.requestId);
    if (request !== undefined) request.progress = message.progress;
    // Late subscriptions still acknowledge authoritative state; no history or
    // synthetic drain is needed once the producer has finished the request.
    markGpuProgress(message.progress);
    Atomics.or(new Int32Array(message.completion, 0, 4), GPU_PROGRESS_FLAGS, GPU_PROGRESS_ACKNOWLEDGED);
    wakeGpuObservers(this.#control!);
    this.#port!.postMessage({ kind: "progress" });
  }

  async #run(message: Record<string, unknown>, completion: SharedArrayBuffer, request: PhysicalRequest): Promise<void> {
    let drained: Promise<void> | undefined;
    let coordinates: WhereCoordinates | undefined;
    try {
      assertGpuConnectionActive(this.#control!);
      if (this.#backend === undefined || this.#closing !== undefined) throw new TabgradError("CLOSED_SESSION", "GPU service is unavailable.");
      const pending = message.kind === "where-coordinates"
        ? this.#coordinateInvocation(message, completion) : this.#perform(message, request);
      this.#updateMetrics();
      let result: Uint8Array | WhereCoordinates;
      if (pending instanceof ExecutionTicket) {
        drained = pending.drained;
        result = await pending.result;
      } else result = await pending;
      if (!(result instanceof Uint8Array)) coordinates = result;
      await drained;
      this.#updateMetrics();
      // Success is published after drain so parked Python can retire pins
      // without needing Promise callbacks in its own realm.
      publishSharedGpuSuccess(completion, this.#control!, coordinates === undefined
        ? result as Uint8Array : this.#encodeCoordinates(coordinates), request.progress);
      // A late completion cannot resurrect a definition evicted or retired
      // while this invocation held its own execution and drain obligations.
      if (request.install !== undefined) {
        const entry = this.#programs.get(request.install);
        if (entry !== undefined) entry.ready = true;
      }
    } catch (error) {
      if (request.install !== undefined) this.#programs.delete(request.install);
      if (coordinates !== undefined) for (const allocation of coordinates.axes) {
        const id = this.#identities.get(allocation);
        if (id !== undefined) this.#allocations.delete(id);
        this.#identities.delete(allocation);
        this.#backend!.release(allocation);
      }
      this.#updateMetrics();
      publishSharedGpuFailure(completion, this.#control!, error, request.progress);
      this.#port!.postMessage({ kind: "progress" });
      await drained;
      this.#updateMetrics();
      publishSharedGpuDrain(completion, this.#control!, request.progress);
    } finally {
      this.#port!.postMessage({ kind: "progress" });
    }
  }

  #coordinateInvocation(message: Record<string, unknown>, completion: SharedArrayBuffer): ExecutionTicket<WhereCoordinates> {
    if (!isTensorDType(message.dtype) || !Array.isArray(message.shape)
      || !Number.isSafeInteger(message.allocation) || (message.allocation as number) <= 0) {
      throw new TabgradError("BACKEND_STATUS_ERROR", "Invalid GPU coordinate request.");
    }
    // The structured clone can preserve holes, which size reducers skip.
    const shape = Array.from(message.shape as number[]);
    const { dimensions } = coordinateGeometry(shape);
    if (sharedGpuPayload(completion).byteLength !== (dimensions.length + 1) * Float64Array.BYTES_PER_ELEMENT) {
      throw new TabgradError("BACKEND_STATUS_ERROR", "Invalid GPU coordinate completion capacity.");
    }
    return this.#backend!.whereCoordinates(this.#requireAllocation(message.allocation as number), message.dtype, shape);
  }

  #encodeCoordinates(result: WhereCoordinates): Uint8Array {
    assertGpuConnectionActive(this.#control!);
    const lastId = this.#nextAllocation + result.axes.length;
    if (!Number.isSafeInteger(lastId)) {
      throw new TabgradError("RESOURCE_EXHAUSTED", "GPU allocation identity space is exhausted.");
    }
    const words = new Float64Array(result.axes.length + 1);
    words[0] = result.count;
    for (const [axis, allocation] of result.axes.entries()) {
      const id = this.#nextAllocation + axis + 1;
      words[axis + 1] = id;
      this.#identities.set(allocation, id);
      this.#allocations.set(id, allocation);
    }
    this.#nextAllocation = lastId;
    return new Uint8Array(words.buffer);
  }

  #requestedProgram(message: Record<string, unknown>, request: PhysicalRequest): ExecutableProgram {
    const { programId, keepProgramIds } = message;
    const definition = message.program as ExecutableProgram | undefined;
    if (programId === undefined && keepProgramIds === undefined && definition !== undefined) {
      return new ExecutableProgram(definition.values, definition.computations, definition.result);
    }
    if (typeof programId !== "number" || !Number.isSafeInteger(programId) || programId <= 0) throw invalidRegistration();
    if (definition === undefined) {
      const current = this.#programs.get(programId);
      if (keepProgramIds !== undefined || !current?.ready) throw invalidRegistration();
      return current.program;
    }
    if (programId <= this.#lastProgramId || !Array.isArray(keepProgramIds) || keepProgramIds.length >= PROGRAM_ENTRY_LIMIT
      || keepProgramIds.some(id => !Number.isSafeInteger(id) || id <= 0 || id >= programId)) throw invalidRegistration();
    this.#lastProgramId = programId;
    const program = new ExecutableProgram(definition.values, definition.computations, definition.result);
    const bytes = programDefinitionBytes(program);
    let total = bytes;
    for (const [id, entry] of this.#programs) {
      if (keepProgramIds.includes(id)) total += entry.bytes;
      else this.#programs.delete(id);
    }
    if (program.computations.length === 0 || !(total <= PROGRAM_BYTE_LIMIT)) throw invalidRegistration();
    this.#programs.set(programId, { program, bytes, ready: false });
    request.install = programId;
    return program;
  }

  #perform(message: Record<string, unknown>, request: PhysicalRequest): Uint8Array | Promise<Uint8Array> | ExecutionTicket<Uint8Array> {
    const backend = this.#backend!;
    if (message.kind === "execute") {
      const program = this.#requestedProgram(message, request);
      const bindings = new Map<number, ProgramBinding>();
      for (const binding of message.bindings as { slot: number; resident?: number; hostData?: HostTensorPayload }[]) {
        const value = program.values[binding.slot];
        if (value === undefined || value.source !== "binding") {
          throw new TabgradError("BACKEND_STATUS_ERROR", "Unknown GPU binding slot.");
        }
        const elements = program.elementCount(value.slot);
        if (binding.resident === undefined) {
          assertTensorPayload(binding.hostData, value.dtype, elements);
          bindings.set(binding.slot, { hostData: binding.hostData });
        } else {
          const resident = this.#requireAllocation(binding.resident);
          backend.validateResidentBinding(resident, value.dtype, elements);
          bindings.set(binding.slot, { resident });
        }
      }
      const state: { execution?: ExecutionTicket<ReadonlyMap<number, ResidentAllocation>> } = {};
      const result = this.#executePrepared(program, bindings, message.retainedSlots as readonly boolean[], state)
        .then((allocations) => this.#encodeAllocations(allocations));
      const drained = result.then(() => state.execution?.drained, () => state.execution?.drained).then(() => undefined);
      return new ExecutionTicket(result, drained);
    }
    if (message.kind === "read") {
      const result = backend.read(this.#requireAllocation(message.allocation as number), message.length as number, message.dtype as TensorDType);
      if (!(result instanceof ExecutionTicket)) return result.bytes;
      return new ExecutionTicket(result.result.then((value) => value.bytes), result.drained);
    }
    if (message.kind === "release") {
      const id = message.allocation as number;
      backend.release(this.#requireAllocation(id));
      this.#allocations.delete(id);
      return new Uint8Array();
    }
    throw new TabgradError("BACKEND_STATUS_ERROR", "Unknown GPU backend request.");
  }

  async #executePrepared(
    program: ExecutableProgram,
    bindings: ReadonlyMap<number, ProgramBinding>,
    retainedSlots: readonly boolean[],
    state: { execution?: ExecutionTicket<ReadonlyMap<number, ResidentAllocation>> },
  ): Promise<ReadonlyMap<number, ResidentAllocation>> {
    await this.#backend!.prepare(program);
    assertGpuConnectionActive(this.#control!);
    state.execution = this.#backend!.execute(program, bindings, retainedSlots);
    this.#updateMetrics();
    return await state.execution.result;
  }

  #encodeAllocations(allocations: ReadonlyMap<number, ResidentAllocation>): Uint8Array {
    const pairs = new Float64Array(allocations.size * 2);
    let offset = 0;
    for (const [slot, allocation] of allocations) {
      let id = this.#identities.get(allocation);
      if (id === undefined) {
        this.#nextAllocation += 1;
        if (!Number.isSafeInteger(this.#nextAllocation)) throw new TabgradError("RESOURCE_EXHAUSTED", "GPU allocation identity space is exhausted.");
        id = this.#nextAllocation;
        this.#identities.set(allocation, id);
      }
      this.#allocations.set(id, allocation);
      pairs[offset++] = slot;
      pairs[offset++] = id;
    }
    return new Uint8Array(pairs.buffer);
  }

  #requireAllocation(id: number): ResidentAllocation {
    const allocation = this.#allocations.get(id);
    if (allocation === undefined) throw new TabgradError("BACKEND_STATUS_ERROR", "Unknown GPU allocation identity.");
    return allocation;
  }

  #updateMetrics(): void {
    if (this.#backend !== undefined && this.#metrics !== undefined) writeGpuMetrics(this.#metrics, this.#backend.diagnostics());
  }

  async #acquire(): Promise<void> {
    try {
      const device = await acquireWebGpuDevice();
      this.#backend = new WebGpuBackend(device);
      void device.lost.then(() => {
        if (this.#closing !== undefined) return;
        if (this.#control !== undefined) retireGpuConnection(this.#control);
        this.#scope.postMessage({ kind: "failure" });
        this.#closing ??= this.#close();
      });
      await Promise.resolve();
      assertGpuConnectionActive(this.#control!);
      this.#backend.assertAvailable();
      this.#updateMetrics();
      this.#scope.postMessage({ kind: "ready", protocolVersion: WEBGPU_PAYLOAD_PROTOCOL_VERSION,
        capabilities: this.#backend.capabilities, diagnostics: this.#backend.diagnostics() });
    } catch (error) {
      this.#scope.postMessage({ kind: "failure", diagnostic: encodeGpuFailure(error) });
      // Do not await close here: it joins this acquisition itself.
      this.#closing ??= this.#close();
    }
  }

  async #close(): Promise<void> {
    this.#programs.clear();
    try {
      await this.#acquisition;
      await Promise.allSettled(this.#pending);
      await this.#backend?.close();
      this.#allocations.clear();
      this.#updateMetrics();
      if (this.#control !== undefined) {
        Atomics.store(this.#control, GPU_ACCOUNTED, 1);
        retireGpuConnection(this.#control);
      }
      this.#port?.postMessage({ kind: "progress" });
      this.#port?.close();
      this.#scope.postMessage({ kind: "closed" });
    } catch (_error) {
      if (this.#control !== undefined) retireGpuConnection(this.#control);
      this.#port?.close();
      this.#scope.postMessage({ kind: "lost" });
    }
  }
}

function validRequestId(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

/** Called only by the matching packaged physical-worker entry. */
export function startWebGpuWorker(): void {
  new PhysicalGpuWorker(globalThis as unknown as PhysicalWorkerScope);
}
