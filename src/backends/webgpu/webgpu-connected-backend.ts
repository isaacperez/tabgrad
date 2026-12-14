import { programDefinitionBytes, retainProgram, type RetainedProgram } from "../../execution/program-retention.js";
import type { BackendCapabilities, ProgramBinding, ResidentAllocation } from "../../execution/backend.js";
import { TabgradError } from "../../shared/errors.js";
import { assertBackendProgram } from "../../execution/backend.js";
import type { ExecutableProgram, ProgramSlot } from "../../execution/executable-program.js";
import type { ExecutionTicket } from "../../execution/execution-ticket.js";
import { assertTensorPayload, copyTensorPayload, hostTensorPayload, type HostTensorPayload } from "../../execution/tensor-payload.js";
import { tensorElementCount } from "../../runtime/tensor-shape.js";
import { tensorByteLength, type TensorDType } from "../../shared/tensor-dtype.js";
import { capturePrototypeDispatch, hasCanonicalInstanceCheck, isRecord } from "../../shared/object-shape.js";
import { captureWebGpuDispatch, type WebGpuDiagnostics, type WebGpuExecutionBackend } from "./webgpu-backend.js";
import { WEBGPU_PAYLOAD_PROTOCOL_VERSION, GPU_GENERATION, GPU_ACCOUNTED, GPU_CONSUMED, GPU_CONTROL_LENGTH, GPU_METRIC_LENGTH, GPU_PULSE, assertGpuConnectionActive,
  isWebGpuCapabilities, readGpuMetrics, retireGpuConnection, snapshotWebGpuCapabilities, type WebGpuConnection, type WebGpuConnectionData } from "./webgpu-connection.js";
import { hasCanonicalPendingDispatch, PendingGpuCompletions } from "./webgpu-pending-completions.js";
import { hasCanonicalCompletionDispatch, SharedGpuCompletion } from "./webgpu-shared-completion.js";
import { coordinateGeometry, coordinatePayloadBytes, type WhereCoordinates } from "../../execution/where-coordinates.js";

interface ConnectionProgram extends RetainedProgram {
  id: number | undefined;
  ready: boolean;
}

interface ProgramPacket {
  readonly program?: ExecutableProgram;
  readonly programId?: number;
  readonly keepProgramIds?: readonly number[];
}

class ConnectedAllocation {
  constructor(readonly id: number) {}
}

/** Claim once across structured clones, before any fallible interpreter setup. */
export function consumeWebGpuConnection(connection: WebGpuConnection): WebGpuConnectionData {
  if (!isRecord(connection) || connection.connectionType !== "tabgrad-webgpu" || connection.protocolVersion !== WEBGPU_PAYLOAD_PROTOCOL_VERSION
    || !(connection.port instanceof MessagePort) || !(connection.supervision instanceof MessagePort)
    || !(connection.control instanceof SharedArrayBuffer) || connection.control.byteLength !== GPU_CONTROL_LENGTH * 4
    || !(connection.metrics instanceof SharedArrayBuffer) || connection.metrics.byteLength !== GPU_METRIC_LENGTH * 8
    || !isWebGpuCapabilities(connection.capabilities) || !isRecord(connection.diagnostics)) {
    throw new TabgradError("BACKEND_LOAD_FAILED", "A library-issued WebGPU connection is required.");
  }
  const control = new Int32Array(connection.control);
  if (Atomics.compareExchange(control, GPU_CONSUMED, 0, 1) !== 0) {
    throw new TabgradError("PYTHON_CONNECTION_IN_USE", "The WebGPU connection has already been consumed.");
  }
  return connection as unknown as WebGpuConnectionData;
}

/** Hand ownership back to the independently supervised producer on setup failure. */
export function retireFailedGpuAttachment(connection: WebGpuConnectionData): void {
  retireGpuConnection(new Int32Array(connection.control));
  try { connection.port.postMessage({ kind: "close" }); }
  finally { connection.port.close(); connection.supervision.close(); }
}

/** Physical transport below the runtime: no semantic tensor calls or numerical policy. */
export class ConnectedWebGpuBackend implements WebGpuExecutionBackend {
  readonly synchronousObservation = true;
  readonly #retirement = new AbortController();
  get retirement(): AbortSignal { return this.#retirement.signal; }
  readonly capabilities: BackendCapabilities;
  readonly #connection: WebGpuConnectionData;
  readonly #control: Int32Array;
  readonly #pending: PendingGpuCompletions;
  readonly #allocations = new Map<number, ConnectedAllocation>();
  readonly #programs: ConnectionProgram[] = [];
  #lastProgramId = 0;
  #closing: Promise<void> | undefined;

  constructor(connection: WebGpuConnectionData) {
    this.#connection = connection;
    this.#control = new Int32Array(connection.control);
    this.#pending = new PendingGpuCompletions(this.#control, (subscription) => connection.port.postMessage(subscription));
    assertGpuConnectionActive(this.#control);
    try { Atomics.wait(this.#control, GPU_PULSE, Atomics.load(this.#control, GPU_PULSE), 0); }
    catch (cause) {
      throw new TabgradError("SYNCHRONOUS_OBSERVATION_UNAVAILABLE", "Managed WebGPU attachment requires a worker where Atomics.wait is allowed.", {}, cause);
    }
    this.capabilities = snapshotWebGpuCapabilities(connection.capabilities);
    connection.port.addEventListener("message", this.#onProgress);
    connection.supervision.addEventListener("message", this.#onProgress);
    const port = connection.port;
    port.start();
    connection.supervision.start();
    registerConnectedDispatch(this, () => hasCanonicalInstanceCheck(ConnectedAllocation)
      && Object.getOwnPropertyDescriptor(connection, "port")?.value === port
      && canonicalPort?.(port) === true && hasCanonicalCompletionDispatch()
      && hasCanonicalPendingDispatch(this.#pending) && this.#pending.empty);
  }

  get ready(): boolean {
    if (this.#closing !== undefined) return false;
    if (Atomics.load(this.#control, GPU_GENERATION) === 0) return true;
    this.#retirePrograms();
    return false;
  }

  #retirePrograms(): void {
    this.#programs.length = 0;
    this.#retirement.abort();
  }

  assertAvailable(): void {
    this.#onProgress();
    assertGpuConnectionActive(this.#control);
    if (this.#closing !== undefined) throw new TabgradError("CLOSED_SESSION", "The connected WebGPU backend is closed.");
  }

  diagnostics(): WebGpuDiagnostics {
    const snapshot = readGpuMetrics(this.#connection.metrics, this.#connection.diagnostics, this.#control);
    return this.#closing === undefined ? snapshot : Object.freeze({ ...snapshot, state: snapshot.state === "ready" ? "closed" : snapshot.state });
  }

  prepare(program?: ExecutableProgram): undefined {
    this.assertAvailable();
    if (program !== undefined) assertBackendProgram(this.capabilities, program);
    // Pipeline preparation progresses in the physical worker as part of its
    // finite execution ticket. Registration belongs to execute, never prepare.
    return undefined;
  }

  execute(program: ExecutableProgram, bindings: ReadonlyMap<ProgramSlot, ProgramBinding>, retainedSlots: readonly boolean[]):
    ExecutionTicket<ReadonlyMap<ProgramSlot, ResidentAllocation>> {
    this.assertAvailable();
    assertBackendProgram(this.capabilities, program);
    const transferables: Transferable[] = [];
    const entries = [...bindings].map(([slot, binding]) => {
      if (binding.resident !== undefined) return { slot, resident: this.#requireAllocation(binding.resident).id };
      if (binding.hostData === undefined) throw new TabgradError("BACKEND_STATUS_ERROR", "Missing GPU binding.");
      const value = program.values[slot]!;
      assertTensorPayload(binding.hostData, value.dtype, tensorElementCount(value.shape));
      const hostData = copyTensorPayload(binding.hostData);
      transferables.push(hostData.bytes.buffer);
      return { slot, hostData };
    });
    const packet = this.#programPacket(program);
    const install = packet.program === undefined ? undefined : packet.programId;
    try {
      return this.#request({ kind: "execute", ...packet, bindings: entries, retainedSlots }, program.values.length * 16,
        (payload) => {
          const allocations = this.#decodeAllocations(payload);
          if (install !== undefined) this.#settleProgram(install, true);
          return allocations;
        }, { transferables, install }).ticket;
    } catch (error) {
      if (install !== undefined) this.#settleProgram(install, false);
      throw error;
    }
  }

  #programPacket(program: ExecutableProgram): ProgramPacket {
    if (program.computations.length === 0 || !Object.isFrozen(program)) return { program };
    const index = this.#programs.findIndex(entry => entry.program === program);
    if (index < 0) {
      // Keep one-use definitions out of the physical worker's registry.
      retainProgram(this.#programs, { program, bytes: programDefinitionBytes(program), id: undefined, ready: false });
      return { program };
    }
    const entry = this.#programs[index]!;
    if (index !== this.#programs.length - 1) this.#programs.push(this.#programs.splice(index, 1)[0]!);
    if (entry.id !== undefined) return entry.ready ? { programId: entry.id } : { program };
    if (this.#lastProgramId === Number.MAX_SAFE_INTEGER) return { program };

    // The ordered port carries the live set on installs only. Acknowledgements
    // can arrive out of order and never decide which entries to evict.
    const keepProgramIds: number[] = [];
    for (const prior of this.#programs) if (prior.id !== undefined) keepProgramIds.push(prior.id);
    entry.id = ++this.#lastProgramId;
    return { program, programId: entry.id, keepProgramIds };
  }

  #settleProgram(id: number, success: boolean): void {
    const entry = this.#programs.find(current => current.id === id);
    if (entry === undefined) return;
    if (success) entry.ready = true;
    else entry.id = undefined;
  }

  whereCoordinates(input: ResidentAllocation, dtype: TensorDType, shape: readonly number[]): ExecutionTicket<WhereCoordinates> {
    this.assertAvailable();
    const resident = this.#requireAllocation(input);
    const { dimensions, elements } = coordinateGeometry(shape);
    const bytes = (dimensions.length + 1) * Float64Array.BYTES_PER_ELEMENT;
    return this.#request({ kind: "where-coordinates", allocation: resident.id, dtype, shape }, bytes, (payload) => {
      if (payload.byteLength !== bytes) throw new TabgradError("BACKEND_STATUS_ERROR", "Invalid GPU coordinate result extent.");
      const words = new Float64Array(payload.buffer, payload.byteOffset, dimensions.length + 1);
      const count = words[0]!;
      coordinatePayloadBytes(count, elements, dimensions.length, this.capabilities.maximumTensorBytes);
      const seen = new Set<number>();
      const axes: ConnectedAllocation[] = [];
      for (const id of words.subarray(1)) {
        if (!Number.isSafeInteger(id) || id <= 0 || seen.has(id) || this.#allocations.has(id)) {
          throw new TabgradError("BACKEND_STATUS_ERROR", "Invalid connected GPU coordinate identity.");
        }
        seen.add(id);
        axes.push(new ConnectedAllocation(id));
      }
      for (const axis of axes) this.#allocations.set(axis.id, axis);
      return { count, axes };
    }, { retireOnInvalidResult: true }).ticket;
  }

  read(allocation: ResidentAllocation, length: number, dtype: TensorDType): ExecutionTicket<HostTensorPayload> {
    this.assertAvailable();
    const resident = this.#requireAllocation(allocation);
    const byteLength = tensorByteLength(dtype, length);
    return this.#request({ kind: "read", allocation: resident.id, length, dtype }, byteLength,
      (payload) => {
        if (payload.byteLength !== byteLength) throw new TabgradError("BACKEND_STATUS_ERROR", "Invalid GPU readback extent.");
        return hostTensorPayload(dtype, length, payload.slice());
      }).ticket;
  }

  release(allocation: ResidentAllocation): void {
    const resident = this.#requireAllocation(allocation);
    this.#allocations.delete(resident.id);
    if (Atomics.load(this.#control, 0) !== 0) return;
    this.#request({ kind: "release", allocation: resident.id }, 0, () => undefined).read();
  }

  close(): Promise<void> {
    this.#closing ??= Promise.resolve().then(() => this.#close());
    return this.#closing;
  }

  #close(): void {
    this.#retirePrograms();
    if (Atomics.load(this.#control, GPU_ACCOUNTED) === 0) this.#connection.port.postMessage({ kind: "close" });
    while (Atomics.load(this.#control, GPU_ACCOUNTED) === 0) {
      const pulse = Atomics.load(this.#control, GPU_PULSE);
      if (Atomics.load(this.#control, GPU_ACCOUNTED) === 0) Atomics.wait(this.#control, GPU_PULSE, pulse);
    }
    this.#onProgress();
    this.#allocations.clear();
    this.#connection.port.close();
    this.#connection.supervision.close();
    if (Atomics.load(this.#control, GPU_ACCOUNTED) === 2) {
      throw new TabgradError("BACKEND_STATUS_ERROR", "GPU worker cleanup was not acknowledged.", { physicalCompletion: "unknown" });
    }
  }

  readonly #onProgress = (): void => {
    if (Atomics.load(this.#control, GPU_GENERATION) !== 0) this.#retirePrograms();
    this.#pending.advance();
  };

  #request<T>(message: Record<string, unknown>, bytes: number, decode: (payload: Uint8Array) => T,
    options: { transferables?: Transferable[]; install?: number | undefined; retireOnInvalidResult?: boolean } = {}): SharedGpuCompletion<T> {
    this.#onProgress();
    assertGpuConnectionActive(this.#control);
    const completion: SharedGpuCompletion<T> = new SharedGpuCompletion(this.#control, bytes, decode, () => this.#pending.delete(completion),
      (invalidResult) => {
        if (options.install !== undefined) this.#settleProgram(options.install, false);
        this.#pending.failed(completion);
        if (invalidResult && options.retireOnInvalidResult) {
          // A malformed result may contain unknown allocation IDs. Retire the
          // whole connection so the worker accounts for these allocations.
          retireGpuConnection(this.#control);
          this.#connection.port.postMessage({ kind: "close" });
        }
      });
    const requestId = this.#pending.add(completion);
    try { this.#connection.port.postMessage({ ...message, requestId, completion: completion.buffer }, options.transferables ?? []); }
    catch (error) {
      this.#pending.delete(completion);
      retireGpuConnection(this.#control);
      this.#onProgress();
      throw new TabgradError("BACKEND_STATUS_ERROR", "GPU request transfer failed.", { phase: "transport" }, error);
    }
    return completion;
  }

  #requireAllocation(allocation: ResidentAllocation): ConnectedAllocation {
    if (!(allocation instanceof ConnectedAllocation) || this.#allocations.get(allocation.id) !== allocation) {
      throw new TabgradError("BACKEND_STATUS_ERROR", "A foreign or released connected GPU allocation was used.");
    }
    return allocation;
  }

  #decodeAllocations(payload: Uint8Array): ReadonlyMap<ProgramSlot, ResidentAllocation> {
    if (payload.byteLength % 16 !== 0) throw new TabgradError("BACKEND_STATUS_ERROR", "Invalid GPU allocation mapping.");
    const pairs = new Float64Array(payload.buffer, payload.byteOffset, payload.byteLength / 8);
    const result = new Map<ProgramSlot, ResidentAllocation>();
    for (let index = 0; index < pairs.length; index += 2) {
      const slot = pairs[index]!;
      const id = pairs[index + 1]!;
      if (!Number.isSafeInteger(slot) || slot < 0 || !Number.isSafeInteger(id) || id <= 0 || result.has(slot)) {
        throw new TabgradError("BACKEND_STATUS_ERROR", "Invalid connected GPU identity.");
      }
      let allocation = this.#allocations.get(id);
      if (allocation === undefined) { allocation = new ConnectedAllocation(id); this.#allocations.set(id, allocation); }
      result.set(slot, allocation);
    }
    return result;
  }
}

const registerConnectedDispatch = captureWebGpuDispatch(ConnectedWebGpuBackend.prototype, true);
const canonicalPort = typeof MessagePort === "undefined" ? undefined
  : capturePrototypeDispatch(MessagePort.prototype, ["postMessage"]);
