import { independentSubmissionLength } from "../backends/webgpu/kernel-dispatch.js";
import type { WebGpuExecutionBackend } from "../backends/webgpu/webgpu-backend.js";
import type { ExecutionTicket } from "../execution/execution-ticket.js";
import type { QueuedExecutionRequest } from "./execution-request.js";
import { formExecutableProgram, type FormedProgram, type Materialization } from "./program-formation.js";
import type { TensorValue } from "./tensor-value.js";

// Bound both host-side lookahead and GPU overlap. Large individual operations
// remain eligible without charging the one allocation they already require.
const MAX_MEMBERS = 8;
const MAX_EXTRA_BYTES = 1024 * 1024;

/** Select only an adjacent prefix of the FIFO, at the point its inputs must be ready. */
export function formIndependentWrites(head: QueuedExecutionRequest,
  materializations: { get(value: TensorValue): Materialization | undefined },
  backend: WebGpuExecutionBackend, spareBytes: number): FormedProgram<TensorValue> | undefined {
  const first = head.write;
  if (first === undefined || head.next?.write?.boundary !== first.boundary || spareBytes <= 0) return;
  const state = backend.diagnostics();
  if (state.state !== "ready" || state.pendingSubmissions !== 0 || state.unknownCompletionBytes !== 0) return;

  const reads = new Set<object>(), writes = new Set<object>();
  const roots: TensorValue[] = [];
  let request: QueuedExecutionRequest | undefined = head;
  while (request?.write?.boundary === first.boundary && roots.length < MAX_MEMBERS) {
    const { source, previous, prerequisites } = request.write;
    const producer = source.producer;
    if (producer === null || source.storageValue !== source || materializations.get(source) !== undefined
      || prerequisites.some(outcome => outcome.state.kind !== "success")) break;
    // Whole-storage aliases can share bytes without sharing a version counter.
    // Repeated destinations can also change backing between two captures.
    const version = previous.versionCounter;
    if (version === null || writes.has(version) || reads.has(version) || writes.has(previous.storage)
      || reads.has(previous.storage) || writes.has(source.storage) || reads.has(source.storage)) break;
    if (producer.inputs.some(input => {
      const binding = materializations.get(input);
      return binding?.kind !== "resident" || binding.backend !== backend || writes.has(input.storage)
        || (input.versionCounter !== null && writes.has(input.versionCounter));
    })) break;
    for (const input of producer.inputs) {
      reads.add(input.storage);
      if (input.versionCounter !== null) reads.add(input.versionCounter);
    }
    writes.add(version);
    writes.add(previous.storage);
    writes.add(source.storage);
    roots.push(source);
    request = request.next;
  }
  if (roots.length < 2) return;
  const formed = formExecutableProgram(first.source, materializations, undefined, roots.slice(1));
  const count = independentSubmissionLength(formed.program, state.limits, Math.min(spareBytes, MAX_EXTRA_BYTES));
  if (count < 2) return;
  const selected = count === roots.length ? formed
    : formExecutableProgram(first.source, materializations, undefined, roots.slice(1, count));

  // The head yields the physical tickets. All members join their drain, even
  // if a causal failure prevents a follower from executing its own generator.
  const drains: ExecutionTicket<unknown>[] = [];
  request = head;
  for (let i = 0; i < count; i++) {
    request!.write!.shared = { program: selected.program, slot: selected.program.computations[i]!.output, drains };
    request = request!.next;
  }
  return selected;
}
