import { OperationRecord, type NumericalOperationDefinition, type TensorValue } from "./tensor-value.js";
import { programDefinitionBytes, retainProgram, type RetainedProgram } from "../execution/program-retention.js";
import { equalTensorShapes } from "./tensor-shape.js";
import type { ComparisonWords } from "../execution/comparison.js";
import type { ExecutionBackend, ProgramBinding, ResidentAllocation, TensorDevice } from "../execution/backend.js";
import type { HostTensorPayload } from "../execution/tensor-payload.js";
import type { TensorDType } from "../shared/tensor-dtype.js";
import {
  ExecutableProgram,
  type LoweredComputation,
  type ProgramProvenance,
  type ProgramSlot,
  type ProgramValue,
} from "../execution/executable-program.js";

/** The admitted, acyclic value graph read by formation; no ownership is transferred. */
export interface FormationValue<Value> {
  readonly storageValue: Value;
  readonly shape: readonly number[];
  readonly dtype: TensorDType;
  readonly device: TensorDevice;
  readonly layout: "contiguous";
  readonly provenance: ProgramProvenance;
  readonly producer: {
    readonly definition: { readonly loweredKind: LoweredComputation["kind"] };
    readonly inputs: readonly Value[];
    readonly provenance: ProgramProvenance;
    readonly alphaBits?: number | undefined;
    readonly matrixFlags?: number | undefined;
    readonly reduction?: LoweredComputation["reduction"];
    readonly selectionAxis?: number | undefined;
    readonly comparisonScalar?: ComparisonWords | undefined;
  } | null;
}

export type Materialization =
  | HostTensorPayload
  | { readonly kind: "resident"; readonly allocation: ResidentAllocation; readonly backend: ExecutionBackend };

/** Invocation associations stay separate from immutable, payload-free structure. */
export interface FormedProgram<Value> {
  readonly program: ExecutableProgram;
  readonly bindings: ReadonlyMap<ProgramSlot, ProgramBinding>;
  readonly valuesBySlot: ReadonlyMap<ProgramSlot, Value>;
  readonly newlyComputed: readonly Value[];
}

interface FormationFrame<Value extends FormationValue<Value>> {
  readonly value: Value;
  readonly producer: FormationValue<Value>["producer"];
  readonly materialization: Materialization | undefined;
  nextInput: number;
}

function formationFrame<Value extends FormationValue<Value>>(
  value: Value,
  materialization: Materialization | undefined,
): FormationFrame<Value> {
  return {
    value,
    producer: value.storageValue !== value || materialization?.kind === "resident" ? null : value.producer,
    materialization,
    nextInput: 0,
  };
}

function sameProvenance(a: ProgramProvenance, b: ProgramProvenance): boolean {
  return a.operation === b.operation && a.source === b.source;
}

/** A declaration fixes operation order and specialization, never live arguments. */
export interface ForwardVariant extends RetainedProgram {
  readonly declaration: symbol;
  readonly recording: boolean;
  readonly slots: readonly ProgramSlot[];
  readonly terminal: NumericalOperationDefinition;
}

/** One occurrence, with exactly one semantic dependency per live role. */
export class ProgramCallRecord extends OperationRecord {
  constructor(readonly variant: ForwardVariant, inputs: readonly TensorValue[]) {
    super(variant.terminal, inputs, undefined, variant.program.computations.at(-1)!.matrixFlags);
    Object.freeze(this);
  }

  bind(allocations: readonly ResidentAllocation[], result: TensorValue): FormedProgram<TensorValue> {
    const { program, slots } = this.variant;
    const bindings = new Map(slots.map((slot, role) => [slot, { resident: allocations[role]! }]));
    const valuesBySlot = new Map(slots.map((slot, role) => [slot, this.inputs[role]!]));
    valuesBySlot.set(program.result, result);
    return { program, bindings, valuesBySlot, newlyComputed: [result] };
  }
}

export function captureForwardVariant(entries: ForwardVariant[], declaration: symbol, recording: boolean,
  inputs: readonly TensorValue[], terminal: NumericalOperationDefinition, formed: FormedProgram<TensorValue>): void {
  const { program, bindings, valuesBySlot } = formed;
  if (bindings.size !== inputs.length || program.computations.length === 0) return;
  const roles = new Map<TensorValue, ProgramSlot>();
  for (const [slot, binding] of bindings) {
    if (binding.resident === undefined) return;
    roles.set(valuesBySlot.get(slot)!, slot);
  }
  const slots: ProgramSlot[] = [];
  for (const input of inputs) {
    const slot = roles.get(input);
    if (slot === undefined) return;
    slots.push(slot);
  }
  // Include declaration, mode, terminal, vector and retained-program fields.
  const bytes = programDefinitionBytes(program) + 8 * (6 + slots.length);
  retainProgram(entries, Object.freeze({ declaration, recording, slots: Object.freeze(slots), program, terminal, bytes }));
}

export function matchForwardVariant(entries: ForwardVariant[], declaration: symbol, recording: boolean,
  inputs: readonly TensorValue[]): ForwardVariant | undefined {
  for (let i = entries.length - 1; i >= 0; --i) {
    const entry = entries[i]!;
    if (entry.declaration !== declaration || recording !== entry.recording || inputs.length !== entry.slots.length
      || !inputs.every((value, role) => sameMetadata(value, entry.program.values[entry.slots[role]!]!))) continue;
    if (i !== entries.length - 1) {
      entries.splice(i, 1);
      entries.push(entry);
    }
    return entry;
  }
}

function sameMetadata<Value>(value: FormationValue<Value>, expected: ProgramValue): boolean {
  return value.dtype === expected.dtype && value.device === expected.device && value.layout === expected.layout
    && equalTensorShapes(value.shape, expected.shape) && sameProvenance(value.provenance, expected.provenance);
}

function sameProducer<Value>(producer: NonNullable<FormationValue<Value>["producer"]>, expected: LoweredComputation): boolean {
  return producer.definition.loweredKind === expected.kind
    && producer.inputs.length === expected.inputs.length
    && sameProvenance(producer.provenance, expected.provenance)
    && producer.alphaBits === expected.alphaBits && producer.matrixFlags === expected.matrixFlags
    && producer.selectionAxis === expected.selectionAxis
    && producer.reduction?.axis === expected.reduction?.axis && producer.reduction?.keepDim === expected.reduction?.keepDim
    && producer.comparisonScalar?.[0] === expected.comparisonScalar?.[0]
    && producer.comparisonScalar?.[1] === expected.comparisonScalar?.[1];
}

function linkSlot<Value>(slots: Value[], slot: number, value: Value): boolean {
  if (slots[slot] !== undefined) return slots[slot] === value;
  slots[slot] = value;
  return true;
}

/**
 * Walk from the demanded result towards the leaves. Both directions of the
 * correspondence matter: repeated inputs must stay shared and distinct
 * inputs must not collapse into one slot. Only local associations survive a hit.
 */
function rebind<Value extends FormationValue<Value>>(
  program: ExecutableProgram,
  root: Value,
  materializations: { get(value: Value): Materialization | undefined },
): FormedProgram<Value> | undefined {
  const slots = new Array<Value>(program.values.length);
  slots[program.result] = root;
  const seen = new Set<Value>();
  const inputs = new Array<ProgramBinding | undefined>(slots.length);
  let next = program.computations.length;
  for (let slot = slots.length - 1; slot >= 0; --slot) {
    const value = slots[slot];
    const expected = program.values[slot]!;
    if (value === undefined || seen.has(value) || !sameMetadata(value, expected)) return;
    seen.add(value);
    if (value.storageValue !== value) {
      if (expected.source !== "alias" || !linkSlot(slots, expected.storageSlot, value.storageValue)) return;
      continue;
    }
    const current = materializations.get(value);
    const producer = current?.kind === "resident" ? null : value.producer;
    if (producer === null) {
      if (expected.source !== "binding") return;
      if (current?.kind === "resident") inputs[slot] = { resident: current.allocation };
      else if (current?.kind === "host") inputs[slot] = { hostData: current };
      continue;
    }
    const computation = program.computations[--next];
    if (expected.source !== "computed" || computation?.output !== slot || !sameProducer(producer, computation)) return;
    for (let i = 0; i < computation.inputs.length; i++) {
      if (!linkSlot(slots, computation.inputs[i]!, producer.inputs[i]!)) return;
    }
  }
  // Restore postorder for uploads, diagnostics and dependency release.
  const bindings = new Map<ProgramSlot, ProgramBinding>();
  const valuesBySlot = new Map<ProgramSlot, Value>();
  const newlyComputed: Value[] = [];
  for (let slot = 0; slot < slots.length; slot++) {
    const value = slots[slot]!;
    valuesBySlot.set(slot, value);
    const input = inputs[slot];
    if (input !== undefined) bindings.set(slot, input);
    if (program.values[slot]!.source === "computed") newlyComputed.push(value);
  }
  return { program, bindings, valuesBySlot, newlyComputed };
}

/**
 * Form one selected dependency closure without mutating semantic state.
 * Inputs must be an admitted DAG, stable for this synchronous call. Resident
 * values cut traversal. A frame advances each input once; completed slots
 * deduplicate shared ancestry while preserving input-order postorder.
 * A managed lookup also checks a bounded set of immutable candidates and
 * updates recency. A miss then walks the current values and edges once.
 */
export function formExecutableProgram<Value extends FormationValue<Value>>(
  root: Value,
  materializations: { get(value: Value): Materialization | undefined },
  cache?: RetainedProgram[],
  additionalRoots?: readonly Value[],
): FormedProgram<Value> {
  const candidate = additionalRoots === undefined && cache !== undefined && root.device === "webgpu" && root.storageValue === root
    && root.producer !== null && materializations.get(root)?.kind !== "resident";
  if (candidate) {
    for (let i = cache.length - 1; i >= 0; i--) {
      const entry = cache[i]!;
      if (entry.program.computations.at(-1)!.kind !== root.producer!.definition.loweredKind) continue;
      const hit = rebind(entry.program, root, materializations);
      if (hit === undefined) continue;
      if (i !== cache.length - 1) cache.push(cache.splice(i, 1)[0]!);
      return hit;
    }
  }
  const slots = new Map<Value, ProgramSlot>();
  const values: ProgramValue[] = [];
  const computations: LoweredComputation[] = [];
  const bindings = new Map<ProgramSlot, ProgramBinding>();
  const valuesBySlot = new Map<ProgramSlot, Value>();
  const newlyComputed: Value[] = [];
  const frames: FormationFrame<Value>[] = [];
  if (additionalRoots !== undefined) {
    for (let i = additionalRoots.length - 1; i >= 0; i--) {
      const value = additionalRoots[i]!;
      frames.push(formationFrame(value, materializations.get(value)));
    }
  }
  frames.push(formationFrame(root, materializations.get(root)));

  while (frames.length !== 0) {
    const frame = frames[frames.length - 1]!;
    const { value, producer, materialization } = frame;
    if (value.storageValue !== value && !slots.has(value.storageValue)) {
      frames.push(formationFrame(value.storageValue, materializations.get(value.storageValue)));
      continue;
    }
    if (producer !== null && frame.nextInput < producer.inputs.length) {
      const input = producer.inputs[frame.nextInput++]!;
      if (!slots.has(input)) {
        frames.push(formationFrame(input, materializations.get(input)));
      }
      continue;
    }

    // Every input has completed before its consumer receives a slot.
    const slot = values.length;
    const storageSlot = value.storageValue === value ? slot : slots.get(value.storageValue)!;
    slots.set(value, slot);
    valuesBySlot.set(slot, value);
    values.push({
      slot,
      storageSlot,
      dtype: value.dtype,
      device: value.device,
      layout: value.layout,
      shape: value.shape,
      source: storageSlot !== slot ? "alias" : producer === null ? "binding" : "computed",
      provenance: value.provenance,
    });
    if (storageSlot !== slot) {
      // Aliases retain their own metadata without owning another payload binding.
    } else if (materialization?.kind === "host") {
      bindings.set(slot, { hostData: materialization });
    } else if (materialization?.kind === "resident") {
      bindings.set(slot, { resident: materialization.allocation });
    }
    if (producer !== null) {
      computations.push({
        kind: producer.definition.loweredKind,
        ...(producer.alphaBits === undefined ? {} : { alphaBits: producer.alphaBits }),
        ...(producer.matrixFlags === undefined ? {} : { matrixFlags: producer.matrixFlags }),
        ...(producer.reduction === undefined ? {} : { reduction: producer.reduction }),
        ...(producer.selectionAxis === undefined ? {} : { selectionAxis: producer.selectionAxis }),
        ...(producer.comparisonScalar === undefined ? {} : { comparisonScalar: producer.comparisonScalar }),
        inputs: producer.inputs.map((input) => slots.get(input)!),
        output: slot,
        provenance: producer.provenance,
      });
      newlyComputed.push(value);
    }
    frames.pop();
  }

  const program = new ExecutableProgram(values, computations, slots.get(root)!);
  if (candidate) retainProgram(cache, { program, bytes: programDefinitionBytes(program) });
  return {
    program,
    bindings,
    valuesBySlot,
    newlyComputed,
  };
}
