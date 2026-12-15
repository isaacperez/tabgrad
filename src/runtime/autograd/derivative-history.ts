import { capturePrototypeDispatch } from "../../shared/object-shape.js";
import { WriterOutcome, captureWriterOutcomes, retainWriterOutcomes, releaseWriterOutcomes } from "../writer-outcome.js";
import { TabgradError, throwCleanupFailures } from "../../shared/errors.js";
import type { BroadcastGeometry, ReceivingGeometry } from "../../execution/broadcast-geometry.js";
import { requireDerivativeResources, type DerivativeResources } from "./derivative-resources.js";
import type { TensorDType } from "../../shared/tensor-dtype.js";

/** A canonical operation supplies its saved-operand selection and local VJP. */
export type ReceivingRule = "standard" | "pytorch";

export interface DerivativeRecipe {
  readonly resources: DerivativeResources;
  readonly consumesHistory?: boolean;
  readonly pointwise?: Readonly<{ geometry: BroadcastGeometry; receivers: readonly ReceivingGeometry[];
    aliasesIncoming: boolean; receivingRule: ReceivingRule }>;
  savedOperands(position: number): readonly number[];
  apply<Value, Gradient>(
    incoming: Gradient, saved: readonly Value[], shape: readonly number[],
    operations: DerivativeOperations<Value, Gradient>, position: number,
  ): Gradient;
}

/** History edges retain derivative identities, never the forward producer graph. */
export class DerivativeNode<Value> {
  references = 1;
  consumed = false;
  leafOwner: object | undefined;
  /** Allocated only for a promoted leaf still reachable from earlier graphs. */
  declare formerAccumulator: { moved: boolean } | undefined;
  constructor(
    readonly shape: readonly number[],
    readonly recipe: DerivativeRecipe | null,
    public inputs: readonly (DerivativeNode<Value> | null)[],
    public saved: readonly (readonly Value[])[],
    readonly outcomes: readonly WriterOutcome[] = [],
    readonly sequence: number = 0,
    readonly dtype: TensorDType = "float32",
  ) {}
}

/** Highest construction priority among ready nodes, never among blocked ancestors. */
class ReadyDerivativeNodes<Value> {
  readonly #heap: DerivativeNode<Value>[] = [];

  push(node: DerivativeNode<Value>): void {
    let index = this.#heap.length;
    this.#heap.push(node);
    while (index > 0) {
      const parent = (index - 1) >>> 1;
      if (derivativePriority(this.#heap[parent]!) >= derivativePriority(node)) break;
      this.#heap[index] = this.#heap[parent]!;
      index = parent;
    }
    this.#heap[index] = node;
  }

  pop(): DerivativeNode<Value> | undefined {
    const first = this.#heap[0];
    const last = this.#heap.pop();
    if (this.#heap.length !== 0) {
      let index = 0;
      while (index * 2 + 1 < this.#heap.length) {
        let child = index * 2 + 1;
        if (child + 1 < this.#heap.length && derivativePriority(this.#heap[child + 1]!) > derivativePriority(this.#heap[child]!)) child += 1;
        if (derivativePriority(last!) >= derivativePriority(this.#heap[child]!)) break;
        this.#heap[index] = this.#heap[child]!;
        index = child;
      }
      this.#heap[index] = last!;
    }
    return first;
  }
}

/** Native CPU leaf accumulators outrank ready recipes once all contributions arrive. */
function derivativePriority<Value>(node: DerivativeNode<Value>): number {
  return node.recipe === null ? Number.MAX_SAFE_INTEGER : node.sequence;
}

/** Numerical and handle ownership stays with the runtime's ordinary admission path. */
export interface DerivativeOperations<Value, Gradient> {
  shape?(value: Gradient): readonly number[];
  receive?(value: Gradient, projection: ReceivingGeometry, rule: ReceivingRule): Gradient;
  normalize?(value: Gradient, dtype: TensorDType): Gradient;
  borrow(value: Value): Gradient;
  clone(value: Gradient, shape: readonly number[]): Gradient;
  rebase(value: Gradient, shape: readonly number[]): Gradient;
  add(left: Gradient, right: Gradient): Gradient;
  mul(left: Gradient, right: Gradient): Gradient;
  selectMask?(mask: Gradient, incoming: Gradient, whenTrue: boolean): Gradient;
  indexSelectionGradient?(incoming: Gradient, indices: Gradient, shape: readonly number[], axis: number): Gradient;
  matmul(left: Gradient, right: Gradient, transpose: "left" | "right"): Gradient;
  view(value: Gradient, shape: readonly number[]): Gradient;
  pass?(value: Gradient, shape: readonly number[]): Gradient;
  inherit?(value: Gradient, source: Gradient): void;
  expand(value: Gradient, shape: readonly number[]): Gradient;
  zeros(shape: readonly number[]): Gradient;
  close(value: Gradient): void;
}

interface TraversalFrame<Value> {
  readonly node: DerivativeNode<Value>;
  nextInput: number;
}

export interface DerivativePlan<Value> {
  readonly order: readonly DerivativeNode<Value>[];
  readonly needed: ReadonlySet<DerivativeNode<Value>>;
  readonly requested: readonly DerivativeNode<Value>[];
  readonly outcomes: readonly (readonly WriterOutcome[])[];
}

function releaseTemporary<Value, Gradient>(
  gradient: Gradient, owned: Set<Gradient>, operations: DerivativeOperations<Value, Gradient>,
): void {
  if (owned.delete(gradient)) operations.close(gradient);
}

/** Attempt independent handle retirement without losing an earlier failure. */
function releaseGradients<Value, Gradient>(
  gradients: Iterable<Gradient>, operations: DerivativeOperations<Value, Gradient>,
  failures: unknown[] | undefined,
): unknown[] | undefined {
  for (const gradient of gradients) {
    try { operations.close(gradient); }
    catch (error) { (failures ??= []).push(error); }
  }
  return failures;
}

/** Own dynamic recipes and logical saved pins independently of payload storage. */
export class DerivativeHistory<Value> {
  readonly #nodes = new Set<DerivativeNode<Value>>();
  #savedValues = 0;
  #references = 0;
  #sequence = 0;
  get references(): number { return this.#references; }
  get leafOwners(): number { return [...this.#nodes].filter(node => node.leafOwner !== undefined).length; }

  constructor(
    private readonly retainValue: (value: Value) => void,
    private readonly releaseValue: (value: Value) => void,
    private readonly validateValue: (value: Value) => void = () => {},
    private readonly valueOutcomes: (value: Value) => readonly WriterOutcome[] = () => [],
    private readonly retainLeafOwner: (owner: object) => void = () => {},
    private readonly releaseLeafOwner: (owner: object) => void = () => {},
  ) {}

  leaf(shape: readonly number[], owner?: object, dtype: TensorDType = "float32"): DerivativeNode<Value> {
    const node = this.#create(shape, null, [], [], [], dtype);
    if (owner !== undefined) {
      node.leafOwner = owner;
      node.references = 0;
      this.#references -= 1;
      this.#nodes.delete(node);
    }
    return node;
  }

  /** A former leaf can itself depend on this node. Keep the error state without a cycle. */
  moveLeaf(node: DerivativeNode<Value>): DerivativeNode<Value>["formerAccumulator"] {
    const owner = node.leafOwner;
    if (owner === undefined || node.references === 0) return undefined;
    node.leafOwner = undefined;
    node.formerAccumulator = { moved: true };
    this.releaseLeafOwner(owner);
    return node.formerAccumulator;
  }

  record(
    shape: readonly number[], recipe: DerivativeRecipe,
    inputs: readonly (DerivativeNode<Value> | null)[], values: readonly Value[],
    outcomes: readonly WriterOutcome[] = [],
    dtype: TensorDType = "float32",
  ): DerivativeNode<Value> {
    requireDerivativeResources(recipe, inputs.length);
    // Admission decides advertised tracking. An active operation on a tracked
    // no-grad view has a real recipe even when all its input edges are absent.
    const saved = inputs.map((input, position) => {
      const operands = input === null ? [] : recipe.savedOperands(position);
      return operands.map((operand) => values[operand]!);
    });
    for (const input of inputs) if (input !== null) {
      if (input.references === 0) {
        this.#nodes.add(input);
        if (input.leafOwner !== undefined) this.retainLeafOwner(input.leafOwner);
      }
      input.references += 1;
      this.#references += 1;
    }
    for (const operands of saved) {
      for (const value of operands) {
        this.retainValue(value);
        this.#savedValues += 1;
      }
    }
    return this.#create(shape, recipe, inputs, saved.some((operands) => operands.length !== 0) ? saved : [],
      captureWriterOutcomes([outcomes, ...values.map(this.valueOutcomes)]), dtype);
  }

  #create(
    shape: readonly number[], recipe: DerivativeRecipe | null,
    inputs: readonly (DerivativeNode<Value> | null)[], saved: readonly (readonly Value[])[],
    outcomes: readonly WriterOutcome[] = [],
    dtype: TensorDType = "float32",
  ): DerivativeNode<Value> {
    const node = new DerivativeNode(shape, recipe, inputs, saved, outcomes, this.#sequence++, dtype);
    retainWriterOutcomes(outcomes);
    this.#nodes.add(node);
    this.#references += 1;
    return node;
  }

  release(node: DerivativeNode<Value>): void {
    const pending = [node];
    let failures: unknown[] | undefined;
    while (pending.length !== 0) {
      const current = pending.pop()!;
      current.references -= 1;
      this.#references -= 1;
      if (current.references !== 0) continue;
      this.#nodes.delete(current);
      releaseWriterOutcomes(current.outcomes);
      try { this.#releaseSaved(current); }
      catch (error) { (failures ??= []).push(error); }
      for (const input of current.inputs) if (input !== null) pending.push(input);
      current.inputs = [];
      if (current.leafOwner !== undefined) {
        try { this.releaseLeafOwner(current.leafOwner); }
        catch (error) { (failures ??= []).push(error); }
      }
    }
    throwCleanupFailures(failures, "Derivative history cleanup failed.");
  }

  #releaseSaved(node: DerivativeNode<Value>): void {
    const saved = node.saved;
    node.saved = [];
    let failures: unknown[] | undefined;
    for (const operands of saved) {
      for (const value of operands) {
        this.#savedValues -= 1;
        try { this.releaseValue(value); }
        catch (error) { (failures ??= []).push(error); }
      }
    }
    throwCleanupFailures(failures, "Saved derivative value cleanup failed.");
  }

  /** Validate connectivity and select ancestry without executing or checking saved state. */
  plan(output: DerivativeNode<Value>, requested: readonly DerivativeNode<Value>[], allowUnused = false): DerivativePlan<Value> {
    const targets = new Set(requested);
    const visited = new Set<DerivativeNode<Value>>();
    const needed = new Set<DerivativeNode<Value>>();
    const order: DerivativeNode<Value>[] = [];
    const frames: TraversalFrame<Value>[] = [{ node: output, nextInput: 0 }];
    while (frames.length !== 0) {
      const frame = frames[frames.length - 1]!;
      if (frame.nextInput < frame.node.inputs.length) {
        const input = frame.node.inputs[frame.nextInput++]!;
        if (input !== null && !visited.has(input)) frames.push({ node: input, nextInput: 0 });
        continue;
      }
      const node = frame.node;
      if (targets.has(node) || node.inputs.some((input) => input !== null && needed.has(input))) {
        needed.add(node);
        order.push(node);
      }
      visited.add(node);
      frames.pop();
    }
    if (!allowUnused && requested.some((node) => !visited.has(node))) {
      throw new TabgradError("UNUSED_INPUT", "A requested input was not used to compute the output.");
    }
    return { order, needed, requested: requested.filter(node => needed.has(node)), outcomes: order
      .filter((node) => node.inputs.some((input) => input !== null && needed.has(input)))
      .map((node) => node.outcomes) };
  }

  /** Each contribution is an ordinary untracked tensor; repeated requests own distinct handles. */
  execute<Gradient>(
    plan: DerivativePlan<Value>, seed: Gradient, operations: DerivativeOperations<Value, Gradient>,
    receive?: (node: DerivativeNode<Value>, incoming: Gradient, traversed: boolean) => void,
    executeSelectedRecipes = false,
    collectResults = true,
  ): Gradient[] {
    const gradients = new Map<DerivativeNode<Value>, Gradient>();
    const temporaries = new Set<Gradient>();
    const requested = new Set(collectResults ? plan.requested : []);
    const results: Gradient[] = [];
    const pending = new Map<DerivativeNode<Value>, number>();
    const ready = new ReadyDerivativeNodes<Value>();
    for (const node of plan.order) {
      for (const input of node.inputs) {
        if (input !== null && plan.needed.has(input)) pending.set(input, (pending.get(input) ?? 0) + 1);
      }
    }
    const output = plan.order[plan.order.length - 1]!;
    ready.push(output);
    let consumptionFailures: unknown[] | undefined;
    let failures: unknown[] | undefined;
    gradients.set(output, seed);
    try {
      let node: DerivativeNode<Value> | undefined;
      while ((node = ready.pop()) !== undefined) {
        const incoming = gradients.get(node)!;
        const traversed = node.inputs.some((input) => input !== null && (executeSelectedRecipes || plan.needed.has(input)));
        receive?.(node, incoming, traversed);
        if (traversed) {
          if (node.consumed) throw new TabgradError("CONSUMED_HISTORY", "Saved derivative values have already been consumed.");
          // Native checks every required save of this executing recipe, including
          // saves whose numerical input contribution is pruned by the selection.
          for (const operands of node.saved) for (const value of operands) this.validateValue(value);
        }
        for (let position = 0; position < node.inputs.length; position += 1) {
          const input = node.inputs[position]!;
          if (input === null || !plan.needed.has(input)) continue;
          let contribution = node.recipe!.apply(incoming, node.saved[position] ?? [], input.shape, operations, position);
          temporaries.add(contribution);
          operations.inherit?.(contribution, incoming);
          if (operations.normalize !== undefined && (node.dtype !== "float32" || input.dtype !== "float32")) {
            const normalized = operations.normalize(contribution, input.dtype);
            if (normalized !== contribution) {
              temporaries.add(normalized);
              releaseTemporary(contribution, temporaries, operations);
              contribution = normalized;
            }
          }
          const previous = gradients.get(input);
          if (previous !== undefined) {
            const combined = operations.add(previous, contribution);
            temporaries.add(combined);
            releaseTemporary(previous, temporaries, operations);
            releaseTemporary(contribution, temporaries, operations);
            contribution = combined;
          }
          gradients.set(input, contribution);
          const remaining = pending.get(input)! - 1;
          pending.set(input, remaining);
          if (remaining === 0) ready.push(input);
        }
        if (traversed && (node.saved.length !== 0 || node.recipe?.consumesHistory === true)) {
          node.consumed = true;
          try { this.#releaseSaved(node); }
          catch (error) { (consumptionFailures ??= []).push(error); }
        }
        if (!requested.has(node)) {
          gradients.delete(node);
          releaseTemporary(incoming, temporaries, operations);
        }
      }
      if (collectResults) for (const node of plan.requested) results.push(operations.pass?.(gradients.get(node)!, node.shape) ?? operations.view(gradients.get(node)!, node.shape));
    } catch (error) {
      failures = [error];
    }
    if (consumptionFailures !== undefined) failures = [...(failures ?? []), ...consumptionFailures];
    failures = releaseGradients(temporaries, operations, failures);
    if (failures !== undefined) failures = releaseGradients(results, operations, failures);
    throwCleanupFailures(failures, "Derivative construction or cleanup failed.");
    return results;
  }

  diagnostics(): { readonly liveDerivativeNodes: number; readonly liveSavedValues: number } {
    return { liveDerivativeNodes: this.#nodes.size, liveSavedValues: this.#savedValues };
  }
}

export const hasCanonicalHistoryDispatch = capturePrototypeDispatch(DerivativeHistory.prototype);
