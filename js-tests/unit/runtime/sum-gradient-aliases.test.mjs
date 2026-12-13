import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import { RuntimeFixtureServer } from "../../fixtures/runtime-fixture-server.mjs";
import { createTestRuntimeSession, getTestRuntimeOwnership, getTestTensorVersion, getTestTensorReachability, getTestRuntimeSemanticOwnership } from "../../../dist/testing.js";
import { completeRuntimeSession, prepareRuntimeSession } from "../../../dist/runtime/runtime.js";
import { ExecutionTicket } from "../../../dist/execution/execution-ticket.js";
import { WebAssemblyCpuBackend } from "../../../dist/backends/cpu/cpu-backend.js";

const fixtures = new RuntimeFixtureServer(fileURLToPath(new URL("../../../dist", import.meta.url)));
let distributionUrl;
before(async () => { distributionUrl = await fixtures.start(); });
after(async () => { await fixtures.close(); });

function assertRetired(session) {
  for (const [name, value] of Object.entries(getTestRuntimeOwnership(session))) assert.equal(value, 0, name);
  assert.equal(session.diagnostics().liveTensorValues, 0);
  assert.equal(session.diagnostics().liveAllocationBytes, 0);
}

function hasCause(error, cause) {
  return error === cause || (error?.cause !== undefined && hasCause(error.cause, cause))
    || (error instanceof AggregateError && error.errors.some(value => hasCause(value, cause)));
}

function sumGradient(session, seed, shape) {
  const input = session.tensor(new Float32Array(shape.reduce((n, size) => n * size, 1)), { shape, requiresGrad: true });
  const output = input.sum();
  try { return session.grad(output, [input], seed)[0]; }
  finally { output.close(); input.close(); }
}

for (const forceVariant of ["scalar", "simd128"]) {
  test(`SGD scalar fill owns mandatory failure after public handles close (${forceVariant})`, async () => {
    const cause = new Error("controlled scalar reset publication failure");
    let publications = 0;
    const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl), forceVariant,
      beforeCopyPublication() { publications += 1; throw cause; } });
    const seed = session.tensor([3], { shape: [] }), gradient = sumGradient(session, seed, [2]);
    const parameter = session.tensor([2, 3]), second = session.tensor([4, 5]);
    parameter.grad = gradient; second.grad = gradient;
    const optimizer = session.sgd([parameter, second]);
    assert.throws(() => optimizer.zeroGrad(false), error => error.code === "MUTATION_FAILED" && hasCause(error, cause));
    assert.equal(getTestTensorVersion(seed), 1, "the second reset observes the first synchronous writer failure");
    optimizer.close(); parameter.close(); second.close(); gradient.close(); seed.close();
    await assert.rejects(completeRuntimeSession(session), error => hasCause(error, cause));
    assert.equal(publications, 1);
    await session.close(); assertRetired(session);
  });
  for (const phase of ["before", "after"]) {
    test(`SGD alias reset preserves publication when cache cleanup fails ${phase} (${forceVariant})`, async (context) => {
      const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl), forceVariant });
      const seed = session.tensor([3], { shape: [] }), gradient = sumGradient(session, seed, [65]);
      const parameter = session.tensor(new Float32Array(65)); parameter.grad = gradient;
      const optimizer = session.sgd([parameter]);
      await gradient.toArray();
      const cause = new Error("controlled reset cache retirement failure");
      const release = WebAssemblyCpuBackend.prototype.release;
      let armed = true;
      const mock = context.mock.method(WebAssemblyCpuBackend.prototype, "release", function (...args) {
        if (armed) { armed = false; if (phase === "after") release.apply(this, args); throw cause; }
        return release.apply(this, args);
      });
      try {
        assert.throws(() => optimizer.zeroGrad(false), error => hasCause(error, cause));
        assert.equal(getTestTensorVersion(seed), 1);
      } finally { armed = false; mock.mock.restore(); }
      assert.deepEqual([...await seed.toArray()], [0]);
      assert.deepEqual([...await gradient.toArray()], Array(65).fill(0));
      optimizer.close(); gradient.close(); seed.close(); parameter.close();
      await session.close(); assertRetired(session);
    });
  }

  test(`SGD alias reset preserves pending-count admission (${forceVariant})`, async () => {
    const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl), forceVariant,
      updateLimits: { pendingCopies: 0 } });
    const seed = session.tensor([3], { shape: [] }), gradient = sumGradient(session, seed, [2]);
    const parameter = session.tensor([2, 3]); parameter.grad = gradient;
    const optimizer = session.sgd([parameter]);
    try {
      assert.throws(() => optimizer.zeroGrad(false), { code: "RESOURCE_EXHAUSTED" });
      assert.equal(getTestTensorVersion(seed), 0);
      assert.deepEqual([...await gradient.toArray()], [3, 3]);
    } finally { optimizer.close(); parameter.close(); gradient.close(); seed.close(); await session.close(); }
    assertRetired(session);
  });

  for (const physicalShape of [[], [1, 1]]) for (const length of [0, 65]) {
    test(`SGD reset preserves empty payload and positive zero (${forceVariant}, ${physicalShape}, ${length})`, async () => {
      const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl), forceVariant });
      try {
        for (const word of [0x80000000, 0x7fc12345]) {
          const parameter = session.tensor(new Float32Array(length), { requiresGrad: true });
          const seed = session.tensor(new Float32Array(new Uint32Array([word]).buffer), { shape: physicalShape });
          const sum = parameter.sum(), loss = sum.view(physicalShape), [gradient] = session.grad(loss, [parameter], seed);
          const stored = new Uint32Array((await seed.toArray()).buffer)[0];
          parameter.grad = gradient;
          const optimizer = session.sgd([parameter]);
          optimizer.zeroGrad(false);
          assert.equal(getTestTensorVersion(seed), 1);
          assert.equal(new Uint32Array((await seed.toArray()).buffer)[0], length === 0 ? stored : 0);
          assert.ok(new Uint32Array((await gradient.toArray()).buffer).every(value => value === 0));
          optimizer.close();
          for (const value of [parameter, seed, sum, loss, gradient]) value.close();
        }
      } finally { await session.close(); }
      assertRetired(session);
    });
  }
  for (const shape of [[], [1], [0], [2, 0], [2], [65]]) {
    test(`numeric SGD reset fills shared sum aliases (${forceVariant}, ${shape})`, async () => {
      const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl), forceVariant });
      try {
        const count = shape.reduce((n, size) => n * size, 1);
        const parameter = session.tensor(new Float32Array(count), { shape, requiresGrad: true });
        const seed = session.tensor([3], { shape: [] }), gradient = sumGradient(session, seed, shape);
        const captured = gradient.mul(gradient);
        await gradient.toArray(); // Reset must invalidate an already materialized expansion.
        parameter.grad = gradient;
        const optimizer = session.sgd([parameter], { lr: .1 });
        optimizer.zeroGrad(false);
        const exposed = parameter.grad;
        assert.equal(getTestTensorVersion(exposed), 1);
        assert.equal(getTestTensorVersion(seed), 1);
        assert.deepEqual([...await captured.toArray()], Array(count).fill(9));
        assert.deepEqual([...await gradient.toArray()], Array(count).fill(0));
        assert.deepEqual([...await seed.toArray()], [count === 0 ? 3 : 0]);
        const independent = session.tensor(new Float32Array(count), { shape });
        if (count > 1) assert.throws(() => gradient.copy_(independent), { code: "OVERLAPPING_COPY" });
        optimizer.close();
        for (const value of [parameter, seed, gradient, captured, exposed, independent]) value.close();
        await completeRuntimeSession(session); assertRetired(session);
      } finally { await session.close(); }
    });
  }
  for (const shape of [[], [1], [1, 1], [0], [0, 2], [1, 0, 2], [2], [65]]) {
    test(`sum aliases preserve immutable captures and shared versions (${forceVariant}, ${shape})`, async () => {
      const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl), forceVariant });
      try {
        const seed = session.tensor([3], { shape: [] }), gradient = sumGradient(session, seed, shape);
        const count = shape.reduce((n, size) => n * size, 1);
        const captured = gradient.mul(gradient), next = session.tensor([4], { shape: [] });
        session.noGrad(() => seed.copy_(next));
        assert.equal(getTestTensorVersion(gradient), 1);
        assert.deepEqual([...await captured.toArray()], Array(count).fill(9));
        assert.deepEqual([...await gradient.toArray()], Array(count).fill(4));
        const replacement = session.tensor(new Float32Array(count).fill(5), { shape });
        if (count > 1) assert.throws(() => gradient.copy_(replacement), { code: "OVERLAPPING_COPY" });
        else {
          gradient.copy_(replacement);
          assert.equal(getTestTensorVersion(seed), 2);
          assert.deepEqual([...await seed.toArray()], [count === 0 ? 4 : 5]);
        }
        session.noGrad(() => gradient.copy_(gradient));
        assert.equal(getTestTensorVersion(seed), count > 1 ? 2 : 3);
        for (const value of [gradient, captured, seed, next, replacement]) value.close();
        await completeRuntimeSession(session);
        assertRetired(session);
      } finally { await session.close(); }
    });
  }

  for (const holderKind of ["view", "association", "empty"]) {
    test(`sum expansion remains owned only by live projections (${forceVariant}, ${holderKind})`, async () => {
      const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl), forceVariant });
      try {
        const seed = session.tensor([3], { shape: [] }), gradient = sumGradient(session, seed, [65]);
        await gradient.toArray();
        const firstKernels = session.diagnostics().kernelCalls;
        await gradient.toArray();
        assert.equal(session.diagnostics().kernelCalls, firstKernels, "a repeated observation reuses its expansion");
        let holder;
        if (holderKind === "view") holder = gradient.view([1, 65]);
        else if (holderKind === "association") { holder = session.tensor(new Float32Array(65)); holder.grad = gradient; }
        else {
          holder = sumGradient(session, seed, [0, 2]);
          const larger = sumGradient(session, seed, [257]);
          await larger.toArray(); larger.close();
        }
        gradient.close();
        assert.equal(session.diagnostics().liveAllocationBytes, holderKind === "empty" ? 1032 : 264);
        if (holderKind === "association") holder.grad = null;
        holder.close();
        assert.equal(session.diagnostics().liveTensorValues, 1);
        assert.equal(session.diagnostics().liveAllocationBytes, 4);
        assert.deepEqual([...await seed.toArray()], [3]);
        seed.close(); await completeRuntimeSession(session); assertRetired(session);
      } finally { await session.close(); }
    });
  }

  for (const phase of ["replacement", "write", "retirement"]) for (const effect of ["before", "after"]) {
    test(`sum cache ${phase} preserves failures ${effect} physical cleanup (${forceVariant})`, async (context) => {
      const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl), forceVariant });
      const owned = [], own = value => { owned.push(value); return value; };
      const seed = own(session.tensor([3], { shape: [] })), gradient = own(sumGradient(session, seed, [2]));
      const larger = own(sumGradient(session, seed, [65]));
      await gradient.toArray();
      const cause = new Error("controlled projection cache retirement failure");
      const release = WebAssemblyCpuBackend.prototype.release;
      let armed = true;
      const mock = context.mock.method(WebAssemblyCpuBackend.prototype, "release", function (...args) {
        if (armed) { armed = false; if (effect === "after") release.apply(this, args); throw cause; }
        return release.apply(this, args);
      });
      try {
        if (phase === "replacement") {
          const captured = own(larger.add(larger)); // Capturing must not evict or call the backend.
          await assert.rejects(captured.toArray(), error => hasCause(error, cause));
        } else if (phase === "write") {
          const next = own(session.tensor([4], { shape: [] }));
          assert.throws(() => seed.copy_(next), error => hasCause(error, cause));
          assert.equal(getTestTensorVersion(seed), 1, "a committed write cannot be rolled back by cache cleanup");
        } else {
          larger.close();
          assert.throws(() => gradient.close(), error => hasCause(error, cause));
          gradient.close();
        }
      } finally { armed = false; mock.mock.restore(); }
      assert.deepEqual([...await seed.toArray()], [phase === "write" ? 4 : 3]);
      for (const value of owned.reverse()) value.close();
      await session.close(); assertRetired(session);
    });
  }

  test(`an old sum capture does not retain the latest replacement graph (${forceVariant})`, async () => {
    const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl), forceVariant });
    try {
      const seed = session.tensor([3], { shape: [] }), gradient = sumGradient(session, seed, [65]);
      const captured = gradient.add(gradient);
      let source = session.tensor([4], { shape: [] });
      for (let depth = 0; depth < 32; depth++) {
        const next = source.add(source); source.close(); source = next;
      }
      seed.copy_(source); source.close(); gradient.close(); seed.close();
      const reachable = getTestTensorReachability(captured);
      assert.ok(reachable.values <= 4, JSON.stringify(reachable));
      assert.deepEqual([...await captured.toArray()], Array(65).fill(6));
      captured.close(); await completeRuntimeSession(session); assertRetired(session);
    } finally { await session.close(); }
  });
}

function ownerCount(session) {
  const semantic = getTestRuntimeSemanticOwnership(session), numerical = getTestRuntimeOwnership(session);
  return semantic.identityReferences + numerical.valueReferences + numerical.derivativeReferences
    + numerical.controlReferences + session.diagnostics().liveRequestLeases + numerical.undeliveredEffects
    + semantic.optimizerRegistrations + semantic.optimizerCaptureScopes;
}

test("reentrant independent writes and assignments cannot spend the derivative reservation", async context => {
  let rejection, copyRejection;
  const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl),
    forceVariant: "scalar", updateLimits: { owners: 256 },
    beforeCopyPublication() {
      try { other.grad = value; } catch (error) { rejection = error; }
    } });
  const x = session.tensor([1], { shape: [], requiresGrad: true });
  const value = session.tensor([5], { shape: [] });
  const other = session.tensor([0], { shape: [], requiresGrad: true });
  const destination = session.tensor([0], { shape: [] });
  try {
    const loss = x.mul(value);
    await prepareRuntimeSession(session);
    context.mock.method(console, "warn", () => {});
    const padding = session.sgd(Array(256 - ownerCount(session) - 120 - 1).fill(x));
    const noGrad = session.noGrad.bind(session);
    context.mock.method(session, "noGrad", callback => {
      try { destination.copy_(value); } catch (error) { copyRejection = error; }
      return noGrad(callback);
    }, { times: 1 });
    loss.backward();
    assert.equal(copyRejection?.code, "RESOURCE_EXHAUSTED");
    assert.equal(getTestTensorVersion(destination), 0);
    assert.equal(rejection?.code, "RESOURCE_EXHAUSTED");
    assert.equal(other.grad, null);
    other.grad = value;
    assert.equal(other.grad, value);
    await completeRuntimeSession(session);
    assert.deepEqual([...await x.grad.toArray()], [5]);
    padding.close();
  } finally { await session.close(); }
  assertRetired(session);
});

test("cold materialization protects publication after construction returns", async context => {
  const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl),
    forceVariant: "scalar", updateLimits: { owners: 256 } });
  const failure = new Error("cold execution failed");
  let atExecution;
  context.mock.method(WebAssemblyCpuBackend.prototype, "execute", () => {
    atExecution = ownerCount(session);
    throw failure;
  });
  try {
    const seeds = [2, 3].map(n => session.tensor([n], { shape: [] }));
    const [left, right] = seeds.map(seed => sumGradient(session, seed, [2]));
    const x = session.tensor([1], { shape: [], requiresGrad: true });
    const sum = left.add(right), factor = sum.sum(), loss = x.mul(factor);
    sum.close(); factor.close();
    loss.backward();
    assert.equal(atExecution, undefined);
    context.mock.method(console, "warn", () => {});
    // Both pins could fit if the last owner were unprotected.
    const padding = session.sgd(Array(256 - ownerCount(session) - 3).fill(x));
    await assert.rejects(completeRuntimeSession(session), error => hasCause(error, failure));
    await completeRuntimeSession(session);
    assert.equal(atExecution, 255);
    padding.close();
    // Keep every counted exposure alive across suspended preparation.
    for (const handle of [left, right, ...seeds, loss, x]) handle.close();
  } finally { await session.close(); }
  assertRetired(session);
});

for (const functional of [false, true]) {
  for (const spare of [0, 1, 2]) {
    test(`projection pins use only spare derivative capacity (functional=${functional}, spare=${spare})`, async context => {
      const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl),
        forceVariant: "scalar", updateLimits: { owners: 256 } });
      try {
        await prepareRuntimeSession(session);
        const seeds = [2, 3].map(n => session.tensor([n], { shape: [] }));
        const [left, right] = seeds.map(seed => sumGradient(session, seed, [2]));
        const sum = left.add(right), factor = sum.sum();
        const x = session.tensor([1], { shape: [], requiresGrad: true });
        const receiver = functional ? x.mul(x) : x;
        const loss = receiver.mul(factor);
        sum.close(); factor.close();
        if (functional) {
          // Retain the intermediate without consuming the recipe.
          assert.throws(() => loss.backward(undefined, { inputs: [receiver, seeds[0]] }), { code: "GRADIENT_NOT_TRACKED" });
        }
        const demand = functional ? 148 : 120;
        const occurrences = 256 - ownerCount(session) - demand - spare - 1;
        context.mock.method(console, "warn", () => {});
        const padding = session.sgd(Array(occurrences).fill(x));
        if (functional) {
          const [result] = session.grad(loss, [x]);
          assert.deepEqual([...await result.toArray()], [20]);
          result.close();
        } else loss.backward();
        await completeRuntimeSession(session);
        padding.close();
        const gradient = receiver.grad;
        assert.deepEqual([...await gradient.toArray()], [10]);
        gradient.close(); loss.close(); receiver.close();
        if (functional) x.close();
        // Only the two live scalar families and admitted dense expansions remain.
        assert.equal(getTestRuntimeOwnership(session).backingBytes, 8 + spare * 8);
        assert.deepEqual([...await left.toArray()], [2, 2]);
        assert.deepEqual([...await right.toArray()], [3, 3]);
      } finally { await session.close(); }
      assertRetired(session);
    });
  }
}

for (const length of [0, 65]) {
  test(`a later capture remains valid when the optional expansion pin is denied (${length})`, async (context) => {
    const fillers = [];
    let fill = false, begin, finish;
    const started = new Promise(resolve => { begin = resolve; });
    const gate = new Promise(resolve => { finish = resolve; });
    const session = createTestRuntimeSession({
      manifestUrl: new URL("manifest.json", distributionUrl), forceVariant: "scalar",
      updateLimits: { owners: 512 },
      onProgramFormed() {
        if (!fill) return;
        while (ownerCount(session) + 2 <= 512) fillers.push(session.tensor([]));
        if (ownerCount(session) === 511) fillers.at(-1).grad = fillers[0];
        assert.equal(ownerCount(session), 512, "ordinary owner budget denies the optional pin");
      },
    });
    const execute = WebAssemblyCpuBackend.prototype.execute;
    let first = true;
    const mock = context.mock.method(WebAssemblyCpuBackend.prototype, "execute", function (...args) {
      if (!first) return execute.apply(this, args);
      first = false; begin();
      return new ExecutionTicket(gate.then(() => execute.apply(this, args)), gate);
    });
    const owned = [];
    try {
      const seed = session.tensor([3], { shape: [] }), gradient = sumGradient(session, seed, [length]);
      const factor = session.tensor(new Float32Array(length).fill(2)), early = gradient.mul(factor);
      owned.push(seed, gradient, factor, early);
      fill = true;
      const pending = early.toArray();
      await started;
      fill = false;
      for (const filler of fillers) filler.close();
      const late = gradient.mul(factor); owned.push(late);
      finish();
      assert.deepEqual([...await pending], Array(length).fill(6));
      assert.deepEqual([...await late.toArray()], Array(length).fill(6));
      gradient.close();
      const recreated = sumGradient(session, seed, [length]); owned.push(recreated);
      assert.deepEqual([...await recreated.toArray()], Array(length).fill(3));
    } finally {
      fill = false; finish(); mock.mock.restore();
      for (const filler of fillers) filler.close();
      for (const value of owned.reverse()) value.close();
      await session.close();
    }
    assertRetired(session);
  });
}

test("closed scalar projection metadata is collected while its session stays alive", async () => {
  const child = fileURLToPath(new URL("../../fixtures/sum-gradient-collection-child.mjs", import.meta.url));
  const { stdout } = await promisify(execFile)(process.execPath, ["--expose-gc", child], { timeout: 30_000 });
  assert.deepEqual(JSON.parse(stdout), [0, 65].flatMap(length => [1, 16].map(occurrences => ({ length, occurrences, remaining: 0 }))));
});

test("a retired projection cannot give a new identity its pending scratch origin", async (context) => {
  let begin, finish;
  const started = new Promise(resolve => { begin = resolve; });
  const gate = new Promise(resolve => { finish = resolve; });
  const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl), forceVariant: "scalar" });
  const execute = WebAssemblyCpuBackend.prototype.execute;
  let first = true;
  const mock = context.mock.method(WebAssemblyCpuBackend.prototype, "execute", function (...args) {
    if (!first) return execute.apply(this, args);
    first = false; begin();
    return new ExecutionTicket(gate.then(() => execute.apply(this, args)), gate);
  });
  const owned = [];
  try {
    const seed = session.tensor([3], { shape: [] }), gradient = sumGradient(session, seed, [65]);
    const parameter = session.tensor(new Float32Array(65).fill(2)), early = gradient.mul(parameter);
    owned.push(seed, gradient, parameter, early);
    gradient.close(); // No live projection or optional cache at the first admission.
    const pending = early.toArray();
    await started;
    const recreated = sumGradient(session, seed, [65]), late = recreated.mul(parameter);
    owned.push(recreated, late);
    finish();
    assert.deepEqual([...await pending], Array(65).fill(6));
    assert.deepEqual([...await late.toArray()], Array(65).fill(6));
  } finally {
    finish(); mock.mock.restore();
    for (const value of owned.reverse()) value.close();
    await session.close();
  }
  assertRetired(session);
});

test("active view guards precede overlap, which precedes equal-shape rejection", async () => {
  const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl), forceVariant: "scalar" });
  try {
    const seed = session.tensor([3], { shape: [] }), gradient = sumGradient(session, seed, [65]);
    const wrong = session.tensor([0, 0, 0]), tracked = session.tensor([0, 0, 0], { requiresGrad: true });
    const before = getTestRuntimeOwnership(session);
    assert.throws(() => gradient.copy_(tracked), { code: "INPLACE_VIEW" });
    assert.throws(() => gradient.copy_(wrong), { code: "OVERLAPPING_COPY" });
    assert.deepEqual(getTestRuntimeOwnership(session), before);
    assert.equal(getTestTensorVersion(seed), 0);
    const alias = gradient.view([65]);
    session.noGrad(() => gradient.copy_(alias));
    assert.equal(getTestTensorVersion(seed), 1);
    for (const value of [alias, tracked, wrong, gradient, seed]) value.close();
    await completeRuntimeSession(session); assertRetired(session);
  } finally { await session.close(); }
});
