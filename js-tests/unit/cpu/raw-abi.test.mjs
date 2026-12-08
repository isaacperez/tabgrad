import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { hasSimdInstructions } from "./helpers/wasm-instructions.mjs";

const distributionRoot = fileURLToPath(new URL("../../../dist/", import.meta.url));

test("the raw ABI rejects invalid ranges and output aliasing", async () => {
  const bytes = await readFile(join(distributionRoot, "wasm/kernels-scalar.wasm"));
  const memory = new WebAssembly.Memory({ initial: 32, maximum: 1024 });
  const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });
  const arenaBase = instance.exports.tabgrad_arena_base() >>> 0;

  assert.equal(instance.exports.tabgrad_add_f32(arenaBase + 2, arenaBase + 16, arenaBase + 32, 1), 1);
  assert.equal(
    instance.exports.tabgrad_add_f32(
      memory.buffer.byteLength - 4,
      arenaBase + 16,
      arenaBase + 32,
      2,
    ),
    2,
  );
  assert.equal(instance.exports.tabgrad_add_f32(arenaBase, arenaBase + 16, arenaBase, 1), 3);
});

test("the build keeps SIMD instructions out of the scalar module", async () => {
  const scalar = await readFile(join(distributionRoot, "wasm/kernels-scalar.wasm"));
  const simd = await readFile(join(distributionRoot, "wasm/kernels-simd128.wasm"));

  assert.equal(hasSimdInstructions(scalar), false);
  assert.equal(hasSimdInstructions(simd), true);
});

test("raw integer argmax checks the full mixed-width extent before writing any index", async () => {
  const bytes = await readFile(join(distributionRoot, "wasm/kernels-scalar.wasm"));
  const memory = new WebAssembly.Memory({ initial: 32, maximum: 1024 });
  const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });
  const api = instance.exports, input = api.tabgrad_arena_base(), output = input + 64;
  const inputValues = new BigInt64Array(memory.buffer, input, 4);
  const outputValues = new BigInt64Array(memory.buffer, output, 2);
  inputValues.set([9007199254740992n, 9007199254740993n, -4294967296n, -4294967297n]);
  outputValues.fill(-1n);
  for (const [args, reason] of [
    [[input, output + 4, 2, 2, 1], 1],
    [[memory.buffer.byteLength - 8, output, 2, 2, 1], 2],
    [[input, input + 8, 2, 2, 1], 3],
    [[input, output, 2, 2, 3], 4],
  ]) assert.equal(api.tabgrad_argmax_i64(...args), reason);
  assert.deepEqual(outputValues, BigInt64Array.of(-1n, -1n));
  assert.equal(api.tabgrad_argmax_i64(input, output, 2, 2, 1), 0);
  assert.deepEqual(outputValues, BigInt64Array.of(1n, 0n));
});

test("SIMD inspection distinguishes code prefixes from constants and custom-section bytes", () => {
  const header = [0, 97, 115, 109, 1, 0, 0, 0];
  const declaration = [1, 4, 1, 96, 0, 0, 3, 2, 1, 0];
  // i32.const2147483645 has LEB bytes fd ff ff ff07, then drop/end.
  const scalar = new Uint8Array([...header, ...declaration, 10, 11, 1, 9, 0, 65, 253, 255, 255, 255, 7, 26, 11,
    0, 3, 1, 120, 253]);
  const simd = new Uint8Array([...header, ...declaration, 10, 23, 1, 21, 0, 253, 12, ...Array(16).fill(0), 26, 11]);
  assert.equal(scalar.includes(0xfd), true);
  assert.equal(hasSimdInstructions(scalar), false);
  assert.equal(hasSimdInstructions(simd), true);
  assert.throws(() => hasSimdInstructions(scalar.slice(0, -1)), WebAssembly.CompileError);
});

for (const variant of ["scalar", "simd128"]) {
  test(`the matched CPU import permits smaller session limits and rejects a larger maximum (${variant})`, async () => {
    const manifest = JSON.parse(await readFile(join(distributionRoot, "manifest.json"), "utf8"));
    assert.equal(manifest.moduleVersion, 23);
    assert.deepEqual(manifest.memory, { initialPages: 32, maximumPages: 4096, alignment: 16 });
    const module = await WebAssembly.compile(await readFile(join(distributionRoot, `wasm/kernels-${variant}.wasm`)));
    for (const maximum of [32, 2048, 4096]) {
      const memory = new WebAssembly.Memory({ initial: 32, maximum });
      const instance = await WebAssembly.instantiate(module, { env: { memory } });
      assert.equal(instance.exports.tabgrad_abi_version(), 1);
      assert.equal(memory.buffer.byteLength, 2 * 1024 * 1024);
    }
    await assert.rejects(WebAssembly.instantiate(module, {
      env: { memory: new WebAssembly.Memory({ initial: 32, maximum: 4097 }) },
    }), WebAssembly.LinkError);
    await assert.rejects(WebAssembly.instantiate(module, {
      env: { memory: new WebAssembly.Memory({ initial: 31, maximum: 4096 }) },
    }), WebAssembly.LinkError);
  });
}

for (const variant of ["scalar", "simd128"]) {
  test(`raw gradient conversion validates mixed spans and leaves an odd tail intact (${variant})`, async () => {
    const bytes = await readFile(join(distributionRoot, `wasm/kernels-${variant}.wasm`));
    const memory = new WebAssembly.Memory({ initial: 32, maximum: 1024 });
    const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });
    const input = instance.exports.tabgrad_arena_base(), output = input + 32;
    const cast = instance.exports.tabgrad_gradient_cast;
    new Float32Array(memory.buffer, input, 3).set([1, -0, 2 ** -24]);
    const result = new Uint16Array(memory.buffer, output, 4);
    result.fill(0xffff);
    const f32ToF16 = (5 << 3) | 3;
    assert.equal(cast(input + 2, output, 3, f32ToF16), 1);
    assert.equal(cast(memory.buffer.byteLength - 8, output, 3, f32ToF16), 2);
    assert.equal(cast(input, input + 4, 3, f32ToF16), 3);
    assert.equal(cast(input, output, 3, (3 << 3) | 3), 4);
    assert.deepEqual([...result], [0xffff, 0xffff, 0xffff, 0xffff]);
    assert.equal(cast(input, output, 3, f32ToF16), 0);
    assert.deepEqual([...result], [0x3c00, 0x8000, 1, 0xffff]);
  });

  test(`raw index selection validates all indices before writing payload (${variant})`, async () => {
    const bytes = await readFile(join(distributionRoot, `wasm/kernels-${variant}.wasm`));
    const memory = new WebAssembly.Memory({ initial: 32, maximum: 1024 });
    const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });
    const api = instance.exports, source = api.tabgrad_arena_base(), indices = source + 32, out = indices + 32;
    const select = api.tabgrad_index_select_u64_i64;
    const stored = new BigInt64Array(memory.buffer, source, 4);
    const requested = new BigInt64Array(memory.buffer, indices, 2);
    const output = new BigInt64Array(memory.buffer, out, 4);
    stored.set([-(2n ** 63n), 4294967297n, 2n ** 53n + 1n, 2n ** 63n - 1n]);
    requested.set([1n, 4294967297n]);
    output.fill(-1n);
    assert.equal(select(source, indices, out, 2, 0, 2, 2, 4) >>> 0, 0x8000_0001);
    assert.equal(select(source, indices, source, 2, 0, 2, 2, 4), 3);
    assert.equal(select(source, indices, indices, 2, 0, 2, 2, 4), 3);
    assert.equal(select(memory.buffer.byteLength - 8, indices, out, 2, 0, 2, 2, 4), 2);
    assert.equal(select(source, indices, out, 2, 1, 2, 2, 4), 4);
    assert.equal(select(source, indices, out, 2, 0, 2, 2, 3), 4);
    assert.deepEqual(output, BigInt64Array.of(-1n, -1n, -1n, -1n));
    assert.equal(select(source, indices, out, 2, 1, 2, 0, 0), 0);
    requested[1] = 0n;
    assert.equal(select(source, indices, out, 2, 0, 2, 2, 4), 0);
    assert.deepEqual(output, BigInt64Array.of(...stored.subarray(2), ...stored.subarray(0, 2)));

    const gradient = api.tabgrad_index_select_grad_i64;
    const seed = new Float32Array(memory.buffer, source, 4);
    const received = new Float32Array(memory.buffer, out, 4);
    seed.set([1, 2, 3, 4]);
    received.fill(-1);
    requested[1] = 4294967297n;
    assert.equal(gradient(source, indices, out, 2, 0, 2, 2, 4) >>> 0, 0x8000_0001);
    assert.equal(gradient(source, indices, source, 2, 0, 2, 2, 4), 3);
    assert.equal(gradient(source, indices, indices, 2, 0, 2, 2, 4), 3);
    assert.equal(gradient(memory.buffer.byteLength - 8, indices, out, 2, 0, 2, 2, 4), 2);
    assert.equal(gradient(source, indices, out, 2, 0, 2, 2, 3), 4);
    assert.deepEqual([...received], [-1, -1, -1, -1]);
    requested[1] = 1n;
    assert.equal(gradient(source, indices, out, 2, 0, 2, 2, 4), 0);
    assert.deepEqual([...received], [0, 0, 4, 6]);
  });

  test(`raw compact index gradients validate ordinal scratch before clearing the output (${variant})`, async () => {
    const bytes = await readFile(join(distributionRoot, `wasm/kernels-${variant}.wasm`));
    const memory = new WebAssembly.Memory({ initial: 32, maximum: 1024 });
    const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });
    const api = instance.exports, seed = api.tabgrad_arena_base(), index = seed + 32, out = index + 32;
    const gradient = api.tabgrad_index_select_grad_f16_i64;
    new Uint16Array(memory.buffer, seed, 3).set([0x6800, 0x3c00, 0xe800]);
    const indices = new BigInt64Array(memory.buffer, index, 3);
    indices.fill(0n);
    const result = new Uint16Array(memory.buffer, out, 3);
    result.fill(0xffff);
    assert.equal(gradient(seed, index, out, 2, 0, 3, 1, 2, index), 3);
    assert.equal(gradient(seed, index, out, 2, 0, 3, 1, 2, memory.buffer.byteLength - 8), 2);
    indices[2] = 2n;
    assert.equal(gradient(seed, index, out, 2, 0, 3, 1, 2, out + 16) >>> 0, 0x8000_0002);
    assert.deepEqual(result, Uint16Array.of(0xffff, 0xffff, 0xffff));
    indices[2] = 0n;
    assert.equal(gradient(seed, index, out, 2, 0, 3, 1, 2, out + 16), 0);
    assert.deepEqual(result, Uint16Array.of(0x3c00, 0, 0xffff));
    assert.equal(gradient(seed, index, out, 2, 0, 3, 1, 2, 0), 0);
    assert.deepEqual(result, Uint16Array.of(0, 0, 0xffff));
  });
}

for (const variant of ["scalar", "simd128"]) {
  test(`raw coordinate scatter validates every output span before writing (${variant})`, async () => {
    const bytes = await readFile(join(distributionRoot, `wasm/kernels-${variant}.wasm`));
    const memory = new WebAssembly.Memory({ initial: 32, maximum: 1024 });
    const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });
    const api = instance.exports;
    const input = api.tabgrad_arena_base(), table = input + 32, rows = input + 64, columns = input + 96;
    const boolCode = 0;
    new Uint8Array(memory.buffer, input, 6).set([1, 0, 1, 1, 0, 1]);
    const geometry = new Uint32Array(memory.buffer, table, 4);
    const rowValues = new BigInt64Array(memory.buffer, rows, 4);
    const columnValues = new BigInt64Array(memory.buffer, columns, 4);
    rowValues.fill(-1n);
    columnValues.fill(-1n);
    assert.equal(api.tabgrad_coordinate_count(input, 6, boolCode), 4);
    for (const [secondAxis, dimension, status] of [[rows, 3, 3], [columns, 0, 4], [memory.buffer.byteLength - 8, 3, 2]]) {
      geometry.set([rows, 2, secondAxis, dimension]);
      assert.equal(api.tabgrad_coordinate_scatter(input, 6, boolCode, 4, table, 2), status);
    }
    assert.deepEqual(rowValues, BigInt64Array.of(-1n, -1n, -1n, -1n));
    assert.deepEqual(columnValues, BigInt64Array.of(-1n, -1n, -1n, -1n));
    geometry.set([rows, 2, columns, 3]);
    assert.equal(api.tabgrad_coordinate_scatter(input, 6, boolCode, 4, table, 2), 0);
    assert.deepEqual(rowValues, BigInt64Array.of(0n, 0n, 1n, 1n));
    assert.deepEqual(columnValues, BigInt64Array.of(0n, 2n, 0n, 2n));
  });
}
