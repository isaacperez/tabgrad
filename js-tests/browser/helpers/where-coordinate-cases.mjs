function inputValue(dtype, value) {
  if (dtype === "int64") return BigInt(value);
  if (value === "nan") return NaN;
  if (value === "inf") return Infinity;
  if (value === "-inf") return -Infinity;
  return typeof value === "string" ? Number(value) : value;
}

function assertCoordinates(condition, message) {
  if (!condition) throw Error(message);
}

async function settledDiagnostics(session) {
  let state = session.diagnostics();
  // Observation can return before its staging allocation is retired.
  while (state.liveRequestLeases !== 0) {
    await new Promise(resolve => setTimeout(resolve, 0));
    state = session.diagnostics();
  }
  return state;
}

export async function checkJavaScriptCoordinates(session, device, oracle, grid) {
  const typed = { format: "typed" };
  for (const { dtype, shape, data, axes: expected } of oracle.cases) {
    const condition = session.tensor(data.map(value => inputValue(dtype, value)), { dtype, shape, device });
    const before = await settledDiagnostics(session);
    const pending = session.where(condition);
    condition.close();
    const axes = await pending;
    try {
      const after = await settledDiagnostics(session);
      assertCoordinates(axes.length === expected.length, "Coordinate tuple rank changed.");
      const count = expected[0].length;
      if (device === "webgpu") {
        assertCoordinates(after.webgpu.readbackBytes - before.webgpu.readbackBytes === (data.length === 0 ? 0 : 4),
          "Coordinate collection moved more than the count.");
        if (count === 0) {
          assertCoordinates(after.webgpu.kernelCalls - before.webgpu.kernelCalls === (data.length === 0 ? 0 : 2),
            "Empty coordinate vectors should not need a scatter.");
        }
        assertCoordinates(after.webgpu.ownedBufferBytes - before.webgpu.ownedBufferBytes === Math.max(4, count * 8) * axes.length,
          `WebGPU retained an inexact coordinate allocation for ${dtype} [${shape}]: ${before.webgpu.ownedBufferBytes} -> ${after.webgpu.ownedBufferBytes}, ${count} per axis, ${after.liveRequestLeases} pending leases.`);
      } else {
        assertCoordinates(after.wasmToHostBytes === before.wasmToHostBytes, "Wasm coordinates required host observation.");
      }
      for (const [index, axis] of axes.entries()) {
        assertCoordinates(axis.dtype === "int64" && axis.device === device && !axis.requiresGrad &&
          axis.shape.length === 1 && axis.shape[0] === count, "Coordinate metadata changed.");
        assertCoordinates(String(await axis.toArray(typed)) === expected[index].join(","), "Coordinate order or truth changed.");
      }
    } finally { axes.forEach(axis => axis.close()); }
  }

  // The restricted device exposes a 17-group axis. A two-row grid has a
  // padded group in this profile, and a rank-eight row needs two scatters.
  const length = grid ? 19 * 256 - 3 : 503;
  const values = new Uint8Array(length);
  const matches = [1, Math.floor(length / 2), length - 1];
  for (const index of matches) values[index] = 1;
  const condition = session.tensor(values, { dtype: "bool", shape: [1, 1, 1, 1, 1, 1, 1, length], device });
  const axes = await session.where(condition);
  const source = session.tensor(Float32Array.from(values, (_, index) => index), { device });
  const seen = source.indexSelect(0, axes.at(-1));
  for (const tensor of [source, condition, ...axes]) tensor.close();
  try { assertCoordinates(String(await seen.toArray()) === matches.join(","), "Resident coordinate consumption changed."); }
  finally { seen.close(); }
}

export function pythonCoordinateSource(device, oracle) {
  return `
import torch, json
def check_where_coordinates():
    cases = json.loads(${JSON.stringify(JSON.stringify(oracle.cases))})
    for row in cases:
        dtype = row["dtype"]
        data = [int(x) if dtype == "int64" else float(x) if isinstance(x, str) else x for x in row["data"]]
        condition = torch.tensor(data, dtype=getattr(torch, dtype), device="${device}").view(row["shape"])
        axes = torch.where(condition=condition)
        assert isinstance(axes, tuple) and len(axes) == len(row["axes"])
        for axis, expected in zip(axes, row["axes"]):
            assert axis.dtype is torch.int64 and axis.device.type == "${device}"
            assert axis.shape == (len(expected),) and not axis.requires_grad
            assert axis.tolist() == expected

    condition = torch.tensor([[False, True, True], [True, False, False]], dtype=torch.bool, device="${device}")
    rows, columns = torch.where(condition)
    source = torch.tensor([10, 20, 30], dtype=torch.float32, device="${device}")
    assert torch.index_select(source, 0, columns).tolist() == [20, 30, 10]
    invalid_calls = (
        lambda: torch.where(condition, condition),
        lambda: torch.where(condition=condition, other=condition),
        lambda: torch.where(condition, None, None),
        lambda: torch.where(True),
        lambda: torch.where(condition, out=None),
    )
    for invoke in invalid_calls:
        try:
            invoke()
        except TypeError:
            pass
        else:
            raise AssertionError("Invalid one-argument where call was accepted")
    empty = torch.tensor([], dtype=torch.float32, device="${device}").view([0, 3])
    invalid = torch.tensor([3], dtype=torch.int64, device="${device}")
    try:
        torch.where(torch.index_select(empty, 1, invalid))
    except RuntimeError as error:
        assert "out of bounds in index_select" in str(error)
    else:
        raise AssertionError("Empty coordinates hid deferred bounds validation")

check_where_coordinates()
del check_where_coordinates
`;
}
