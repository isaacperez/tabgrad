// Reviewed presets, kept separate from historical Markdown and loaded only by a release link.
export const releaseExamples = [
  {
    version: "0.9.0",
    title: "Nonzero positions",
    description: "Find the positions of every nonzero value with `where`.",
    hint: "Change a zero to a positive number and watch the indices.",
    python: {
      code: `import torch

x = torch.tensor(
    [0., 3., 0., 5.],
    dtype=torch.float32,
    device=device,
)
indices, = torch.where(x)
print(indices.tolist())`,
      expected: "[1, 3]",
    },
    javascript: {
      code: `const x = session.tensor([0, 3, 0, 5], { device });
const [indices] = await session.where(x);
const values = await indices.toArray({ format: "typed" });
console.log(Array.from(values, Number));`,
      expected: "[1,3]",
    },
  },
  {
    version: "0.8.0",
    title: "Maximum index",
    description: "Find the first maximum in a `float16` tensor.",
    hint: "Change the first value to 8 to create a tie.",
    python: {
      code: `import torch

x = torch.tensor([2., 8., 4.], dtype=torch.float16, device=device)
print(torch.argmax(x).tolist())`,
      expected: "1",
    },
    javascript: {
      code: `const x = session.tensor([2, 8, 4], { dtype: "float16", device });
const indices = await x.argmax().toArray({ format: "typed" });
console.log(Number(indices[0]));`,
      expected: "1",
    },
  },
  {
    version: "0.7.0",
    title: "Boolean masks",
    description: "Keep positive values and replace the rest with zero.",
    hint: "Change the threshold to select a different set of values.",
    python: {
      code: `import torch

x = torch.tensor([-1., 2., 5.], dtype=torch.float32, device=device)
zero = torch.tensor([0.], dtype=torch.float32, device=device)
print(torch.where(x.gt(zero), x, zero).tolist())`,
      expected: "[0.0, 2.0, 5.0]",
    },
    javascript: {
      code: `const x = session.tensor([-1, 2, 5], { device });
const zero = session.tensor([0], { device });
const y = session.where(x.gt(zero), x, zero);
console.log(Array.from(await y.toArray()));`,
      expected: "[0,2,5]",
    },
  },
  {
    version: "0.6.0",
    title: "Bfloat16 sum",
    description: "Reduce a `bfloat16` vector to one scalar.",
    hint: "Add another value to the vector and check the total.",
    python: {
      code: `import torch

x = torch.tensor([1., 2., 3.], dtype=torch.bfloat16, device=device)
print(x.sum().tolist())`,
      expected: "6.0",
    },
    javascript: {
      code: `const x = session.tensor([1, 2, 3], { dtype: "bfloat16", device });
console.log((await x.sum().toArray())[0]);`,
      expected: "6",
    },
  },
  {
    version: "0.5.0",
    title: "Float16 squares",
    description: "Square each value in a compact `float16` tensor.",
    hint: "Try a fractional value such as 0.5.",
    python: {
      code: `import torch

x = torch.tensor([-2., 3.], dtype=torch.float16, device=device)
print((x * x).tolist())`,
      expected: "[4.0, 9.0]",
    },
    javascript: {
      code: `const x = session.tensor([-2, 3], { dtype: "float16", device });
console.log(Array.from(await x.mul(x).toArray()));`,
      expected: "[4,9]",
    },
  },
  {
    version: "0.4.0",
    title: "Broadcast addition",
    description: "Add a single offset to every element of a vector.",
    hint: "Replace the offset with two values for a pairwise sum.",
    python: {
      code: `import torch

x = torch.tensor([1., 2.], dtype=torch.float32, device=device)
offset = torch.tensor([10.], dtype=torch.float32, device=device)
print((x + offset).tolist())`,
      expected: "[11.0, 12.0]",
    },
    javascript: {
      code: `const x = session.tensor([1, 2], { device });
const offset = session.tensor([10], { device });
console.log(Array.from(await x.add(offset).toArray()));`,
      expected: "[11,12]",
    },
  },
];
