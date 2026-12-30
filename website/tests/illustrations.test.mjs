import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import { loadIllustration, illustrationNames } from "../scripts/illustrations.mjs";
import { checkDiagram } from "../scripts/verify-output.mjs";

test("blog artwork labels the loss and both derivatives separately", async () => {
  const drawing = await loadIllustration("browser");
  assert.match(drawing, />Loss<.*>5</s);
  assert.match(drawing, />Gradient<.*>\[−2, 4\]</s);
});

test("owned inline illustrations are inert and safe to repeat within a page", async () => {
  for (const name of illustrationNames) {
    const markup = await loadIllustration(name);
    assert.match(markup, /aria-hidden="true"/);
    assert.match(markup, /viewBox=/);
    assert.doesNotMatch(markup, /\bid\s*=|\burl\(|<style\b/);
    checkDiagram(markup, name);
  }
  await assert.rejects(loadIllustration("../config.mjs"), /Unknown website illustration/);
});

test("every runnable example has artwork and an explicitly original explanatory diagram", async () => {
  const examples = JSON.parse(await readFile(new URL("../src/playground/examples.json", import.meta.url), "utf8"));
  for (const example of examples) {
    await loadIllustration(example.id);
    assert.ok(example.diagram.formula && example.diagram.explanation);
    assert.ok(example.diagram.terms.length && example.diagram.terms.every(term => term.label && term.value));
    const [a, b, result] = example.diagram.terms.map(term => term.value);
    if (example.id === "matrix-products") {
      assert.deepEqual(result, a.map(row => b[0].map((_, j) =>
        row.reduce((sum, n, k) => sum + n * b[k][j], 0))));
    } else if (example.id === "functional-gradients") {
      assert.deepEqual(result, [a[0].map((n, i) => 2 * n + b[0][i]), a[0]]);
    } else if (example.id === "weighted-sum") {
      assert.deepEqual(result, b);
    } else {
      assert.deepEqual(b, [a[0].map(n => n * n)]);
      assert.deepEqual(result, [a[0].map(n => n * 2)]);
    }
    for (const row of result) assert.ok(example.python.expected.replaceAll(".0", "").includes(JSON.stringify(row).replaceAll(",", ", ")));
  }
});
