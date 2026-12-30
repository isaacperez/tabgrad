import assert from "node:assert/strict";
import { test } from "node:test";
import { responsiveTables } from "../scripts/table-layout.mjs";

test("settings can repeat the authored headings beside each value in a narrow layout", () => {
  const labels = ["Setting", "Default", "Accepted values", "Meaning"];
  const cells = (tagName, values) => values.map(value => ({
    type: "element", tagName, properties: {}, children: [{ type: "text", value }],
  }));
  const fields = cells("td", ["budget", "1 MiB", "positive", "Total allowance"]);
  const table = { type: "element", tagName: "table", properties: {}, children:
    [cells("th", labels), fields].map(children => ({ type: "element", tagName: "tr", properties: {}, children })) };
  const tree = { type: "root", children: [table] };
  responsiveTables()(tree);
  assert.deepEqual(fields.map(cell => cell.properties.dataLabel), labels);
  assert.equal(tree.children[0].children[0], table);
});

test("table wrapping keeps its native headers, authored cells and attributes intact", () => {
  const table = {type:"element", tagName:"table", properties:{id:"methods"}, children:[
    {type:"element",tagName:"thead",properties:{},children:[{type:"element",tagName:"tr",properties:{},children:[
      {type:"element",tagName:"th",properties:{},children:[{type:"text",value:"Method"}]},
      {type:"element",tagName:"th",properties:{},children:[{type:"text",value:"Result and contract"}]},
    ]}]},
    {type:"element",tagName:"tbody",properties:{},children:[]},
  ]};
  const before = structuredClone(table);
  const tree = {type:"root",children:[table]};
  const transform = responsiveTables();
  transform(tree);
  const wrapper = tree.children[0];
  assert.equal(wrapper.tagName, "div");
  assert.equal(wrapper.properties.tabIndex, 0);
  assert.equal(wrapper.properties.role, "group");
  assert.equal(wrapper.properties.style, "--tg-table-columns: 2");
  assert.equal(wrapper.properties.ariaLabel, "Scrollable table: Method / Result and contract");
  assert.equal(wrapper.children[0], table);
  assert.deepEqual(table, before);
  transform(tree);
  assert.equal(tree.children[0], wrapper, "a repeated transform does not nest wrappers");
  assert.equal(wrapper.children[0], table);
});

test("an authored caption supplies the accessible name without changing it", () => {
  const table = {type:"element",tagName:"table",properties:{},children:[
    {type:"element",tagName:"caption",properties:{},children:[{type:"text",value:"Values < 1"}]},
  ]};
  const tree = {type:"root",children:[table]};
  responsiveTables()(tree);
  assert.equal(tree.children[0].properties.ariaLabel, "Scrollable table: Values < 1");
  assert.equal(tree.children[0].children[0], table);
});

test("only simple two-column tables with short keys can share a narrow screen", () => {
  for (const [keys, compact] of [
    [["Type", "float32"], true],
    [["Signature", "model.parameters(recurse=True)"], true],
    [["model.parameters(recurse=True)", "Iterator"], false],
    [["Type", "float32", "float64"], false],
  ]) {
    const row = { type: "element", tagName: "tr", properties: {}, children: keys.map(value =>
      ({ type: "element", tagName: "td", properties: {}, children: [{ type: "text", value }] })) };
    const tree = { type: "root", children: [{ type: "element", tagName: "table", properties: {}, children: [row] }] };
    responsiveTables()(tree);
    assert.equal(tree.children[0].properties.className.includes("table-pairs"), compact);
  }
});

test("short values use compact columns but long contracts retain a readable measure", () => {
  for (const [value, wide] of [["float32", false], ["A long method description. ".repeat(6), true]]) {
    const table = {type:"element",tagName:"table",properties:{},children:[
      {type:"element",tagName:"tr",properties:{},children:[
        {type:"element",tagName:"td",properties:{},children:[{type:"text",value}]},
      ]},
    ]};
    const tree = {type:"root",children:[table]};
    responsiveTables()(tree);
    assert.equal(tree.children[0].properties.className.includes("table-prose"), wide);
  }
});
