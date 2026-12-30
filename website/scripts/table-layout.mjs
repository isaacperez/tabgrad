import { visit, SKIP } from "unist-util-visit";

/** @param {import('hast').Nodes} node @returns {string} */
function textContent(node) {
  if (node.type === "text") return node.value;
  return "children" in node ? node.children.map(textContent).join("") : "";
}

/** Keep native table semantics inside one named, keyboard-accessible pan area. */
export function responsiveTables() {
  /** @param {import('hast').Root} tree */
  return function transform(tree) {
    visit(tree, "element", (node, index, parent) => {
      if (node.tagName !== "table" || typeof index !== "number" || !parent) return;
      if (parent.type === "element" && Array.isArray(parent.properties.className) && parent.properties.className.includes("table-viewport")) return SKIP;
      const caption = node.children.find(child => child.type === "element" && child.tagName === "caption");
      /** @type {string[]} */
      const headers = [];
      let columns = 1;
      let longProse = false;
      let shortKeys = true;
      let simpleRows = true;
      visit(node, "element", cell => {
        if (cell.tagName === "th") headers.push(textContent(cell));
        // A compact column holds roughly six lines of 16 characters before
        // reference paragraphs become easier to read in a wider measure.
        if (cell.tagName === "td" && textContent(cell).trim().length > 96) longProse = true;
        if (cell.tagName === "tr") {
          const count = cell.children.reduce((total, child) => {
            if (child.type !== "element" || !["td", "th"].includes(child.tagName)) return total;
            const span = Number(child.properties.colSpan);
            if (span > 1 || Number(child.properties.rowSpan) > 1) simpleRows = false;
            // A narrow key column has space for about two lines of ten characters.
            if (span > 1 || Number(child.properties.rowSpan) > 1 ||
              (total === 0 && textContent(child).trim().length > 20)) shortKeys = false;
            return total + (Number.isInteger(span) && span > 0 ? span : 1);
          }, 0);
          if (count !== 2) shortKeys = false;
          columns = Math.max(columns, count);
        }
      });
      const title = (caption ? textContent(caption) : headers.join(" / ")).replace(/\s+/g, " ").trim();
      const className = ["table-viewport"];
      if (longProse) className.push("table-prose");
      if (columns === 2 && shortKeys) className.push("table-pairs");
      // Only a single unambiguous heading per column can label stacked fields.
      if (simpleRows && columns > 2 && headers.length === columns && (longProse || headers.includes("Default"))) {
        className.push("table-fields");
        if (headers[1] === "Default") className.push("table-defaults");
        visit(node, "element", row => {
          if (row.tagName !== "tr") return;
          let column = 0;
          for (const cell of row.children) {
            if (cell.type === "element" && cell.tagName === "td") cell.properties.dataLabel = headers[column++];
          }
          return SKIP;
        });
      }
      parent.children[index] = {
        type: "element", tagName: "div",
        properties: {
          className,
          tabIndex: 0, role: "group", ariaLabel: title ? `Scrollable table: ${title}` : "Scrollable table",
          style: `--tg-table-columns: ${columns}`,
        },
        children: [node],
      };
      return SKIP;
    });
  };
}
