import { existsSync } from "node:fs";
import { join, posix } from "node:path";
import GithubSlugger from "github-slugger";
import { parseFragment } from "parse5";
import { createMarkdownProcessor } from "@astrojs/markdown-remark";
import { unified } from "unified";
import remarkParse from "remark-parse";
import remarkGfm from "remark-gfm";
import remarkStringify from "remark-stringify";
import { visit } from "unist-util-visit";
import { documentDirectories, documentDescriptions, references, documentRoute, repositoryRoot, repositoryUrl } from "./config.mjs";
import { escapeHtml, sha256 } from "./files.mjs";
import { sizeDiagramImages } from "./diagram-layout.mjs";
import { collectTrackedMarkdown } from "./source-files.mjs";
import { compareReleaseVersions } from "../../scripts/release-documentation.mjs";

const markdown = unified().use(remarkParse).use(remarkGfm).use(remarkStringify, { fences: true });

/** @param {import('mdast').Nodes} node @returns {string} */
function nodeText(node) {
  if ("value" in node) return node.value;
  if ("children" in node) return node.children.map(nodeText).join("");
  return "alt" in node ? node.alt : "";
}

/** @param {import('parse5').DefaultTreeAdapterMap['node']} node @returns {string[]} */
function explicitAnchors(node) {
  return [...("attrs" in node ? node.attrs.filter(attribute => attribute.name === "id").map(attribute => attribute.value) : []),
    ...("childNodes" in node ? node.childNodes.flatMap(explicitAnchors) : [])];
}

/**
 * Read only the public source categories and explicitly admitted usage pages.
 * @param {string} root
 * @param {{directories?: string[], individual?: string[]}} options
 * @returns {Promise<{source: string, body: string}[]>}
 */
export async function collectDocuments(root = repositoryRoot, options = {}) {
  const directories = options.directories ?? documentDirectories;
  const individual = options.individual ?? ["docs/javascript-api.md", "docs/compatibility.md", ...references.map((name) => `docs/reference/${name}.md`)];
  return collectTrackedMarkdown(root, "docs", source => individual.includes(source)
    || directories.some(directory => source.startsWith(`docs/${directory}/`)));
}

/** @param {{source:string, body:string}[]} entries
 * @param {{version?:string, descriptions?:Record<string,string>}} options
 * @returns {Map<string, {source:string, body:string, title:string, description:string, route:string, headings:string[], version?:string}>} */
export function createDocumentIndex(entries, options = {}) {
  const result = new Map();
  const routes = new Set();
  for (const entry of entries) {
    const route = documentRoute(entry.source, options.version);
    if (routes.has(route)) throw new Error(`Documentation route collision: ${entry.source}`);
    const tree = markdown.parse(entry.body);
    const slugger = new GithubSlugger();
    const headings = [];
    let title;
    visit(tree, "heading", (node) => {
      const text = nodeText(node);
      headings.push(slugger.slug(text));
      if (node.depth === 1 && !title) title = text;
    });
    visit(tree, "html", node => { headings.push(...explicitAnchors(parseFragment(node.value))); });
    if (!title) throw new Error(`Missing document title: ${entry.source}`);
    const introduction = tree.children.find(node => node.type === "paragraph");
    const description = (options.descriptions ?? documentDescriptions)[entry.source] ?? ((introduction ? nodeText(introduction).replace(/\s+/g, " ").trim() : "") || title);
    routes.add(route);
    result.set(entry.source, { ...entry, title, description, route, headings, ...(options.version === undefined ? {} : { version: options.version }) });
  }
  return result;
}

/** @param {string} target @param {string} source @param {Map} documents @param {string} revision
 * @param {{repositoryPaths?:Set<string>,repositoryDirectories?:Set<string>}} inventory @returns {string} */
function rewriteLink(target, source, documents, revision, inventory) {
  if (!target) return target;
  const parsed = new URL(target, "https://source.invalid/");
  if (/^[a-z][a-z\d+.-]*:/i.test(target)) {
    if (!["https:", "http:", "mailto:"].includes(parsed.protocol)) throw new Error(`Unsupported link scheme in ${source}`);
    const prefixes = [`${repositoryUrl}/blob/main/`, `${repositoryUrl}/blob/${revision}/`];
    const prefix = prefixes.find((value) => target.startsWith(value));
    if (!prefix) return target;
    target = target.slice(prefix.length);
    source = "README.md";
  }
  const hashAt = target.indexOf("#");
  const path = decodeURIComponent(hashAt < 0 ? target : target.slice(0, hashAt));
  const fragment = hashAt < 0 ? "" : target.slice(hashAt + 1);
  const destination = path ? posix.normalize(posix.join(posix.dirname(source), path)) : source;
  if (destination.startsWith("../") || destination.startsWith("/")) throw new Error(`Link outside the repository in ${source}: ${target}`);
  const entry = documents.get(destination);
  if (entry) {
    if (fragment && !entry.headings.includes(decodeURIComponent(fragment))) {
      throw new Error(`Unknown document fragment in ${source}: ${destination}#${fragment}`);
    }
    return entry.route + (fragment ? `#${fragment}` : "");
  }
  if (!(inventory.repositoryPaths ? inventory.repositoryPaths.has(destination) : existsSync(join(repositoryRoot, destination)))) throw new Error(`Missing repository destination in ${source}: ${destination}`);
  const kind = inventory.repositoryDirectories?.has(destination) ? "tree" : "blob";
  return `${repositoryUrl}/${kind}/${revision}/${destination}` + (fragment ? `#${fragment}` : "");
}

/** The page supplies the version heading. Keep the remaining Markdown, including
 * migration paragraphs outside the lists, tied to the same historical tree.
 * @param {import('mdast').Root} tree @param {object} context */
function adaptReleaseNotes(tree, { release, index, group, categories }) {
  const heading = tree.children.shift();
  if (heading?.type !== "heading" || heading.depth !== 2 || nodeText(heading) !== `${release.version} - ${release.date}`) {
    throw new Error("Release notes do not match the selected edition");
  }
  for (const block of tree.children) {
    if (block.type === "heading" && block.depth === 3) {
      categories.push({ name: nodeText(block), count: 0 });
      block.depth = 2;
    } else if (block.type === "list" && categories.length) {
      categories.at(-1).count += block.children.length;
    }
  }
  visit(tree, node => {
    if (["html", "image", "imageReference"].includes(node.type)) throw new Error("Unsupported embedded release content");
    if (node.type === "link" || node.type === "definition") {
      node.url = rewriteLink(node.url, "CHANGELOG.md", index, release.sourceRevision,
        { repositoryPaths: group.paths, repositoryDirectories: group.directories });
    }
  });
}

/** @param {{releases:object[],groups:object[]}} data @param {object[]} documents */
export async function prepareChangelog(data, documents) {
  const archive = [];
  for (const release of data.releases) {
    if (release.candidate || !release.available || compareReleaseVersions(release.version, "0.3.0") < 0) continue;
    const { version, title, date, support } = release;
    const group = data.groups.find(item => item.version === version);
    const index = new Map(documents.filter(page => !page.alias && page.version === version).map(page => [page.source, page]));
    const categories = [];
    const processor = await createMarkdownProcessor({
      smartypants: false, syntaxHighlight: false, remarkRehype: { allowDangerousHtml: false },
      remarkPlugins: [() => tree => adaptReleaseNotes(tree, { release, index, group, categories })],
    });
    const { code } = await processor.render(release.notes);
    archive.push({ version, title, date, summary: support.summary, categories, html: code });
  }
  return archive;
}

/**
 * Adapt presentation links and diagrams without interpreting executable samples.
 * @param {{source:string, body:string}} entry
 * @param {Map} documents
 * @param {string} revision
 * @param {{diagramKey?:string,repositoryPaths?:Set<string>,repositoryDirectories?:Set<string>,operationCompatibility?:string}} options
 * @returns {{render:(sizes?:Map<string,{width:number,height:number}>)=>string, diagrams:{id:string, definition:string, layout:string, label:string}[]}}
 */
export function adaptDocument(entry, documents, revision, options = {}) {
  const metadata = documents.get(entry.source);
  if (metadata.version !== undefined && !(options.repositoryPaths instanceof Set)) {
    throw new Error("Versioned documentation requires its source inventory");
  }
  const tree = markdown.parse(entry.body);
  if (options.operationCompatibility !== undefined) {
    const headings = (...labels) => tree.children.flatMap((node, index) =>
      node.type === "heading" && node.depth === 3 && labels.includes(nodeText(node)) ? [index] : []);
    const operationHeadings = headings("Tensor operations", "Arithmetic");
    const storageHeadings = headings("Storage and state");
    const [operations] = operationHeadings, [storage] = storageHeadings;
    if (operationHeadings.length !== 1 || storageHeadings.length !== 1 || storage <= operations
      || tree.children[operations + 1]?.type !== "table" || tree.children[storage + 1]?.type !== "table") {
      throw new Error("Operation compatibility requires the linked Markdown summaries");
    }
    tree.children.splice(storage, 2);
    tree.children.splice(operations, 2, { type: "html", value: options.operationCompatibility });
  }
  const diagrams = [];
  const diagramNodes = [];
  let heading = metadata.title;
  visit(tree, (node) => {
    if (node.type === "heading") heading = nodeText(node);
    if (node.type === "link" || node.type === "definition" || node.type === "image") {
      node.url = rewriteLink(node.url, entry.source, documents, revision, options);
    }
    if (node.type === "code" && node.lang === "mermaid") {
      const definition = node.value;
      // Flowcharts can follow the page unless a lane has its own direction
      // relative to the parent flow. Keep the published source intact.
      const layout = /^\s*direction\s+(?:TB|TD|BT|LR|RL)\b/im.test(definition) ? definition
        : definition.replace(/^(flowchart|graph)\s+LR\b/, "$1 TB");
      const id = sha256(layout + (options.diagramKey ?? ""));
      const label = `${metadata.title}: ${heading}`;
      diagrams.push({ id, definition, layout, label });
      // Keep the raw HTML block intact when Markdown is parsed again. Literal
      // blank lines can end it and turn its closing tags into a code block.
      const sourceHtml = escapeHtml(definition).replaceAll("\n", "&#10;").replaceAll("\r", "&#13;");
      node.type = "html";
      node.value = `<figure class="documentation-diagram"><figcaption data-pagefind-ignore><strong>${escapeHtml(heading)}</strong><label><input type="checkbox" autocomplete="off"><span>Fit to width</span></label><a href="/diagrams/${id}.svg">Open full-size diagram</a><span class="diagram-hint">Scroll sideways at actual size.</span></figcaption><div class="diagram-viewport" tabindex="0" role="group" aria-label="Scrollable diagram: ${escapeHtml(label)}"><img src="/diagrams/${id}.svg" alt="${escapeHtml(label)}" loading="lazy"></div></figure>\n<details class="diagram-source disclosure"><summary>Diagram source</summary><pre><code>${sourceHtml}</code></pre></details>`;
      diagramNodes.push({ node, markup: node.value });
      delete node.lang;
      delete node.meta;
    }
  });
  return {
    diagrams,
    render(sizes) {
      for (const { node, markup } of diagramNodes) node.value = sizes ? sizeDiagramImages(markup, sizes) : markup;
      return markdown.stringify(tree);
    },
  };
}

/** @param {string} source @param {string} language @param {string} [title] @returns {string} */
export function firstCodeBlock(source, language, title) {
  const tree = markdown.parse(source);
  let result, matches = 0;
  visit(tree, "code", (node) => {
    if (node.lang !== language || title !== undefined && node.meta !== `title="${title}"`) return;
    matches++;
    result ??= node.value;
  });
  if (result === undefined) throw new Error(`No ${language} sample in documentation`);
  if (title !== undefined && matches !== 1) throw new Error(`Duplicate integration file: ${title}`);
  return result;
}
