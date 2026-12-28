import Prism, { type Token } from "prismjs/components/prism-core.js";
import "prismjs/components/prism-clike.js";
import "prismjs/components/prism-javascript.js";
import "prismjs/components/prism-python.js";

Prism.manual = true;

function lineNumber(document: Document, line: number): HTMLSpanElement {
  const marker = document.createElement("span");
  marker.className = "line-number";
  marker.dataset.line = String(line);
  return marker;
}

function appendToken(document: Document, parent: Node, token: string | Token, line: number): number {
  if (typeof token === "string") {
    // A single Prism token can span multiple source lines. Mark only hard
    // breaks and let the browser lay out soft wraps with the source.
    let start = 0;
    for (let end = token.indexOf("\n"); end !== -1; end = token.indexOf("\n", start)) {
      parent.appendChild(document.createTextNode(token.slice(start, end + 1)));
      start = end + 1;
      parent.appendChild(lineNumber(document, ++line));
    }
    if (start < token.length) parent.appendChild(document.createTextNode(token.slice(start)));
    return line;
  }
  const span = document.createElement("span");
  span.classList.add("token", token.type);
  if (token.alias)
    span.classList.add(...(Array.isArray(token.alias) ? token.alias : [token.alias]));
  const content = Array.isArray(token.content) ? token.content : [token.content];
  for (const child of content) line = appendToken(document, span, child, line);
  parent.appendChild(span);
  return line;
}

// Multiline tokens can change beyond the edited line. Compare the fully
// tokenized result so unchanged nodes keep their layout on both sides.
function updateTokens(layer: HTMLPreElement, fragment: DocumentFragment): void {
  let start = layer.firstChild;
  while (start && fragment.firstChild?.isEqualNode(start)) {
    start = start.nextSibling;
    fragment.firstChild.remove();
  }
  let end: ChildNode | null = null;
  while (start !== end && fragment.lastChild) {
    const last: ChildNode | null = end ? end.previousSibling : layer.lastChild;
    if (!last?.isEqualNode(fragment.lastChild)) break;
    end = last;
    fragment.lastChild.remove();
  }
  while (start && start !== end) {
    const next = start.nextSibling;
    start.remove();
    start = next;
  }
  layer.insertBefore(fragment, end);
}

/** The textarea owns source, selection and input. This view only paints the code. */
export class SyntaxEditor {
  private readonly measureHeight: boolean;
  private activeLine: Element | null = null;

  constructor(
    private input: HTMLTextAreaElement,
    private layer: HTMLPreElement,
    private notice: HTMLParagraphElement,
  ) {
    const compact = input.closest(".compact-runner");
    this.measureHeight = !compact && !CSS.supports("field-sizing", "content");
    if (compact) {
      input.addEventListener("focus", () => this.highlightLine());
      input.addEventListener("selectionchange", () => this.highlightLine());
      input.addEventListener("blur", () => this.clearHighlight());
      // Only Home scrolls inside the editor. Its borderless textarea may
      // lose usable width to a scrollbar as a draft grows.
      input.addEventListener("scroll", () => {
        layer.scrollTop = input.scrollTop;
        layer.scrollLeft = input.scrollLeft;
      });
      new ResizeObserver(() => {
        const scrollbar = input.offsetWidth - input.clientWidth;
        layer.style.width = scrollbar ? `calc(100% - ${scrollbar}px)` : "";
        layer.scrollTop = input.scrollTop;
      }).observe(input);
    } else if (this.measureHeight) {
      // Changing height during resize delivery would trigger another resize.
      new ResizeObserver(() => requestAnimationFrame(() => this.fitHeight())).observe(input);
    }
  }

  private clearHighlight(): void {
    this.activeLine?.removeAttribute("data-active");
    this.activeLine = null;
  }

  private highlightLine(): void {
    const { input } = this;
    if (input.ownerDocument.activeElement !== input || input.selectionStart !== input.selectionEnd) {
      this.clearHighlight();
      return;
    }
    const source = input.value;
    const caret = input.selectionStart;
    let line = 1;
    for (let i = source.indexOf("\n"); i !== -1 && i < caret; i = source.indexOf("\n", i + 1)) line++;
    if (this.activeLine?.getAttribute("data-line") === String(line)) return;
    this.clearHighlight();
    this.activeLine = this.layer.querySelector(`[data-line="${line}"]`);
    this.activeLine?.setAttribute("data-active", "");
  }

  paint(language: "python" | "javascript"): void {
    // Keep temporary caret styling out of the token equality comparison.
    const highlighted = this.activeLine !== null;
    if (highlighted) this.clearHighlight();
    try {
      const grammar = Prism.languages[language];
      if (!grammar) throw new Error(`Missing syntax grammar: ${language}`);
      const fragment = this.input.ownerDocument.createDocumentFragment();
      let line = 1;
      fragment.append(lineNumber(this.input.ownerDocument, line));
      for (const token of Prism.tokenize(this.input.value, grammar))
        line = appendToken(this.input.ownerDocument, fragment, token, line);
      this.input.parentElement?.style.setProperty("--line-digits", `${String(line).length}ch`);
      updateTokens(this.layer, fragment);
      if (highlighted) this.highlightLine();
      this.input.classList.add("syntax-ready");
      this.notice.hidden = true;
      this.notice.removeAttribute("title");
    } catch (error) {
      this.input.classList.remove("syntax-ready");
      this.layer.replaceChildren();
      this.notice.textContent = "Syntax colors unavailable. Editing and execution still work.";
      this.notice.title = String(error);
      this.notice.hidden = false;
    }
    if (this.measureHeight) this.fitHeight();
  }

  private fitHeight(): void {
    this.input.style.height = "auto";
    this.input.style.height = `${this.input.scrollHeight}px`;
  }
}
