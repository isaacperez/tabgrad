import catalog from "./examples.json";
import { isHostMessage, type HostMessage, type Device, type Language } from "./messages";
import { SyntaxEditor } from "./editor";

import { required } from "./dom";
import { exampleSource } from "./presets";
import { RunSummary } from "./run-summary";
import { GpuLease } from "./gpu-lease";
import { failureSummary } from "./failure-summary";
import { setInlineCode } from "./inline-code";
import type { releaseExamples } from "./release-examples";
type ReleaseExample = (typeof releaseExamples)[number] & { id: string };
type Example = (typeof catalog)[number] | ReleaseExample;
type EditorPosition = {
  start: number;
  end: number;
  direction: HTMLTextAreaElement["selectionDirection"];
  scrollTop: number;
};
const examples = new Map<string, Example>(catalog.map((example) => [example.id, example]));
const sourceKey = "tabgrad-playground-handoff";

// Modified clicks can open a tab with independent session storage. Keep the
// snapshot in the originating page only until this navigation claims it.
function offerDraft(fragment: string, selection: string, source: string): void {
  const channel = new BroadcastChannel(sourceKey + fragment);
  const expiry = setTimeout(() => channel.close(), 30_000);
  channel.onmessage = ({ data }) => {
    if (data !== selection) return;
    clearTimeout(expiry);
    channel.postMessage({ fragment, selection, source });
    channel.close();
  };
}

async function receiveDraft(fragment: string, selection: string): Promise<unknown> {
  const channel = new BroadcastChannel(sourceKey + fragment);
  try {
    return await new Promise(resolve => {
      const expiry = setTimeout(() => resolve(null), 2000);
      channel.onmessage = ({ data }) => {
        clearTimeout(expiry);
        resolve(data);
      };
      channel.postMessage(selection);
    });
  } finally {
    channel.close();
  }
}

class Runner {
  private language: Language = "python";
  private device: Device = "cpu";
  private example: Example;
  private summary: RunSummary;
  private lease: GpuLease | null = null;
  private busy = false;
  private pendingNavigation: (() => void) | null = null;
  private finishing = false;
  private started = 0;
  private edits = new Map<string, string>();
  private displayedKey?: string;
  private positions = new Map<string, EditorPosition>();
  private resets = new Map<string, { source: string; position: EditorPosition }>();
  private executedSource: string | null = null;
  private worker: Worker | null = null;
  private port: MessagePort | null = null;
  private generation = 0;
  private editor: HTMLTextAreaElement;
  private syntax: SyntaxEditor;
  private output: HTMLPreElement;
  private gradientPlot: HTMLElement | null;
  private status: HTMLSpanElement;
  private outputNotice: HTMLSpanElement;
  private actions: HTMLDivElement;
  private editorAction: HTMLButtonElement | null;
  private runButton: HTMLButtonElement;
  private stopButton: HTMLButtonElement;
  private restoreButton: HTMLButtonElement;
  private copyButton: HTMLButtonElement;
  private undoButton: HTMLButtonElement;
  private details: HTMLParagraphElement;
  private provenance: HTMLSpanElement;
  private copyRequest = 0;
  private linkFeedback: HTMLElement | null;
  private continuation: HTMLAnchorElement | null;
  private editorFeedback: HTMLParagraphElement;
  private console: HTMLDivElement;
  private failure: HTMLDivElement;
  private errorSummary: HTMLParagraphElement;
  private errorDetails: HTMLPreElement;
  private errorDisclosure: HTMLDetailsElement;

  constructor(private root: HTMLElement) {
    const initial = catalog[0];
    if (!initial) throw new Error("The playground example catalog is empty.");
    this.example = initial;
    this.editor = required(root, "textarea", HTMLTextAreaElement);
    this.syntax = new SyntaxEditor(
      this.editor,
      required(root, "[data-syntax-layer]", HTMLPreElement),
      required(root, "[data-syntax-notice]", HTMLParagraphElement),
    );
    this.output = required(root, ".run-output", HTMLPreElement);
    this.gradientPlot = root.querySelector("[data-gradient-plot], [data-descent]");
    this.status = required(root, ".run-status", HTMLSpanElement);
    this.outputNotice = required(root, "[data-output-notice]", HTMLSpanElement);
    this.actions = required(root, ".run-actions", HTMLDivElement);
    this.editorAction = root.querySelector("[data-editor-action]");
    this.details = required(root, ".run-details", HTMLParagraphElement);
    this.provenance = required(root, "[data-run-provenance]", HTMLSpanElement);
    this.linkFeedback = root.querySelector("[data-link-feedback]");
    this.continuation = root.querySelector("[data-open-playground]");
    this.editorFeedback = required(root, "[data-editor-feedback]", HTMLParagraphElement);
    this.console = required(root, ".run-console", HTMLDivElement);
    this.failure = required(root, "[data-run-failure]", HTMLDivElement);
    this.errorSummary = required(root, "[data-error-summary]", HTMLParagraphElement);
    this.errorDetails = required(root, "[data-error-details]", HTMLPreElement);
    this.errorDisclosure = required(root, ".error-details", HTMLDetailsElement);
    this.runButton = required(root, "[data-run]", HTMLButtonElement);
    this.stopButton = required(root, "[data-stop]", HTMLButtonElement);
    this.restoreButton = required(root, "[data-restore]", HTMLButtonElement);
    this.copyButton = required(root, "[data-copy-editor]", HTMLButtonElement);
    this.undoButton = required(root, "[data-undo-reset]", HTMLButtonElement);
    this.summary = new RunSummary(required(root, "[data-run-summary]", HTMLElement));
  }

  async start(): Promise<void> {
    const initial = this.example;
    let missingDraft = false;
    if (!this.continuation) {
      const requested = new URL(location.href).searchParams.get("example");
      if (requested?.startsWith("release-")) await this.addReleaseExample(requested);
      this.readSelection(initial);
      const fragment = document.documentElement.dataset.entryDraft;
      if (fragment) {
        delete document.documentElement.dataset.entryDraft;
        missingDraft = !(await this.restoreDraft(fragment));
        this.readSelection(initial);
      }
      const followAddress = () => {
        const previous = this.key();
        this.readSelection(initial);
        if (this.key() !== previous) this.render();
      };
      addEventListener("popstate", () => {
        if (this.busy) this.pendingNavigation = followAddress;
        else followAddress();
      });
    }
    this.bind();
    this.render();
    if (missingDraft) this.status.textContent = "Draft unavailable. Showing the original example.";
    this.setBusy(false);
    this.syncExampleChooser();
    this.root.querySelector("[data-jump-run]")?.removeAttribute("disabled");
  }

  private async addReleaseExample(id: string): Promise<void> {
    const version = id.slice("release-".length);
    if (!this.root.dataset.releaseVersions?.split(" ").includes(version)) return;
    const { releaseExamples } = await import("./release-examples");
    const example = releaseExamples.find(item => item.version === version);
    if (!example) return;
    examples.set(id, { ...example, id });
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.example = id;
    button.className = "release-preset";
    button.textContent = `v${version} · ${example.title}`;
    required(this.root, ".example-picker", HTMLElement).prepend(button);
  }

  private readSelection(initial: Example): void {
    const query = new URL(location.href).searchParams;
    this.example = examples.get(query.get("example") ?? "") ?? initial;
    this.language = query.get("language") === "javascript" ? "javascript" : "python";
    this.device = query.get("device") === "webgpu" ? "webgpu" : "cpu";
  }

  private async restoreDraft(fragment: string): Promise<boolean> {
    const selection = this.key();
    try {
      const newTab = fragment.startsWith("#draft=tab-");
      const draft: unknown = newTab
        ? await receiveDraft(fragment, selection)
        : JSON.parse(sessionStorage.getItem(sourceKey) ?? "null");
      if (
        typeof draft !== "object" || draft === null ||
        !("fragment" in draft) || draft.fragment !== fragment ||
        !("selection" in draft) || draft.selection !== selection ||
        !("source" in draft) || typeof draft.source !== "string"
      ) return false;
      if (!newTab) sessionStorage.removeItem(sourceKey);
      this.edits.set(selection, draft.source);
      return true;
    } catch {
      return false;
    }
  }

  private key(): string {
    return `${this.example.id}:${this.language}:${this.device}`;
  }

  private position(): EditorPosition {
    const { selectionStart, selectionEnd, selectionDirection, scrollTop } = this.editor;
    return { start: selectionStart, end: selectionEnd, direction: selectionDirection, scrollTop };
  }

  private syncReset(): void {
    // Once there is a new result, Reset must be available to clear it.
    this.restoreButton.hidden = this.root.dataset.state === "idle" && this.resets.has(this.key());
    this.undoButton.hidden = !this.restoreButton.hidden;
  }

  private undoReset(): void {
    const key = this.key();
    const draft = this.resets.get(key);
    if (!draft || this.busy) return;
    this.resets.delete(key);
    this.edits.set(key, draft.source);
    this.positions.set(key, draft.position);
    this.editor.focus({ preventScroll: true });
    this.render();
  }

  private clearCopyFeedback(): void {
    this.copyRequest++;
    this.copyButton.removeAttribute("data-copied");
    this.editorFeedback.hidden = true;
    this.editorFeedback.textContent = "";
    if (this.linkFeedback) this.linkFeedback.textContent = "";
  }

  private syncEditorAction(): void {
    const action = this.editorAction;
    if (!action) return;
    const state = this.root.dataset.state;
    action.hidden = state === "idle" ||
      (!this.root.hasAttribute("data-controls-above") && document.activeElement !== action);
    action.textContent = !this.provenance.hidden ? "Last run ↑"
      : state === "loading" ? "Stop"
      : !this.failure.hidden ? "Error ↑"
      : state === "stopped" ? "Stopped ↑" : "Output ↑";
  }

  private bind(): void {
    const jump = this.root.querySelector<HTMLButtonElement>("[data-jump-run]");
    const action = this.editorAction;
    if (jump && action) {
      const compact = matchMedia("(width < 70rem) and ((height < 42rem) or (hover: none))");
      // In an inactive tab, Firefox retains activeElement but drops :focus.
      const sync = () => {
        jump.hidden = !compact.matches && !this.root.hasAttribute("data-controls-above") && document.activeElement !== jump;
        this.syncEditorAction();
      };
      const headerHeight = required(document, "header", HTMLElement).offsetHeight;
      // A direct jump to the last line can skip the controls entirely. The
      // sticky heading still enters the viewport when the editor appears.
      const observer = new IntersectionObserver(() => {
        this.root.toggleAttribute("data-controls-above", this.actions.getBoundingClientRect().top < headerHeight);
        sync();
      }, { root: document, rootMargin: `-${headerHeight}px 0px 0px`, threshold: [0, 1] });
      observer.observe(this.actions);
      observer.observe(required(this.root, ".editor-header", HTMLElement));
      compact.addEventListener("change", sync);
      jump.addEventListener("blur", sync);
      action.addEventListener("blur", sync);
      action.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && event.repeat) event.preventDefault();
      });
      action.addEventListener("click", () => {
        if (this.root.dataset.state === "loading") {
          this.stopButton.click();
          return;
        }
        const target = this.failure.hidden ? this.console : this.failure;
        target.focus({ preventScroll: true });
        target.scrollIntoView({ block: "start" });
      });
      sync();
    }
    jump?.addEventListener("click", () => {
      const target = this.actions.querySelector<HTMLButtonElement>("button:enabled") ?? this.actions;
      target.focus({ preventScroll: true });
      target.scrollIntoView({ block: "center" });
    });
    // Holding Enter on the shortcut must not also run or stop the program.
    this.actions.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && event.repeat) event.preventDefault();
    });
    this.runButton.addEventListener("click", () => {
      void this.run();
    });
    this.stopButton.addEventListener("click", () => this.stop());
    this.restoreButton.addEventListener("click", () => {
      const key = this.key();
      const source = this.editor.value;
      if (source !== exampleSource(this.example, this.language, this.device))
        this.resets.set(key, { source, position: this.position() });
      this.edits.delete(key);
      this.positions.delete(key);
      this.editor.focus({ preventScroll: true });
      this.render();
    });
    this.undoButton.addEventListener("click", () => this.undoReset());
    this.editor.addEventListener("input", () => {
      this.clearCopyFeedback();
      if (this.resets.delete(this.key())) this.syncReset();
      this.edits.set(this.key(), this.editor.value);
      this.syntax.paint(this.language);
      const previous = this.executedSource !== null && this.executedSource !== this.editor.value;
      if (this.provenance.hidden === previous) {
        this.provenance.hidden = !previous;
        this.syncExampleResult();
        this.syncEditorAction();
      }
    });
    this.editor.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey &&
        event.key.toLowerCase() === "z" && !this.busy && this.resets.has(this.key())) {
        event.preventDefault();
        if (!event.repeat) this.undoReset();
      }
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        if (!event.repeat) void this.run();
      }
    });
    for (const button of this.root.querySelectorAll<HTMLButtonElement>(
      "button[data-run-language]",
    )) {
      button.addEventListener("click", () => {
        const language = button.dataset.runLanguage === "javascript" ? "javascript" : "python";
        if (language === this.language) return;
        this.language = language;
        this.render();
      });
      button.addEventListener("keydown", (event) => {
        if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
        event.preventDefault();
        const language =
          event.key === "Home"
            ? "python"
            : event.key === "End"
              ? "javascript"
              : this.language === "python"
                ? "javascript"
                : "python";
        if (language !== this.language) {
          this.language = language;
          this.render();
        }
        this.root
          .querySelector<HTMLButtonElement>(`[data-run-language="${this.language}"]`)
          ?.focus();
      });
    }
    for (const button of this.root.querySelectorAll<HTMLButtonElement>("button[data-run-device]")) {
      button.addEventListener("click", () => {
        const device = button.dataset.runDevice === "webgpu" ? "webgpu" : "cpu";
        if (device === this.device) return;
        this.device = device;
        this.render();
      });
    }
    for (const button of this.root.querySelectorAll<HTMLButtonElement>("button[data-example]")) {
      // Cards stay focusable if the native chooser is opened before startup.
      button.removeAttribute("aria-disabled");
      button.addEventListener("click", () => {
        const example = examples.get(button.dataset.example ?? "");
        if (example && example !== this.example) {
          this.example = example;
          this.render();
        }
        const chooser = button.closest("details");
        if (chooser?.dataset.exampleChooser === "compact") {
          chooser.open = false;
          required(chooser, "summary", HTMLElement).focus();
        }
      });
    }
    this.copyButton.addEventListener(
      "click",
      async () => {
        this.clearCopyFeedback();
        const request = this.copyRequest;
        let copied;
        try {
          await navigator.clipboard.writeText(this.editor.value);
          copied = true;
        } catch {
          copied = false;
        }
        if (request !== this.copyRequest) return;
        this.copyButton.toggleAttribute("data-copied", copied);
        this.editorFeedback.textContent = copied ? "Code copied." : "Copy unavailable. Select code.";
        this.editorFeedback.hidden = false;
      },
    );
    const share = this.root.querySelector<HTMLButtonElement>("[data-copy-example]");
    if (share && this.linkFeedback) {
      const feedback = this.linkFeedback;
      share.addEventListener("click", async () => {
        this.clearCopyFeedback();
        const request = this.copyRequest;
        // Start with a clean URL so page parameters and edits never enter the link.
        const url = this.selectionUrl(new URL("/playground/", location.origin));
        let message;
        try {
          await navigator.clipboard.writeText(url.href);
          message = "Link copied. Your edits stay on this device.";
        } catch {
          message = `Copy unavailable. Select this link: ${url.href}`;
        }
        if (request === this.copyRequest) feedback.textContent = message;
      });
      share.disabled = false;
    }
    const link = this.continuation;
    const transfer = (event: MouseEvent) => {
      if (!link || event.defaultPrevented || !this.edits.has(this.key())) return;
      if (event.type === "auxclick" && event.button !== 1) return;
      try {
        const newTab = event.metaKey || event.ctrlKey || event.shiftKey || event.button === 1;
        const fragment = (newTab ? "#draft=tab-" : "#draft=") + crypto.randomUUID();
        const selection = this.key();
        const source = this.editor.value;
        if (newTab) offerDraft(fragment, selection, source);
        else sessionStorage.setItem(sourceKey, JSON.stringify({ fragment, selection, source }));
        link.hash = fragment;
        setTimeout(() => { link.hash = ""; }, 0);
      } catch {
        event.preventDefault();
        this.editorFeedback.textContent = "Copy your edits before opening Playground. Draft transfer is unavailable.";
        this.editorFeedback.hidden = false;
      }
    };
    link?.addEventListener("click", transfer);
    link?.addEventListener("auxclick", transfer);
    addEventListener("pagehide", () => this.stop(false));
    addEventListener("resize", () => this.syncExampleChooser());
  }

  private syncExampleChooser(): void {
    const chooser = this.root.querySelector<HTMLDetailsElement>("[data-example-chooser]");
    if (!chooser) return;
    const summary = required(chooser, "summary", HTMLElement);
    const mode = getComputedStyle(chooser).getPropertyValue("--tg-example-picker-mode").trim();
    // The native disclosure may already have been opened before this module loaded.
    if (mode === chooser.dataset.exampleChooser) return;
    chooser.dataset.exampleChooser = mode;
    const compact = mode === "compact";
    const hadFocus = chooser.contains(document.activeElement);
    chooser.open = !compact;
    if (hadFocus) {
      if (compact) summary.focus();
      else {
        const selected = chooser.querySelector<HTMLButtonElement>('[aria-pressed="true"]');
        const target = selected && !selected.disabled
          ? selected
          : !this.stopButton.disabled ? this.stopButton : this.console;
        target.focus();
      }
    }
  }

  private setBusy(busy: boolean, keepFocus = true): void {
    this.busy = busy;
    this.root.dataset.busy = String(busy);
    // A natively disabled button drops focus back to the page.
    if (keepFocus && document.activeElement === (busy ? this.runButton : this.stopButton))
      this.actions.focus({ preventScroll: true });
    this.runButton.disabled = busy;
    this.stopButton.disabled = !busy;
    this.restoreButton.disabled = busy;
    this.syncReset();
    this.editor.readOnly = busy;
    this.syncEditorAction();
    for (const control of this.root.querySelectorAll<HTMLButtonElement>(
      "button[data-run-language],button[data-run-device],button[data-example],button[data-copy-editor]",
    ))
      control.disabled = busy;
    this.root.querySelector("[role=tabpanel]")?.setAttribute("aria-busy", String(busy));
    if (!busy && this.pendingNavigation) {
      // Stop can immediately re-enter the busy state to release GPU resources.
      queueMicrotask(() => {
        if (this.busy) return;
        this.pendingNavigation?.();
        this.pendingNavigation = null;
      });
    }
  }

  private render(): void {
    const key = this.key();
    if (this.displayedKey && this.displayedKey !== key)
      this.positions.set(this.displayedKey, this.position());
    this.displayedKey = key;
    this.editor.value =
      this.edits.get(key) ?? exampleSource(this.example, this.language, this.device);
    this.editor.setAttribute(
      "aria-label",
      `${this.language === "python" ? "Python" : "JavaScript"} code`,
    );
    for (const button of this.root.querySelectorAll<HTMLButtonElement>(
      "button[data-run-language]",
    )) {
      const active = button.dataset.runLanguage === this.language;
      button.setAttribute("aria-selected", String(active));
      button.tabIndex = active ? 0 : -1;
      if (active)
        this.root.querySelector("[role=tabpanel]")?.setAttribute("aria-labelledby", button.id);
    }
    for (const button of this.root.querySelectorAll<HTMLButtonElement>("button[data-run-device]"))
      button.setAttribute("aria-pressed", String(button.dataset.runDevice === this.device));
    this.summary.reset(this.language, this.device);
    for (const button of this.root.querySelectorAll<HTMLButtonElement>("button[data-example]"))
      button.setAttribute("aria-pressed", String(button.dataset.example === this.example.id));
    for (const title of this.root.querySelectorAll("[data-example-title], [data-example-selection]"))
      title.textContent = this.example.title;
    const description = this.root.querySelector("[data-example-description]");
    const frontend = this.example[this.language];
    const explanation = "description" in frontend ? frontend.description : undefined;
    if (description) setInlineCode(description, explanation ?? this.example.description);
    const hint = this.root.querySelector("[data-example-hint]");
    if (hint) setInlineCode(hint, this.example.hint);
    const expected = this.root.querySelector("[data-expected-output]");
    if (expected) expected.textContent = this.example[this.language].expected;
    for (const diagram of this.root.querySelectorAll<HTMLElement>("[data-example-diagram]"))
      diagram.hidden = diagram.dataset.exampleDiagram !== this.example.id;
    for (const context of this.root.querySelectorAll<HTMLElement>("[data-context-language]"))
      context.hidden = context.dataset.contextLanguage !== this.language;
    const reference = this.root.querySelector<HTMLAnchorElement>("[data-example-reference]");
    if (reference) {
      if ("version" in this.example) {
        reference.href = `/changelog/${this.example.version}/`;
        reference.textContent = `v${this.example.version} release notes →`;
      } else {
        reference.href = "/" + this.example.reference.replace(/\.md$/, "/");
        reference.textContent = `${this.example.referenceLabel} →`;
      }
    }
    this.clearResult();
    this.status.textContent = this.continuation ? "Ready to run." : "";
    this.root.dataset.state = "idle";
    this.syncReset();
    this.syncEditorAction();
    this.syntax.paint(this.language);
    const position = this.positions.get(key);
    this.editor.setSelectionRange(position?.start ?? 0, position?.end ?? 0, position?.direction);
    this.editor.scrollTop = position?.scrollTop ?? 0;
    this.rememberSelection();
  }

  private selectionUrl(url: URL): URL {
    url.searchParams.set("example", this.example.id);
    url.searchParams.set("language", this.language);
    url.searchParams.set("device", this.device);
    return url;
  }

  private rememberSelection(): void {
    if (this.continuation) {
      this.continuation.href = this.selectionUrl(new URL("/playground/", location.origin)).href;
      return;
    }
    const url = this.selectionUrl(new URL(location.href));
    if (url.hash.startsWith("#draft=")) url.hash = "";
    if (url.href === location.href) return;
    try {
      history.replaceState(history.state, "", url);
    } catch {
      this.status.textContent = "Selection changed, but the address could not be updated.";
    }
  }

  private syncExampleResult(): void {
    const original = this.root.dataset.state === "complete" &&
      this.editor.value === this.executedSource &&
      this.executedSource === exampleSource(this.example, this.language, this.device) &&
      !this.output.querySelector(".output-warning") &&
      this.output.textContent.trim() === this.example[this.language].expected;
    if (this.gradientPlot) this.gradientPlot.hidden = !original || this.example.id !== "first-gradient";
    if (this.example.id === "matrix-products" && "diagram" in this.example && original)
      this.output.dispatchEvent(new CustomEvent("matrix-result", { detail: this.example.diagram.terms }));
    for (const button of this.console.querySelectorAll<HTMLButtonElement>(".run-output button, [data-product]"))
      button.disabled = !original;
  }

  private clearResult(): void {
    this.clearCopyFeedback();
    this.output.textContent = "";
    this.output.hidden = false;
    const matrices = this.root.querySelector<HTMLElement>(".matrix-view");
    if (matrices) {
      matrices.replaceChildren();
      matrices.hidden = true;
      required(this.root, "[data-raw-output]", HTMLButtonElement).hidden = true;
    }
    this.outputNotice.textContent = "";
    this.details.textContent = "";
    this.executedSource = null;
    if (this.gradientPlot) this.gradientPlot.hidden = true;
    this.provenance.hidden = true;
    this.failure.hidden = true;
    this.errorSummary.textContent = "";
    this.errorDetails.textContent = "";
    this.errorDisclosure.open = false;
    this.console.scrollTop = 0;
  }

  private showFailure(text: string): void {
    this.errorSummary.textContent = failureSummary(text);
    this.errorDetails.textContent = text;
    this.failure.hidden = false;
  }

  private retire(keepFocus = true): void {
    if (this.port) {
      this.port.onmessage = null;
      this.port.onmessageerror = null;
      this.port.close();
      this.port = null;
    }
    if (this.worker) {
      this.worker.onerror = null;
      this.worker.onmessageerror = null;
      this.worker.terminate();
      this.worker = null;
    }
    this.setBusy(false, keepFocus);
  }

  private stop(announce = true): void {
    if (!this.busy) return;
    const generation = ++this.generation;
    const lease = this.lease;
    this.lease = null;
    this.retire(announce);
    this.root.dataset.state = "stopped";
    this.syncEditorAction();
    this.summary.finish("stopped", performance.now() - this.started);
    this.details.textContent =
      "The running environment was discarded; completion of interrupted work is unconfirmed.";
    if (announce) this.status.textContent = "Stopped. Next run starts fresh.";
    if (lease) {
      this.setBusy(true);
      this.stopButton.disabled = true;
      void lease.close().then(
        () => {
          if (generation === this.generation) {
            this.summary.updateGpu(lease.diagnostics());
            this.setBusy(false);
          }
        },
        (error: unknown) => {
          if (generation === this.generation) {
            this.summary.updateGpu(lease.diagnostics());
            this.showFailure("GPU cleanup failed: " + String(error));
            this.setBusy(false);
          }
        },
      );
    }
  }

  private message(data: HostMessage): void {
    if (this.finishing) return;
    if (data.kind === "stage") {
      this.status.textContent = data.text;
      return;
    }
    if (data.kind === "resources") {
      if (data.data.language !== this.language || data.data.device !== this.device) {
        void this.finish({ kind: "failure", text: "Mismatched playground observations." });
        return;
      }
      const gpu = this.lease?.diagnostics();
      this.summary.update(gpu ? { ...data.data, gpuAcquired: true, gpu } : data.data);
      return;
    }
    if (data.kind === "output" || data.kind === "output-limit") {
      const line = document.createElement("span");
      line.textContent = data.text;
      if (data.kind === "output-limit" || ["stderr", "error", "warn"].includes(data.stream))
        line.className = "output-warning";
      this.output.append(line);
      return;
    }
    void this.finish(data);
  }

  private async finish(data: Extract<HostMessage, { kind: "done" | "failure" }>): Promise<void> {
    if (this.finishing) return;
    this.finishing = true;
    const generation = this.generation;
    let failure = data.kind === "failure" ? data.text : null;
    try {
      await this.lease?.close();
    } catch (error) {
      failure = (failure ? failure + "\n" : "") + "GPU cleanup failed: " + String(error);
    }
    if (generation !== this.generation) return;
    if (this.lease) this.summary.updateGpu(this.lease.diagnostics());
    this.lease = null;
    this.root.dataset.state = failure === null ? "complete" : "error";
    this.syncExampleResult();
    if (this.gradientPlot instanceof HTMLDetailsElement && !this.gradientPlot.hidden) {
      this.gradientPlot.open = this.root.querySelector("[data-example-chooser]")?.getAttribute("data-example-chooser") === "wide";
      this.gradientPlot.dispatchEvent(new Event("descent-start"));
    } else if (this.gradientPlot && !this.gradientPlot.hidden) {
      // Only the verified original vector has a one-to-one mapping to the plot.
      // Keep every character printed by the program, including spacing and line breaks.
      const plot = this.gradientPlot;
      const choices = plot.querySelectorAll<HTMLInputElement>("input[type=radio]");
      const parts = this.output.textContent.split(/(-?\d+(?:\.\d+)?)/);
      this.output.replaceChildren(...parts.map((part, index) => {
        if (index % 2 === 0) return part;
        const value = document.createElement("span");
        const choice = choices[(index - 1) / 2];
        const slope = document.createElement("button");
        slope.textContent = part;
        slope.type = "button";
        slope.setAttribute("aria-label", `Explore slope ${part}`);
        slope.addEventListener("click", () => {
          plot.closest("details")!.open = true;
          choice.checked = true;
          choice.focus({ preventScroll: true });
          plot.scrollIntoView({ block: "nearest" });
        });
        value.append(slope);
        return value;
      }));
    }
    this.summary.finish(failure === null ? "complete" : "error", performance.now() - this.started);
    this.status.textContent =
      failure === null ? "Finished." : "Could not finish. Check the output.";
    if (failure === null)
      this.outputNotice.textContent = this.output.hasChildNodes() ? " Output ready." : " No output.";
    this.details.textContent =
      failure === null
        ? ""
        : "The run failed. A numerical result above does not mean the whole run succeeded.";
    if (failure !== null) this.showFailure(failure);
    this.retire();
  }

  private async run(): Promise<void> {
    if (this.busy) return;
    const generation = ++this.generation;
    const source = this.editor.value;
    this.finishing = false;
    this.started = performance.now();
    this.summary.reset(this.language, this.device);
    this.summary.running();
    this.clearResult();
    this.executedSource = source;
    this.root.dataset.state = "loading";
    this.status.textContent = "Starting a fresh environment…";
    this.setBusy(true);
    let pendingPort: MessagePort | null = null;
    try {
      if (!this.root.dataset.workerUrl) throw new Error("The playground worker URL is missing.");
      if (this.device === "webgpu" && (!isSecureContext || !("gpu" in navigator)))
        throw new Error("GPU support is unavailable in this browser. Choose CPU to run here.");
      let controller;
      if (this.device === "webgpu" && this.language === "python") {
        if (!crossOriginIsolated || typeof SharedArrayBuffer === "undefined")
          throw new Error(
            "Python GPU mode needs a page served with cross-origin isolation. This page does not provide it here. Choose CPU to run this example.",
          );
        this.status.textContent = "Preparing GPU…";
        this.lease = new GpuLease();
        controller = await this.lease.acquire(this.root.dataset.runtimeBase ?? "");
        if (generation !== this.generation) return;
        this.summary.updateGpu(controller.diagnostics());
      }
      const worker = new Worker(this.root.dataset.workerUrl, {
        type: "module",
        name: "Tabgrad playground",
      });
      this.worker = worker;
      const channel = new MessageChannel();
      this.port = channel.port1;
      pendingPort = channel.port2;
      this.port.onmessage = ({ data }: MessageEvent<unknown>) => {
        if (generation !== this.generation || this.worker !== worker) return;
        if (!isHostMessage(data)) {
          void this.finish({ kind: "failure", text: "Invalid playground response." });
          return;
        }
        this.message(data);
      };
      worker.onerror = (event) => {
        if (generation === this.generation) {
          event.preventDefault();
          void this.finish({ kind: "failure", text: event.message || "Worker failed to load." });
        }
      };
      this.port.onmessageerror = () => {
        if (generation === this.generation)
          void this.finish({ kind: "failure", text: "Could not read the worker response." });
      };
      worker.postMessage(
        {
          language: this.language,
          device: this.device,
          source,
          port: pendingPort,
          runtimeBase: this.root.dataset.runtimeBase,
          pyodideBase: this.root.dataset.pyodideBase,
          ...(controller ? { webgpu: controller.connection } : {}),
        },
        [pendingPort, ...(controller?.transferables ?? [])],
      );
      pendingPort = null;
    } catch (error) {
      pendingPort?.close();
      if (generation === this.generation)
        await this.finish({ kind: "failure", text: String(error) });
    }
  }
}

async function initialize(root: HTMLElement): Promise<void> {
  try {
    await new Runner(root).start();
  } catch (error) {
    const status = root.querySelector(".run-status");
    if (status) status.textContent = `Playground could not initialize: ${String(error)}`;
  }
}

for (const root of document.querySelectorAll<HTMLElement>("[data-runner]")) void initialize(root);
