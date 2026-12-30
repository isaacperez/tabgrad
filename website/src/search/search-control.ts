import type { PagefindUI } from "@pagefind/default-ui";

class VersionedSearch extends HTMLElement {
  #dialog: HTMLDialogElement;
  #status: HTMLElement;
  #scope: HTMLSelectElement;
  #ui: PagefindUI | undefined;
  #initialization: Promise<void> | undefined;
  #groupEditions?: typeof import("./search-results").groupEditions;
  #editions = new MutationObserver(() => this.#updateEditions());

  constructor() {
    super();
    this.#dialog = this.querySelector("dialog")!;
    this.#status = this.querySelector("[data-search-status]")!;
    this.#scope = this.querySelector("[data-search-scope]")!;
    for (const opener of document.querySelectorAll<HTMLButtonElement>("site-search [data-open-modal], [data-recovery-search]")) {
      opener.hidden = false;
      opener.addEventListener("click", () => {
        // The native dialog restores the focused control, including a shortcut's origin.
        opener.focus({ preventScroll: true });
        this.#show();
      });
    }
    this.querySelector("[data-close-modal]")!.addEventListener("click", () => this.#dialog.close());
    this.#scope.addEventListener("change", () => this.#filter());
    this.#dialog.addEventListener("close", () => {
      document.body.removeAttribute("data-search-modal-open");
    });
    this.#dialog.addEventListener("click", event => {
      if (event.target === this.#dialog || event.target instanceof Element && event.target.closest("a")) this.#dialog.close();
    });
    window.addEventListener("keydown", this.#shortcut);
  }

  disconnectedCallback(): void {
    this.#editions.disconnect();
    window.removeEventListener("keydown", this.#shortcut);
    this.#ui?.destroy();
  }

  #shortcut = (event: KeyboardEvent): void => {
    if (!(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "k") return;
    event.preventDefault();
    if (event.repeat) return;
    if (this.#dialog.open) this.#dialog.close();
    else this.#show();
  };

  #show(): void {
    const origin = document.activeElement;
    // The modal dismisses the popover. Return to its visible trigger on close.
    const menu = origin?.closest(":popover-open");
    if (menu) {
      for (const trigger of document.querySelectorAll<HTMLButtonElement>("button[popovertarget]")) {
        if (trigger.popoverTargetElement === menu) trigger.focus({ preventScroll: true });
      }
    }
    if (origin instanceof HTMLTextAreaElement) {
      // Chromium can reset the caret when the Close button restores focus.
      const { selectionStart, selectionEnd, selectionDirection } = origin;
      const restore = () => origin.setSelectionRange(selectionStart, selectionEnd, selectionDirection);
      origin.addEventListener("focus", restore, { once: true });
      this.#dialog.addEventListener("close", () => origin.removeEventListener("focus", restore), { once: true });
    }
    this.#dialog.showModal();
    document.body.setAttribute("data-search-modal-open", "true");
    this.#initialization ??= this.#prepare();
    this.querySelector<HTMLInputElement>("input")?.focus();
  }

  #filter(): void {
    const scope = this.#scope.value;
    this.#updateEditions();
    this.#ui?.triggerFilters({ scope: scope ? [scope] : [] });
  }

  #updateEditions(): void {
    this.#editions.disconnect();
    const root = this.querySelector<HTMLElement>("#starlight__search")!;
    for (const item of root.querySelectorAll("[data-grouped]")) item.removeAttribute("data-grouped");
    if (this.#scope.value) {
      for (const group of root.querySelectorAll(".search-editions")) group.remove();
      return;
    }
    this.#groupEditions?.(root, this.#scope.dataset.preferred!);
    this.#editions.observe(root, { subtree: true, childList: true, attributeFilter: ["href"] });
  }

  async #prepare(): Promise<void> {
    try {
      // Astro promotes ordinary CSS imports to the initial page, even here.
      const [{ PagefindUI }, { default: css }, results] = await Promise.all([
        import("@pagefind/default-ui"), import("../styles/search.css?inline"), import("./search-results"),
      ]);
      if (!this.isConnected) return;
      this.#groupEditions = results.groupEditions;
      const style = document.createElement("style");
      style.textContent = css;
      this.prepend(style);
      this.#ui = new PagefindUI({ element: "#starlight__search", bundlePath: "/pagefind/", showImages: false,
        showSubResults: true, processResult: result => results.formatResult(result, this.#scope.value) });
      this.#filter();
      this.#status.hidden = true;
      if (this.#dialog.open && document.activeElement === this.querySelector("[data-close-modal]"))
        this.querySelector<HTMLInputElement>("input")?.focus();
    } catch (error) {
      this.#status.textContent = "Search could not load. Reload the page to try again.";
      console.error("Search initialization failed", error);
    }
  }
}

if (!customElements.get("site-search")) customElements.define("site-search", VersionedSearch);
