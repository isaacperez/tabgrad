import type { SearchResult } from "@pagefind/default-ui";

// Keep Pagefind's ranked results and pagination intact. Collapse only loaded
// editions of the same document, retaining each version's own section URLs.
export function groupEditions(root: HTMLElement, preferred: string) {
  const groups = new Map<string, HTMLAnchorElement[]>();
  for (const link of root.querySelectorAll<HTMLAnchorElement>(".pagefind-ui__result-inner > .pagefind-ui__result-title > a")) {
    const match = /^\/docs\/(\d+\.\d+\.\d+)\/(.*)$/.exec(link.pathname);
    if (!match) continue;
    const group = groups.get(match[2]) ?? [];
    if (match[1] === preferred) group.unshift(link);
    else group.push(link);
    groups.set(match[2], group);
  }
  for (const [first, ...others] of groups.values()) {
    const owner = first.closest(".pagefind-ui__result-inner")!;
    const previous = owner.querySelector("details.search-editions");
    if (!others.length) {
      previous?.remove();
      continue;
    }
    const editions = document.createElement("details");
    editions.className = "search-editions disclosure";
    const summary = document.createElement("summary");
    summary.textContent = `Other matching versions (${others.length})`;
    editions.append(summary);
    for (const link of others) {
      const item = link.closest<HTMLElement>(".pagefind-ui__result")!;
      item.querySelector(".search-editions")?.remove();
      const row = document.createElement("div");
      for (const target of item.querySelectorAll<HTMLAnchorElement>(".pagefind-ui__result-link")) {
        const anchor = document.createElement("a");
        anchor.href = target.href;
        anchor.textContent = target === link ? "v" + link.pathname.split("/")[2] : target.textContent;
        row.append(anchor);
      }
      editions.append(row);
      item.dataset.grouped = "";
    }
    if (previous) {
      // Pagination can append more results while the reader is browsing a group.
      editions.open = previous.hasAttribute("open");
      if (previous.isEqualNode(editions)) continue;
      const focused = previous.contains(document.activeElement) ? document.activeElement : null;
      previous.replaceWith(editions);
      if (focused) {
        const target = [...editions.querySelectorAll("a")].find(a => a.href === focused.getAttribute("href"));
        (target ?? summary).focus({ preventScroll: true });
      }
    } else owner.append(editions);
  }
}

export function formatResult(result: SearchResult, scope: string): SearchResult {
  // Pagefind can reuse cached fragments. Format a view without modifying the index data.
  const [first, ...sections] = result.sub_results;
  const matchesTitle = first?.title === result.meta.title && first.url.startsWith(result.url + "#");
  const path = new URL(result.url, location.origin).pathname;
  const version = /^\/docs\/(\d+\.\d+\.\d+)\//.exec(path)?.[1];
  const meta = { ...result.meta };
  if (version && version !== scope && !meta.title.startsWith(`v${version} · `))
    meta.title = `v${version} · ${meta.title}`;
  return {
    ...result,
    meta,
    sub_results: matchesTitle ? [{ ...first, url: result.url }, ...sections] : result.sub_results,
  };
}
