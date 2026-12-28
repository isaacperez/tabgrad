const matrix = document.querySelector("[data-operation-compatibility]");
const form = matrix?.querySelector("[data-operation-filters]");
const search = form?.querySelector("[data-operation-search]");
const dtype = form?.querySelector("[data-operation-dtype]");
const status = matrix?.querySelector("[data-operation-count]");

if (matrix && form && search && dtype && status) {
  const rows = [...matrix.querySelectorAll("[data-operation-row]")];
  const modules = [...matrix.querySelectorAll("[data-operation-module]")];
  const moduleLinks = [...matrix.querySelectorAll("[data-operation-link]")];
  function filterButton(label) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", () => {
      form.scrollIntoView({ block: "start" });
      search.focus({ preventScroll: true });
    });
    return button;
  }
  const shortcut = filterButton("Find an operation ↓");
  shortcut.className = "operation-jump";
  document.querySelector(".sl-markdown-content .level-h1").after(shortcut);
  const returns = modules.map(module => {
    const jump = filterButton("Filters ↑");
    jump.className = "operation-jump";
    module.querySelector("h3").after(jump);
    const back = filterButton("Back to filters ↑");
    back.className = "operation-return";
    module.append(back);
    return back;
  });

  function update() {
    const query = search.value.trim().toLowerCase();
    const type = dtype.value;
    let matches = 0;
    for (const row of rows) {
      row.hidden = !row.dataset.names?.toLowerCase().includes(query)
        || (type !== "" && !row.dataset.dtypes?.split(" ").includes(type));
      if (!row.hidden) matches++;
    }
    for (const module of modules) module.hidden = !module.querySelector("[data-operation-row]:not([hidden])");
    for (const link of moduleLinks) link.hidden = !modules.some(module => module.id === link.dataset.operationLink && !module.hidden);
    const count = Number(Boolean(query)) + Number(Boolean(type));
    const active = count === 1 ? "1 active filter" : `${count} active filters`;
    for (const button of returns) button.textContent = count ? `${active} · Back to filters ↑` : "Back to filters ↑";
    status.textContent = matches === 0 ? `${active} · No matching operations. Try another name or dtype.`
      : count ? `${active} · ${matches} matching operation${matches === 1 ? "" : "s"}` : "";
  }

  form.addEventListener("submit", event => event.preventDefault());
  form.addEventListener("input", update);
  form.hidden = false;
  update();
}
