for (const trigger of document.querySelectorAll<HTMLButtonElement>(
  ".site-menu-toggle, .docs-menu-toggle",
)) {
  const menu = trigger.popoverTargetElement;
  if (!(menu instanceof HTMLElement)) continue;

  // A change in text size can hide the trigger without resizing the window.
  new ResizeObserver(() => {
    if (menu.matches(":popover-open") && getComputedStyle(trigger).display === "none")
      menu.hidePopover();
  }).observe(trigger);

  document.addEventListener("focusin", ({ target }) => {
    if (menu.matches(":popover-open") && target instanceof Node &&
        !trigger.contains(target) && !menu.contains(target))
      menu.hidePopover();
  });
}
