export function mountDesignerTour() {
  const byId = (id) => document.getElementById(id);
  const open = byId("open-designer-tour");
  const tour = byId("designer-tour");
  const drawer = byId("designer-editor-drawer");
  const home = tour.parentNode;
  const title = byId("designer-tour-title");
  const progress = byId("designer-tour-progress");
  const copy = byId("designer-tour-copy");
  const back = byId("previous-designer-tour-step");
  const next = byId("next-designer-tour-step");
  const steps = [...document.querySelectorAll("template[data-designer-tour-step]")];
  let index = 0;
  let highlighted = null;

  function findTarget() {
    const scope = drawer.open ? drawer : document;
    for (const selector of steps[index].dataset.targets.split("|")) {
      const target = [...scope.querySelectorAll(selector)].find((element) => element.getClientRects().length);
      if (target) return target;
    }
    return null;
  }

  function updateHighlight(target = tour.hidden ? null : findTarget()) {
    highlighted?.classList.remove("designer-tour-target");
    highlighted = target;
    highlighted?.classList.add("designer-tour-target");
  }

  function placeTour() {
    const inDrawer = drawer.open && !tour.hidden;
    const host = inDrawer ? drawer : home;
    drawer.classList.toggle("designer-drawer-with-tour", inDrawer);
    if (tour.parentNode !== host) host.append(tour);
    updateHighlight();
    if (inDrawer) scrollToHighlight();
  }

  function scrollToHighlight() {
    highlighted?.scrollIntoView({ block: "center", inline: "nearest" });
  }

  function renderStep() {
    const { dataset, content } = steps[index];
    title.textContent = dataset.title;
    progress.textContent = `Step ${index + 1} of ${steps.length}`;
    copy.replaceChildren(content.cloneNode(true));
    copy.scrollTop = 0;
    back.disabled = index === 0;
    next.textContent = index === steps.length - 1 ? "Done" : "Next";
    goToStep();
  }

  function closeTour() {
    tour.hidden = true;
    open.setAttribute("aria-expanded", "false");
    document.body.classList.remove("designer-tour-open");
    placeTour();
    const returnFocus = drawer.open ? drawer.querySelector(".designer-drawer-close") : open;
    returnFocus?.focus({ preventScroll: true });
  }

  function goToStep() {
    if (tour.hidden) return;
    const target = findTarget();
    if (!target && drawer.open) {
      drawer.addEventListener("close", goToStep, { once: true });
      drawer.close();
      return;
    }
    updateHighlight(target);
    scrollToHighlight();
    title.focus({ preventScroll: true });
  }

  open.addEventListener("click", () => {
    if (!tour.hidden) { closeTour(); return; }
    index = 0;
    tour.hidden = false;
    open.setAttribute("aria-expanded", "true");
    document.body.classList.add("designer-tour-open");
    placeTour();
    renderStep();
  });
  byId("close-designer-tour").addEventListener("click", closeTour);
  back.addEventListener("click", () => {
    if (index > 0) { index--; renderStep(); }
  });
  next.addEventListener("click", () => {
    if (index === steps.length - 1) { closeTour(); return; }
    index++;
    renderStep();
  });
  tour.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeTour();
    }
  });

  new MutationObserver(placeTour).observe(drawer, { attributes: true, attributeFilter: ["open"] });
  const controlsObserver = new MutationObserver(() => {
    const targetWasMissing = !highlighted;
    updateHighlight();
    if (targetWasMissing) scrollToHighlight();
  });
  for (const id of ["node-palette", "node-inspector"]) {
    controlsObserver.observe(byId(id), { childList: true });
  }
  window.addEventListener("resize", () => updateHighlight());
}
