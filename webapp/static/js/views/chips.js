// Chip gallery: filterable grid of generated chips with box overlays.
// Clicking a chip opens the bounding-box editor; the current filtered id
// list is stashed in sessionStorage so the editor can offer prev/next.

import { api } from "../api.js";
import { el, toast, fmt, classColor, debounce } from "../ui.js";

const PER_PAGE = 60;

export async function render(root, pid) {
  const { summary } = await api.project(pid);
  const filters = { split: "", kind: "", class_id: "", augmented: false, q: "" };
  let page = 1;
  let total = 0;
  const loadedIds = [];

  const grid = el("div", { class: "chip-grid" });
  const countLabel = el("span", { class: "muted", style: "font-size:13px" });
  const moreBtn = el("button", { class: "btn ghost", onclick: () => load(page + 1) }, "Load more");
  const moreWrap = el("div", { class: "loadmore" }, moreBtn);

  function chipCard(item) {
    const boxes = (item.boxes || []).map((b) => {
      const [xc, yc, w, h] = b.bbox;
      return el("div", {
        class: "bx",
        style: `left:${(xc - w / 2) * 100}%;top:${(yc - h / 2) * 100}%;` +
               `width:${w * 100}%;height:${h * 100}%;` +
               `border-color:${classColor(b.class_id)}`,
      });
    });
    return el("div", {
      class: "chip-card",
      onclick: () => {
        sessionStorage.setItem(`odeon:chips:${pid}`, JSON.stringify(loadedIds));
        location.hash = `#/p/${pid}/edit/${encodeURIComponent(item.chip_id)}`;
      },
    },
      el("div", { class: "thumb" },
        el("img", { src: api.chipImageUrl(pid, item.chip_id, true), loading: "lazy", alt: item.chip_id }),
        boxes),
      el("div", { class: "meta" },
        el("div", { class: "id", title: item.chip_id }, item.chip_id),
        el("div", { class: "row" },
          el("span", { class: "badge" }, item.split),
          el("span", { class: `badge ${item.kind}` },
            item.kind === "pos" ? `${item.n_boxes} box${item.n_boxes === 1 ? "" : "es"}` : "background"),
          item.augmented_from ? el("span", { class: "badge aug" }, "aug") : null)));
  }

  async function load(toPage) {
    try {
      const params = { page: toPage, per_page: PER_PAGE };
      if (filters.split) params.split = filters.split;
      if (filters.kind) params.kind = filters.kind;
      if (filters.class_id !== "") params.class_id = filters.class_id;
      if (filters.augmented) params.augmented = true;
      if (filters.q) params.q = filters.q;
      const data = await api.chips(pid, params);
      if (toPage === 1) { grid.replaceChildren(); loadedIds.length = 0; }
      page = toPage;
      total = data.total;
      for (const item of data.items) {
        loadedIds.push(item.chip_id);
        grid.append(chipCard(item));
      }
      countLabel.textContent = `${fmt(loadedIds.length)} of ${fmt(total)} chips`;
      moreWrap.style.display = loadedIds.length < total ? "" : "none";
      if (!total) {
        grid.replaceChildren(el("div", { class: "empty", style: "grid-column:1/-1" },
          el("h3", {}, "No chips match"),
          el("p", {}, "Try clearing a filter.")));
      }
    } catch (e) { toast(e.message, "err"); }
  }

  const refresh = () => load(1);
  const select = (label, options, onchange) => el("div", {},
    el("label", { class: "lbl" }, label),
    el("select", { class: "field", onchange }, options.map(([value, text]) =>
      el("option", { value }, text))));

  const filterbar = el("div", { class: "filterbar" },
    select("Split", [["", "All splits"], ["train", "Train"], ["val", "Validation"], ["test", "Test"]],
      (e) => { filters.split = e.target.value; refresh(); }),
    select("Content", [["", "All chips"], ["pos", "With features"], ["neg", "Background"]],
      (e) => { filters.kind = e.target.value; refresh(); }),
    select("Class", [["", "All classes"],
        ...summary.classes.map((c) => [String(c.class_id), c.class_name])],
      (e) => { filters.class_id = e.target.value; refresh(); }),
    el("div", {},
      el("label", { class: "lbl" }, "Search id"),
      el("input", {
        class: "field", placeholder: "chip id…", style: "width:160px",
        oninput: debounce((e) => { filters.q = e.target.value; refresh(); }, 300),
      })),
    el("label", { class: "row", style: "gap:7px;font-size:13px;color:var(--muted);cursor:pointer;padding-bottom:8px" },
      el("input", { type: "checkbox", onchange: (e) => { filters.augmented = e.target.checked; refresh(); } }),
      "include augmented"),
    el("span", { class: "spacer" }),
    countLabel);

  root.append(
    el("div", { class: "page-head" },
      el("h2", {}, "Review chips"),
      el("p", {}, "Every chip in the prepared dataset, with its bounding " +
        "boxes. Click a chip to inspect and edit its boxes.")),
    filterbar, grid, moreWrap);

  await load(1);
}
