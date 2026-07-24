// Attribute labeling: grid of context-padded feature crops with tri-state
// toggles (unknown / absent / present) per attribute, plus a keyboard-first
// lightbox. Values save immediately into the dataset manifest — the same
// labels MA training reads (blank = unknown = masked out of the loss).

import { api } from "../api.js";
import { el, toast, fmt } from "../ui.js";

const PER_PAGE = 48;
const STATES = [[null, "–", "unknown"], [0, "0", "absent"], [1, "1", "present"]];

export async function render(root, pid) {
  const { summary } = await api.project(pid);
  let attributes = summary.attributes;
  const progress = JSON.parse(JSON.stringify(summary.attribute_progress || {}));
  const nFeatures = summary.n_features || 0;

  const filters = { class_id: "", attr: "", value: "" };
  let margin = 0.5;
  let page = 1, total = 0, items = [];
  let lightboxIdx = -1;

  const grid = el("div", { class: "feat-grid" });
  const pager = el("div", { class: "pager" });
  const progressStrip = el("div", { class: "row wrap", style: "gap:8px;margin-bottom:16px" });
  const overlay = el("div");

  // ── Saving ─────────────────────────────────────────────────────────────
  async function setValue(feature, name, value) {
    const previous = feature.attributes[name];
    if (previous === value) return;
    feature.attributes[name] = value;      // optimistic
    refreshFeatureUI(feature);
    try {
      await api.setAttributes(pid, feature.feature_id, { [name]: value });
      const p = progress[name] || (progress[name] = { labeled: 0, positive: 0 });
      p.labeled += (value !== null) - (previous !== null);
      p.positive += (value === 1) - (previous === 1);
      renderProgress();
    } catch (e) {
      feature.attributes[name] = previous;
      refreshFeatureUI(feature);
      toast(e.message, "err");
    }
  }

  // ── Small components ───────────────────────────────────────────────────
  function triControl(feature, name) {
    const value = feature.attributes[name];
    return el("span", { class: "tri" },
      STATES.map(([v, label, title]) => el("button", {
        class: value === v ? `on-${v === null ? "null" : v}` : "",
        title, onclick: (e) => { e.stopPropagation(); setValue(feature, name, v); },
      }, label)));
  }

  function attrRows(feature, withKeys = false) {
    if (!attributes.length)
      return [el("p", { class: "faint", style: "font-size:12.5px" }, "No attributes defined yet.")];
    return attributes.map((name, i) => el("div", { class: "attr-row" },
      withKeys && i < 9 ? el("span", { class: "key" }, String(i + 1)) : null,
      el("span", { class: "name", title: name }, name),
      triControl(feature, name)));
  }

  const cardBodies = {};    // feature_id -> attr-rows container (for refresh)

  function featureCard(feature, index) {
    const body = el("div", {}, attrRows(feature));
    cardBodies[feature.feature_id] = body;
    return el("div", { class: "card feat-card" },
      el("div", { class: "crop", onclick: () => openLightbox(index) },
        el("img", { src: api.cropUrl(pid, feature.feature_id, margin), loading: "lazy",
                    alt: `feature ${feature.feature_id}` })),
      el("div", { class: "body" },
        el("div", { class: "title" },
          el("b", {}, feature.class_name),
          el("span", { class: "faint", style: "font-size:11.5px" }, `#${feature.feature_id}`),
          el("span", { class: "spacer" }),
          el("span", { class: "badge" }, feature.split)),
        body));
  }

  function refreshFeatureUI(feature) {
    const body = cardBodies[feature.feature_id];
    if (body) body.replaceChildren(...attrRows(feature));
    if (lightboxIdx >= 0 && items[lightboxIdx]?.feature_id === feature.feature_id)
      renderLightbox();
  }

  function renderProgress() {
    progressStrip.replaceChildren(
      ...attributes.map((name) => {
        const p = progress[name] || { labeled: 0, positive: 0 };
        return el("span", { class: "badge", title: `${p.positive} marked present` },
          `${name}: ${fmt(p.labeled)}/${fmt(nFeatures)}`);
      }));
  }

  // ── Lightbox ───────────────────────────────────────────────────────────
  function openLightbox(index) { lightboxIdx = index; renderLightbox(); }
  function closeLightbox() { lightboxIdx = -1; overlay.replaceChildren(); }

  function renderLightbox() {
    const feature = items[lightboxIdx];
    if (!feature) { closeLightbox(); return; }
    overlay.replaceChildren(
      el("div", { class: "lightbox", onclick: (e) => { if (e.target === e.currentTarget) closeLightbox(); } },
        el("div", { class: "panel" },
          el("div", { class: "img-side" },
            el("img", { src: api.cropUrl(pid, feature.feature_id, margin), alt: "" })),
          el("div", { class: "info-side" },
            el("div", { class: "row" },
              el("h3", { style: "font-size:19px" }, feature.class_name),
              el("span", { class: "faint" }, `#${feature.feature_id}`),
              el("span", { class: "spacer" }),
              el("button", { class: "btn ghost small", onclick: closeLightbox }, "Close")),
            el("p", { class: "muted", style: "font-size:12.5px" },
              `chip ${feature.chip_id} · ${feature.split} split`),
            el("div", { style: "height:8px" }),
            attrRows(feature, true),
            el("div", { style: "height:14px" }),
            el("div", { class: "row" },
              el("button", { class: "btn ghost small", disabled: lightboxIdx <= 0 ? "" : null,
                onclick: () => openLightbox(lightboxIdx - 1) }, "← Prev"),
              el("button", { class: "btn ghost small", disabled: lightboxIdx >= items.length - 1 ? "" : null,
                onclick: () => openLightbox(lightboxIdx + 1) }, "Next →"),
              el("span", { class: "spacer" }),
              el("span", { class: "faint", style: "font-size:12px" },
                `${lightboxIdx + 1} / ${items.length}`)),
            el("p", { class: "faint", style: "font-size:11.5px;margin-top:14px" },
              "Keys: 1-9 cycle an attribute · ← → next feature · Esc close")))));
  }

  function onKeyDown(e) {
    if (lightboxIdx < 0) return;
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "SELECT") return;
    if (e.key === "Escape") closeLightbox();
    else if (e.key === "ArrowLeft" && lightboxIdx > 0) openLightbox(lightboxIdx - 1);
    else if (e.key === "ArrowRight" && lightboxIdx < items.length - 1) openLightbox(lightboxIdx + 1);
    else if (/^[1-9]$/.test(e.key)) {
      const name = attributes[Number(e.key) - 1];
      if (!name) return;
      const feature = items[lightboxIdx];
      const cycle = { null: 1, 1: 0, 0: null };   // unknown → present → absent
      setValue(feature, name, cycle[String(feature.attributes[name])]);
    }
  }
  window.addEventListener("keydown", onKeyDown);

  // ── Data loading + filter bar ──────────────────────────────────────────
  async function load(toPage) {
    try {
      const params = { page: toPage, per_page: PER_PAGE };
      if (filters.class_id !== "") params.class_id = filters.class_id;
      if (filters.attr) { params.attr = filters.attr; if (filters.value) params.value = filters.value; }
      const data = await api.features(pid, params);
      page = toPage; total = data.total; items = data.items;
      attributes = data.attributes;
      grid.replaceChildren(...(items.length
        ? items.map((feature, i) => featureCard(feature, i))
        : [el("div", { class: "empty", style: "grid-column:1/-1" },
            el("h3", {}, "No features match"),
            el("p", {}, attributes.length
              ? "Try clearing a filter."
              : "Add an attribute below to start labeling."))]));
      const pages = Math.max(1, Math.ceil(total / PER_PAGE));
      pager.replaceChildren(
        el("button", { class: "btn ghost small", disabled: page <= 1 ? "" : null,
          onclick: () => load(page - 1) }, "← Prev"),
        el("span", {}, `Page ${page} of ${pages} · ${fmt(total)} features`),
        el("button", { class: "btn ghost small", disabled: page >= pages ? "" : null,
          onclick: () => load(page + 1) }, "Next →"));
      renderProgress();
    } catch (e) { toast(e.message, "err"); }
  }

  const stateSelect = el("select", { class: "field", disabled: "",
    onchange: (e) => { filters.value = e.target.value; load(1); } },
    el("option", { value: "" }, "Any state"),
    el("option", { value: "none" }, "Unlabeled"),
    el("option", { value: "1" }, "Present"),
    el("option", { value: "0" }, "Absent"));

  const attrSelect = el("select", { class: "field",
    onchange: (e) => {
      filters.attr = e.target.value;
      if (filters.attr) stateSelect.removeAttribute("disabled");
      else { stateSelect.setAttribute("disabled", ""); stateSelect.value = ""; filters.value = ""; }
      load(1);
    } },
    el("option", { value: "" }, "All attributes"),
    attributes.map((name) => el("option", { value: name }, name)));

  const newAttrField = el("input", { class: "field", placeholder: "new attribute, e.g. architecture", style: "width:220px" });

  const filterbar = el("div", { class: "filterbar" },
    el("div", {},
      el("label", { class: "lbl" }, "Class"),
      el("select", { class: "field", onchange: (e) => { filters.class_id = e.target.value; load(1); } },
        el("option", { value: "" }, "All classes"),
        summary.classes.map((c) => el("option", { value: c.class_id }, c.class_name)))),
    el("div", {}, el("label", { class: "lbl" }, "Attribute"), attrSelect),
    el("div", {}, el("label", { class: "lbl" }, "State"), stateSelect),
    el("div", {},
      el("label", { class: "lbl" }, "Crop context"),
      el("select", { class: "field", onchange: (e) => { margin = Number(e.target.value); load(page); } },
        el("option", { value: "0.25" }, "+25%"),
        el("option", { value: "0.5", selected: "" }, "+50%"),
        el("option", { value: "1" }, "+100%"))),
    el("span", { class: "spacer" }),
    el("form", { class: "row", style: "gap:8px", onsubmit: async (e) => {
      e.preventDefault();
      if (!newAttrField.value.trim()) return;
      try {
        const res = await api.addAttribute(pid, newAttrField.value);
        attributes = res.attributes;
        const name = attributes[attributes.length - 1];
        progress[name] = { labeled: 0, positive: 0 };
        attrSelect.append(el("option", { value: name }, name));
        newAttrField.value = "";
        toast(`Attribute “${name}” added`);
        load(page);
      } catch (err) { toast(err.message, "err"); }
    } },
      newAttrField,
      el("button", { class: "btn small", type: "submit" }, "Add attribute")));

  root.append(
    el("div", { class: "page-head" },
      el("h2", {}, "Label attributes"),
      el("p", {}, "Mark what each detected feature contains. Unknown cells " +
        "are simply masked out of MA training — partial labeling is fine.")),
    progressStrip, filterbar, grid, pager, overlay);

  await load(1);
  return () => window.removeEventListener("keydown", onKeyDown);
}
