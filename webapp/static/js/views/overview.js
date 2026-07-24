// Project overview: dataset stats, split/class breakdowns, attribute progress.

import { api } from "../api.js";
import { el, fmt, classColor } from "../ui.js";

const SPLITS = ["train", "val", "test"];
const SPLIT_COLORS = { train: "#96502a", val: "#3d6b8e", test: "#a8792a" };

export async function render(root, pid) {
  const { project, summary } = await api.project(pid);
  const splits = summary.splits || {};
  const totalChips = summary.n_chips || 0;

  const stat = (big, cap) => el("div", { class: "card stat" },
    el("div", { class: "big" }, big), el("div", { class: "cap" }, cap));

  const splitBar = el("div", { class: "bar", style: "margin:10px 0 6px" },
    SPLITS.map((name) => el("i", {
      style: `width:${totalChips ? (splits[name]?.total || 0) / totalChips * 100 : 0}%;` +
             `background:${SPLIT_COLORS[name]}`,
      title: `${name}: ${splits[name]?.total || 0}`,
    })));

  const splitTable = el("table", { class: "split-table" },
    SPLITS.map((name) => {
      const s = splits[name] || {};
      return el("tr", {},
        el("td", {}, el("span", { class: "dot", style: `background:${SPLIT_COLORS[name]}` }), ` ${name}`),
        el("td", {}, `${fmt(s.total)} chips`),
        el("td", { class: "muted" }, `${fmt(s.pos)} positive`),
        el("td", { class: "muted" }, `${fmt(s.neg)} negative`),
        el("td", { class: "muted" }, s.augmented ? `${fmt(s.augmented)} augmented` : "—"));
    }));

  const classTable = el("table", { class: "class-table" },
    summary.classes.map((c) => el("tr", {},
      el("td", {}, el("span", { class: "dot", style: `background:${classColor(c.class_id)}` })),
      el("td", {}, c.class_name),
      el("td", { class: "muted" }, `id ${c.class_id}`),
      el("td", { class: "muted" },
        `${fmt(summary.class_box_counts[String(c.class_id)])} boxes`))));

  const nFeatures = summary.n_features || 0;
  const attrBars = summary.attributes.length
    ? summary.attributes.map((name) => {
        const p = summary.attribute_progress[name] || { labeled: 0, positive: 0 };
        const pct = nFeatures ? (p.labeled / nFeatures) * 100 : 0;
        return el("div", { class: "progress-row" },
          el("div", { class: "cap" },
            el("span", {}, name),
            el("span", {}, `${fmt(p.labeled)} / ${fmt(nFeatures)} labeled · ${fmt(p.positive)} positive`)),
          el("div", { class: "bar" },
            el("i", { style: `width:${pct}%;background:var(--good)` })));
      })
    : [el("p", { class: "muted", style: "font-size:13.5px" },
        "No attributes yet — add them in the Attributes tab, or via the " +
        "annotation-template workflow in the CLI.")];

  root.append(
    el("div", { class: "page-head" },
      el("h2", {}, project.name),
      el("p", { class: "mono", style: "font-size:12px" }, project.prepared_dir),
      el("p", {},
        `Prepared with ODEON ${summary.odeon_version || "?"} · ` +
        `seed ${summary.master_seed} · created ${String(summary.created || "").slice(0, 10)}`)),

    el("div", { class: "stat-row" },
      stat(fmt(summary.n_chips), "chips"),
      stat(fmt(summary.n_boxes), "bounding boxes"),
      stat(fmt(summary.n_features), "labeled features"),
      stat(String(summary.classes.length), "classes"),
      stat(String(summary.attributes.length), "attributes")),

    el("div", { class: "row wrap", style: "align-items:start;gap:16px" },
      el("div", { class: "card", style: "flex:1.2;min-width:340px" },
        el("h3", { style: "font-size:16px" }, "Splits"), splitBar, splitTable),
      el("div", { class: "card", style: "flex:1;min-width:280px" },
        el("h3", { style: "font-size:16px;margin-bottom:8px" }, "Classes"), classTable)),

    el("div", { style: "height:16px" }),
    el("div", { class: "card" },
      el("div", { class: "row" },
        el("h3", { style: "font-size:16px" }, "Attribute labeling progress"),
        el("span", { class: "spacer" }),
        el("a", { class: "btn small ghost", href: `#/p/${pid}/attributes` }, "Open labeling")),
      el("div", { style: "height:8px" }),
      attrBars),

    el("div", { style: "height:24px" }),
    el("div", { class: "row" },
      el("a", { class: "btn accent", href: `#/p/${pid}/chips` }, "Review chips"),
      el("a", { class: "btn ghost", href: `#/p/${pid}/attributes` }, "Label attributes")),
  );
}
