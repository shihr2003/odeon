// Projects view: register, open and unregister prepared-dataset projects.

import { api } from "../api.js";
import { el, toast, fmt } from "../ui.js";

function projectCard(entry, reload) {
  const s = entry.summary;
  const stats = s
    ? el("div", { class: "stats" },
        el("span", { class: "badge" }, `${fmt(s.n_chips)} chips`),
        el("span", { class: "badge" }, `${fmt(s.n_boxes)} boxes`),
        el("span", { class: "badge" }, `${s.classes.length} classes`),
        s.attributes.length
          ? el("span", { class: "badge acc" }, `${s.attributes.length} attributes`)
          : el("span", { class: "badge" }, "no attributes"))
    : el("div", { class: "stats" },
        el("span", { class: "badge err" }, "dataset unavailable"));

  const open = () => { if (s) location.hash = `#/p/${entry.id}`; };

  return el("div", { class: "card hover project-card", onclick: open, style: s ? "cursor:pointer" : "" },
    el("div", { class: "row" },
      el("h3", {}, entry.name),
      el("span", { class: "spacer" }),
      el("button", {
        class: "btn danger small",
        title: "Remove from this list (the dataset on disk is untouched)",
        onclick: async (e) => {
          e.stopPropagation();
          if (!confirm(`Remove “${entry.name}” from the project list?\n\nThe dataset on disk is not touched.`)) return;
          try { await api.removeProject(entry.id); toast("Project removed"); reload(); }
          catch (err) { toast(err.message, "err"); }
        },
      }, "Remove")),
    el("div", { class: "mono path" }, entry.prepared_dir),
    entry.error ? el("p", { class: "muted", style: "font-size:12.5px" }, entry.error) : null,
    stats,
    el("div", { class: "row" },
      s ? el("a", { class: "btn small", href: `#/p/${entry.id}`, onclick: (e) => e.stopPropagation() }, "Open") : null,
      el("span", { class: "spacer" }),
      el("span", { class: "faint", style: "font-size:12px" },
        entry.last_opened ? `opened ${entry.last_opened.slice(0, 10)}` : `added ${entry.created.slice(0, 10)}`)),
  );
}

function addForm(reload) {
  const nameField = el("input", { class: "field", placeholder: "e.g. Upper Khabur Survey" });
  const dirField = el("input", { class: "field mono", placeholder: "/path/to/output/MyProject/prepared" });
  return el("div", { class: "card" },
    el("h3", { style: "font-size:17px;margin-bottom:4px" }, "Add a project"),
    el("p", { class: "muted", style: "font-size:13px;margin:0 0 14px" },
      "Point at a prepared dataset folder — the one containing manifest.json, " +
      "created by ODEON's “Prepare Data” workflow."),
    el("form", {
      class: "add-form",
      onsubmit: async (e) => {
        e.preventDefault();
        try {
          await api.addProject(nameField.value, dirField.value);
          toast("Project added");
          nameField.value = ""; dirField.value = "";
          reload();
        } catch (err) { toast(err.message, "err"); }
      },
    },
      el("div", {}, el("label", { class: "lbl" }, "Project name"), nameField),
      el("div", {}, el("label", { class: "lbl" }, "Prepared dataset directory"), dirField),
      el("div", {}, el("button", { class: "btn accent", type: "submit" }, "Add project"))),
  );
}

export async function render(root) {
  const reload = () => render(root);
  const { projects } = await api.projects();

  root.replaceChildren(
    el("div", { class: "page-head" },
      el("div", { class: "row" },
        el("h2", {}, "Projects"),
        el("span", { class: "spacer" }),
        el("a", { class: "btn accent small", href: "#/prepare" }, "＋ Prepare a new dataset")),
      el("p", {}, "Each project is a prepared ODEON dataset. Open one to " +
        "review chips, refine boxes, label attributes, train models and " +
        "explore detection results.")),
    projects.length
      ? el("div", { class: "project-grid" },
          projects.map((entry) => projectCard(entry, reload)))
      : el("div", { class: "empty" },
          el("h3", {}, "No projects yet"),
          el("p", {}, "Run ODEON's “Prepare Data” workflow to create a " +
            "prepared dataset, then register it below.")),
    el("div", { style: "height:20px" }),
    addForm(reload),
  );
}
