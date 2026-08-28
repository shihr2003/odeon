// Augment tab: (re)generate augmented copies of this project's training chips
// as a separate, re-runnable step — run it AFTER reviewing/editing chips.
// It clears previous augmentations, reads labels from the manifest (so edits and
// polygons are picked up), transforms polygons alongside boxes, and rebuilds COCO.

import { api } from "../api.js";
import { el, toast, formBuilder, statusPill, fmt } from "../ui.js";

export async function render(root, pid) {
  const { project, summary } = await api.project(pid);
  const train = (summary.splits || {}).train || {};
  const nAugmented = train.augmented || 0;
  const nTrainSources = (train.total || 0) - nAugmented;

  const form = formBuilder();
  form.check("horizontal_flip", "Horizontal flip", true);
  form.check("vertical_flip", "Vertical flip", true);
  form.num("random_rotate_degrees", "Max rotation (°)", 0, { min: 0, max: 180 });
  form.num("random_brightness", "Brightness jitter", 0.1, { min: 0, max: 1, step: 0.05 });
  form.num("random_contrast", "Contrast jitter", 0.1, { min: 0, max: 1, step: 0.05 });
  form.num("gaussian_noise_std", "Gaussian noise std", 0.0, { min: 0, max: 1, step: 0.01 });
  form.num("n_augmentations", "Augmented copies per chip", 2, { min: 0, max: 10 });

  const launch = el("button", { class: "btn accent" },
    nAugmented ? "Re-augment training split" : "Augment training split");
  launch.addEventListener("click", async () => {
    const cfg = { project_id: pid, ...form.values() };
    launch.disabled = true;
    try {
      const job = await api.createJob("augment",
        `Augment — ${project.name}`, cfg, pid);
      toast(nAugmented ? "Re-augmentation started" : "Augmentation started");
      location.hash = `#/jobs/${job.id}`;
    } catch (e) { toast(e.message, "err"); launch.disabled = false; }
  });

  // Recent augmentation jobs for this project
  const history = el("div", {});
  api.jobs({ project_id: pid }).then(({ jobs: records }) => {
    const augs = records.filter((r) => r.type === "augment");
    history.replaceChildren(augs.length
      ? el("div", { class: "runs-list" }, augs.map((r) =>
          el("a", { class: "run-row", href: `#/jobs/${r.id}` },
            statusPill(r.status),
            el("span", {}, r.title),
            el("span", { class: "spacer" }),
            el("span", { class: "faint", style: "font-size:12px" },
              r.created.replace("T", " ")))))
      : el("p", { class: "faint", style: "font-size:13px" },
          "No augmentation runs yet."));
  }).catch(() => {});

  root.append(
    el("div", { class: "page-head" },
      el("h2", {}, "Augment training data"),
      el("p", {}, `Generate augmented copies of the ${fmt(nTrainSources)} ` +
        `training chip${nTrainSources === 1 ? "" : "s"} in “${project.name}”. ` +
        "Run this after reviewing and editing chips — it reads the current " +
        "labels (boxes and polygons) and transforms them along with the image.")),
    el("div", { class: "row wrap", style: "align-items:stretch;gap:16px" },
      el("div", { class: "card form-section", style: "flex:1;min-width:360px" },
        el("h3", {}, "Augmentation (training split only)"),
        el("div", { class: "form-grid" }, form.rows),
        nAugmented
          ? el("p", { class: "muted", style: "font-size:12.5px;margin:10px 0 0" },
              `This project already has ${fmt(nAugmented)} augmented chip` +
              `${nAugmented === 1 ? "" : "s"}. Running again clears them and ` +
              "regenerates from the current (possibly edited) chips.")
          : null,
        el("div", { style: "margin-top:14px" }, launch)),
      el("div", { class: "card form-section", style: "flex:1;min-width:300px" },
        el("h3", {}, "How it works"),
        el("ul", { class: "muted", style: "font-size:13px;line-height:1.6;padding-left:18px;margin:0" },
          el("li", {}, "Only the training split is augmented; val/test are left as-is."),
          el("li", {}, "Idempotent — a re-run clears previous augmentations first, " +
            "so editing chips then re-augmenting always stays consistent."),
          el("li", {}, "Polygon (segmentation) labels are transformed with the image; " +
            "each box's bbox is re-derived from its augmented outline."),
          el("li", {}, "COCO annotations are rebuilt so downstream training sees the " +
            "new chips.")))),
    el("div", { class: "section-title" }, "Augmentation history"),
    history,
  );
}
