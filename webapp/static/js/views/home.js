// Landing page: what ODEON is, the three stages, and where the web app fits.

import { el } from "../ui.js";

const STAGES = [
  ["01", "Prepare", "Cut GeoTIFFs and labeled GeoJSON into training chips — " +
    "split, balanced and augmented into a reusable dataset.",
    "Review chips & boxes here"],
  ["02", "Detect", "Train YOLO, RT-DETR, Faster R-CNN or SSD on your chips, " +
    "then sweep full rasters for archaeological features.",
    "Runs in the ODEON CLI"],
  ["03", "Classify", "A multi-attribute classifier labels what each found " +
    "feature contains — architecture, erosion, truncation, and more.",
    "Label attributes here"],
];

export async function render(root) {
  root.append(
    el("section", { class: "hero" },
      el("div", { class: "eyebrow" }, "SPARCL · Dartmouth"),
      el("h1", {}, "ODEON"),
      el("div", { class: "tagline" },
        "Object Detection on Earth Observation for aNtiquity"),
      el("p", { class: "lead" },
        "A workbench for finding archaeological features in satellite and " +
        "aerial imagery. This web app is the review layer of the pipeline: " +
        "organize projects, inspect generated chips, refine bounding boxes " +
        "and annotate feature attributes — all in your browser, all saved " +
        "straight back into your training data."),
      el("div", { class: "cta" },
        el("a", { class: "btn accent", href: "#/projects" }, "Open your projects"),
        el("a", { class: "btn ghost", href: "#workflow" }, "How it works")),
    ),

    el("div", { class: "section-title", id: "workflow" }, "The three stages"),
    el("div", { class: "stages" },
      STAGES.map(([num, title, text, badge]) =>
        el("div", { class: "card stage-card" },
          el("div", { class: "num" }, num),
          el("h3", {}, title),
          el("p", {}, text),
          el("span", { class: badge.includes("CLI") ? "badge" : "badge acc" }, badge))),
    ),

    el("div", { class: "section-title" }, "In this app today"),
    el("ul", { class: "checklist" },
      el("li", {}, "Keep separate projects — each one points at a prepared " +
        "dataset created by ODEON's data-preparation workflow."),
      el("li", {}, "Browse every generated chip with its train/val/test " +
        "split, class labels and box overlays."),
      el("li", {}, "Tweak bounding boxes in a full annotation editor — " +
        "edits update the YOLO labels, dataset manifest and COCO " +
        "annotations your models train on."),
      el("li", {}, "Label per-feature attributes for the multi-attribute " +
        "stage, with context-padded crops and keyboard-first labeling."),
    ),

    el("div", { class: "section-title" }, "On the roadmap"),
    el("div", { class: "roadmap" },
      ["Training dashboards", "Detection review & triage",
       "In-browser inference runs", "Team annotation"].map((item) =>
        el("span", { class: "badge" }, item))),

    el("footer", { class: "site" },
      el("span", {}, "ODEON Web"),
      el("span", {}, "Heavy compute — chip generation, training, inference — " +
        "runs in the ODEON CLI (python main.py); this app reads and edits " +
        "the same project folders."),
    ),
  );
}
