// Landing page: what ODEON is, the three stages, and where the web app fits.

import { el } from "../ui.js";

const STAGES = [
  ["01", "Prepare", "Cut GeoTIFFs and labeled GeoJSON into training chips — " +
    "split, balanced and augmented into a reusable dataset.",
    "Run & review here"],
  ["02", "Detect", "Train YOLO, RT-DETR, Faster R-CNN or SSD on your chips, " +
    "then sweep full rasters for archaeological features.",
    "Train & explore results here"],
  ["03", "Classify", "A multi-attribute classifier labels what each found " +
    "feature contains — architecture, erosion, truncation, and more.",
    "Label, train & apply here"],
];

export async function render(root) {
  root.append(
    el("section", { class: "hero" },
      el("div", { class: "eyebrow" }, "SPARCL · Dartmouth"),
      el("h1", {}, "ODEON"),
      el("div", { class: "tagline" },
        "Object Detection on Earth Observation for aNtiquity"),
      el("p", { class: "lead" },
        "A one-stop workbench for finding archaeological features in " +
        "satellite and aerial imagery: prepare training chips from your " +
        "rasters, refine bounding boxes, label feature attributes, train " +
        "detection and attribute models, and explore detection results — " +
        "all in your browser, all saved into ordinary project folders."),
      el("div", { class: "cta" },
        el("a", { class: "btn accent", href: "#/projects" }, "Open your projects"),
        el("a", { class: "btn ghost", href: "#/prepare" }, "Prepare a dataset")),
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

    el("div", { class: "section-title" }, "In this app"),
    el("ul", { class: "checklist" },
      el("li", {}, "Prepare datasets from rasters + labeled GeoJSON: chip " +
        "extraction, splitting, balancing and augmentation run as " +
        "background jobs with live logs."),
      el("li", {}, "Keep separate projects and browse every generated chip " +
        "with its split, class labels and box overlays."),
      el("li", {}, "Tweak bounding boxes in a full annotation editor — " +
        "edits update the YOLO labels, dataset manifest and COCO " +
        "annotations your models train on."),
      el("li", {}, "Label per-feature attributes for the multi-attribute " +
        "stage, with context-padded crops and keyboard-first labeling."),
      el("li", {}, "Train any supported detector or the MA classifier and " +
        "watch loss and validation curves as they run."),
      el("li", {}, "Run detection on new rasters and explore results with " +
        "confidence filters, class toggles, attributes and exports."),
    ),

    el("div", { class: "section-title" }, "On the roadmap"),
    el("div", { class: "roadmap" },
      ["Model comparison dashboards", "Detection triage & feedback loops",
       "Team annotation", "Basemap context views"].map((item) =>
        el("span", { class: "badge" }, item))),

    el("footer", { class: "site" },
      el("span", {}, "ODEON Web"),
      el("span", {}, "Everything runs locally: jobs execute on this machine " +
        "and write into ordinary project folders the ODEON CLI can use too."),
    ),
  );
}
