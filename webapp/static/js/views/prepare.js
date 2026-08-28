// Prepare a new dataset: rasters + labels GeoJSON + classes file → chips →
// split → balance → augment → prepared dataset. Runs as a background job;
// the finished dataset registers itself as a project automatically.

import { api } from "../api.js";
import { el, toast, formBuilder } from "../ui.js";

function pathHint() {
  return el("span", { class: "path-hint" });
}

async function validatePath(input, hint, kind, extensions = null) {
  if (!input.value.trim()) { hint.textContent = ""; return; }
  try {
    const res = await api.checkPath(input.value, kind, extensions);
    hint.textContent = res.ok ? "✓" : res.detail;
    hint.className = `path-hint ${res.ok ? "ok" : "bad"}`;
  } catch { hint.textContent = ""; }
}

export async function render(root) {
  const project = formBuilder();
  const nameInput = project.text("project_name", "Project name", "", {
    placeholder: "e.g. Upper Khabur Survey" });
  const outInput = project.text("output_dir", "Output directory", "./output", {
    class: "field mono" });

  const inputs = formBuilder();
  const imagesInput = inputs.text("images_dir", "Raster images directory (.tif)", "",
    { class: "field mono", placeholder: "/data/rasters" });
  const labelsInput = inputs.text("labels_path", "Labels GeoJSON", "",
    { class: "field mono", placeholder: "/data/labels.geojson" });
  const classesInput = inputs.text("classes_path", "Classes file (.txt)", "",
    { class: "field mono", placeholder: "/data/classes.txt" });
  const hints = { images: pathHint(), labels: pathHint(), classes: pathHint() };
  const hardNegInput = inputs.text("hard_negative_path",
    "Hard-negative points GeoJSON (optional)", "",
    { class: "field mono", placeholder: "/data/known_false_positives.geojson" });
  const hardNegHint = pathHint();
  hardNegInput.after(hardNegHint);
  imagesInput.after(hints.images);
  labelsInput.after(hints.labels);
  classesInput.after(hints.classes);
  imagesInput.addEventListener("blur", () => validatePath(imagesInput, hints.images, "dir"));
  labelsInput.addEventListener("blur", () =>
    validatePath(labelsInput, hints.labels, "file", [".geojson", ".json"]));
  classesInput.addEventListener("blur", () =>
    validatePath(classesInput, hints.classes, "file", [".txt"]));
  hardNegInput.addEventListener("blur", () =>
    validatePath(hardNegInput, hardNegHint, "file", [".geojson", ".json"]));

  // Source-image column: which raster each label was digitized on. When set,
  // chips are cut from that image (fixes misalignment with offset rasters).
  const srcImgSelect = el("select", { class: "field" },
    el("option", { value: "" }, "— none (auto-select image) —"));

  // Columns are read from the labels file on demand (attributes + all columns).
  const attrList = el("div", { class: "row wrap", style: "gap:10px" },
    el("span", { class: "faint", style: "font-size:12.5px" },
      "Optional — scan the labels GeoJSON for boolean-like attribute columns " +
      "(0/1, yes/no) and a source-image column."));
  const detectBtn = el("button", {
    class: "btn ghost small", type: "button",
    onclick: async () => {
      if (!labelsInput.value.trim()) { toast("Enter the labels path first", "err"); return; }
      detectBtn.disabled = true;
      try {
        const [{ columns: attrs }, { columns: allCols }] = await Promise.all([
          api.detectAttributes(labelsInput.value),
          api.geojsonColumns(labelsInput.value),
        ]);
        attrList.replaceChildren(...(attrs.length
          ? attrs.map((name) => {
              const box = el("input", { type: "checkbox", dataset: { attr: name } });
              box.checked = true;
              return el("label", { class: "form-check", style: "margin:0" }, box, name);
            })
          : [el("span", { class: "muted", style: "font-size:12.5px" },
              "No attribute-like columns found — you can annotate later in the app.")]));
        const guess = allCols.find((c) => /source.?image|raster|image|source|img/i.test(c));
        srcImgSelect.replaceChildren(
          el("option", { value: "" }, "— none (auto-select image) —"),
          ...allCols.map((c) =>
            el("option", { value: c, selected: c === guess ? "" : null }, c)));
      } catch (e) { toast(e.message, "err"); }
      detectBtn.disabled = false;
    },
  }, "Scan labels columns");

  const chips = formBuilder();
  chips.num("chip_size", "Chip size (px)", 512, { min: 64, max: 2048 });
  chips.num("rand_offset_max", "Random offset max (px)", 256, { min: 0, max: 512 });
  chips.num("nodata_max_fraction", "Max nodata fraction", 0.25, { min: 0, max: 1, step: 0.05 });
  chips.num("neg_count", "Negative chips", 100, { min: 0 });
  chips.num("min_distance_px", "Min distance from positives (px)", 1000, { min: 0 });
  chips.num("master_seed", "Master random seed", 42, { min: 0 });
  // Also capture irregular polygon outlines (segmentation) — persisted to the
  // manifest + COCO; labels stay bbox for detection. For future segmentation work.
  chips.check("save_polygons", "Save irregular polygon outlines (segmentation)", false);

  const split = formBuilder();
  split.num("train_ratio", "Train ratio", 0.7, { min: 0, max: 1, step: 0.05 });
  split.num("val_ratio", "Validation ratio", 0.2, { min: 0, max: 1, step: 0.05 });
  split.check("stratify", "Stratify split by class", true);

  const balance = formBuilder();
  balance.check("weighted_loss", "Weighted loss (inverse-frequency)", false);
  balance.check("auto_ratio", "Auto over/undersample ratio", false);
  balance.num("oversample_ratio", "Oversample ratio", 1.0, { min: 1, step: 0.5 });
  balance.num("undersample_ratio", "Undersample ratio", 1.0, { min: 0, max: 1, step: 0.1 });
  balance.num("fl_gamma", "Focal loss gamma (YOLO)", 0.0, { min: 0, step: 0.5 });

  const augment = formBuilder();
  augment.check("horizontal_flip", "Horizontal flip", true);
  augment.check("vertical_flip", "Vertical flip", true);
  augment.num("random_rotate_degrees", "Max rotation (°)", 0, { min: 0, max: 180 });
  augment.num("random_brightness", "Brightness jitter", 0.1, { min: 0, max: 1, step: 0.05 });
  augment.num("random_contrast", "Contrast jitter", 0.1, { min: 0, max: 1, step: 0.05 });
  augment.num("gaussian_noise_std", "Gaussian noise std", 0.0, { min: 0, max: 1, step: 0.01 });
  augment.num("n_augmentations", "Augmented copies per chip", 2, { min: 0, max: 10 });

  const section = (title, builder, extra = null) =>
    el("div", { class: "card form-section" },
      el("h3", {}, title),
      el("div", { class: "form-grid" }, builder ? builder.rows : []),
      extra);

  const launch = el("button", { class: "btn accent" }, "Prepare dataset");
  launch.addEventListener("click", async () => {
    const cfg = { ...project.values(), ...inputs.values(), ...chips.values(),
                  ...split.values(), ...balance.values(), ...augment.values() };
    if (!cfg.project_name) { toast("Give the project a name", "err"); return; }
    if (!cfg.images_dir || !cfg.labels_path || !cfg.classes_path) {
      toast("Fill in the three input paths", "err"); return;
    }
    if (cfg.train_ratio + cfg.val_ratio > 1) {
      toast("Train + validation ratio exceeds 1.0", "err"); return;
    }
    cfg.attribute_columns = [...attrList.querySelectorAll("input:checked")]
      .map((box) => box.dataset.attr).filter(Boolean);
    cfg.source_image_column = srcImgSelect.value || "";
    launch.disabled = true;
    try {
      const job = await api.createJob("prepare",
        `Prepare — ${cfg.project_name}`, cfg);
      toast("Preparation started");
      location.hash = `#/jobs/${job.id}`;
    } catch (e) { toast(e.message, "err"); launch.disabled = false; }
  });

  root.append(
    el("div", { class: "page-head" },
      el("h2", {}, "Prepare a new dataset"),
      el("p", {}, "Cut your rasters into training chips: import → chip " +
        "extraction → split → balance → augmentation. The finished dataset " +
        "appears in Projects, ready for review and training.")),
    el("div", { class: "form-stack" },
      section("Project", project),
      section("Input data", inputs,
        el("div", { style: "margin-top:12px" },
          el("div", { class: "row", style: "margin-bottom:10px" }, detectBtn),
          el("div", { class: "form-field", style: "max-width:340px;margin-bottom:12px" },
            el("label", { class: "lbl" }, "Source image column (optional)"),
            srcImgSelect,
            el("span", { class: "faint", style: "font-size:11.5px;margin-top:4px" },
              "If your labels record which raster each was drawn on, chips are " +
              "cut from that image — fixes misalignment with overlapping/offset rasters.")),
          attrList)),
      section("Chips & negatives", chips),
      section("Split", split),
      section("Class balancing", balance),
      section("Augmentation (training split only)", augment),
      el("div", { class: "row" },
        launch,
        el("span", { class: "muted", style: "font-size:13px" },
          "Runs in the background — you can keep working while it cooks."))),
  );
}
