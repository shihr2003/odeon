// Results tab: launch detection runs on new rasters and browse finished runs —
// downscaled raster overviews with detection overlays, confidence filtering,
// per-class toggles, MA attributes and export downloads.

import { api } from "../api.js";
import { el, toast, fmt, formBuilder, statusPill, classColor } from "../ui.js";

// ── Run list + launch form ───────────────────────────────────────────────
async function renderList(root, pid) {
  const { project, summary } = await api.project(pid);
  const { weights } = await api.projectWeights(pid).catch(() => ({ weights: [] }));
  const odWeights = weights.filter((w) => w.kind === "od");
  const maWeights = weights.filter((w) => w.kind === "ma");

  const form = formBuilder();
  const weightsSelect = form.select("weights_choice", "Detector weights",
    [...odWeights.map((w) => [w.path, w.label]), ["custom", "Custom path…"]],
    odWeights[0]?.path);
  const customInput = el("input", {
    class: "field mono", placeholder: "/path/to/best.pt",
    style: "display:none;margin-top:6px" });
  weightsSelect.after(customInput);
  weightsSelect.addEventListener("change", () => {
    customInput.style.display = weightsSelect.value === "custom" ? "" : "none";
  });
  form.select("model_type", "Model type (must match weights)",
    [["yolo", "YOLO11"], ["rtdetr", "RT-DETR"], ["frcnn", "Faster R-CNN"], ["ssd", "SSD"]],
    "yolo");
  const imagesInput = form.text("images_dir", "Images directory (.tif)", "",
    { class: "field mono", placeholder: "/data/new_rasters" });
  form.num("tile_size", "Tile size (px)", 512, { min: 64, max: 2048 });
  form.num("overlap", "Tile overlap", 0.1, { min: 0, max: 0.5, step: 0.05 });
  form.num("confidence_threshold", "Confidence threshold", 0.5, { min: 0, max: 1, step: 0.05 });
  form.num("nms_iou_threshold", "NMS IoU threshold", 0.3, { min: 0, max: 1, step: 0.05 });
  form.num("batch_size", "Batch size", 8, { min: -1 });
  form.check("export_geojson", "Export GeoJSON", true);
  form.check("export_csv", "Export CSV", true);
  form.check("export_viz", "Export PNG overlays", false);
  const maSelect = maWeights.length
    ? form.select("ma_weights_path", "Classify attributes (MA model)",
        [["", "— skip —"], ...maWeights.map((w) => [w.path, w.label])],
        maWeights[0] ? maWeights[0].path : "")
    : null;

  const launch = el("button", { class: "btn accent" }, "Run detection");
  launch.addEventListener("click", async () => {
    const v = form.values();
    const weightsPath = v.weights_choice === "custom"
      ? customInput.value.trim() : v.weights_choice;
    if (!weightsPath) { toast("Choose detector weights", "err"); return; }
    if (!v.images_dir) { toast("Enter the images directory", "err"); return; }
    const check = await api.checkPath(v.images_dir, "dir").catch(() => null);
    if (check && !check.ok) { toast(`Images directory: ${check.detail}`, "err"); return; }
    const cfg = { project_id: pid, weights_path: weightsPath, ...v };
    delete cfg.weights_choice;
    if (!cfg.ma_weights_path) delete cfg.ma_weights_path;
    launch.disabled = true;
    try {
      const job = await api.createJob("infer",
        `Detect — ${v.images_dir.split("/").pop() || "rasters"} (${project.name})`,
        cfg, pid);
      toast("Detection run started");
      location.hash = `#/jobs/${job.id}`;
    } catch (e) { toast(e.message, "err"); launch.disabled = false; }
  });

  const runs = el("div", { class: "runs-list" });
  const { jobs: records } = await api.jobs({ project_id: pid });
  const inferJobs = records.filter((r) => r.type === "infer");
  runs.replaceChildren(...(inferJobs.length
    ? inferJobs.map((r) => el("a", {
        class: "run-row",
        href: r.status === "succeeded"
          ? `#/p/${pid}/results/${r.id}` : `#/jobs/${r.id}`,
      },
        statusPill(r.status),
        el("span", {}, r.title),
        r.status === "succeeded"
          ? el("span", { class: "badge acc" },
              `${fmt(r.outputs?.n_detections)} detections`)
          : null,
        el("span", { class: "spacer" }),
        el("span", { class: "faint", style: "font-size:12px" },
          r.created.replace("T", " "))))
    : [el("p", { class: "faint", style: "font-size:13px" },
        "No detection runs yet — start one above.")]));

  root.append(
    el("div", { class: "page-head" },
      el("h2", {}, "Detection results"),
      el("p", {}, "Sweep new rasters with a trained detector, then explore " +
        "the detections right here. Exports (GeoJSON, CSV, overlays) land in " +
        "the project's predictions folder.")),
    el("div", { class: "card form-section" },
      el("h3", {}, "New detection run"),
      odWeights.length ? null : el("p", { class: "muted", style: "font-size:12.5px" },
        "No trained weights found in this project yet — train a model first " +
        "or point at a custom .pt path."),
      el("div", { class: "form-grid" }, form.rows),
      el("div", { style: "margin-top:14px" }, launch)),
    el("div", { class: "section-title" }, "Runs"),
    runs,
  );
}

// ── Run viewer ───────────────────────────────────────────────────────────
async function renderViewer(root, pid, jobId) {
  const bundle = await api.jobResults(jobId);
  const classes = {};
  for (const img of bundle.images)
    for (const det of img.detections)
      classes[det.class_id] = det.class_name;

  let currentImage = bundle.images[0];
  let minConf = bundle.params.confidence_threshold || 0.5;
  const hiddenClasses = new Set();

  const stage = el("div", { class: "viewer-stage" });
  const detailPane = el("div", { class: "det-detail faint" }, "Hover a detection…");
  const countLabel = el("span", { class: "muted", style: "font-size:13px" });

  function renderStage() {
    if (!currentImage) {
      stage.replaceChildren(el("div", { class: "empty" },
        el("h3", {}, "No rasters in this run")));
      return;
    }
    const visible = currentImage.detections.filter((d) =>
      d.confidence >= minConf && !hiddenClasses.has(d.class_id));
    countLabel.textContent =
      `${fmt(visible.length)} of ${fmt(currentImage.n_detections)} detections shown`;
    stage.replaceChildren(
      el("img", { src: api.resultImageUrl(jobId, currentImage.file),
                  alt: currentImage.name }),
      ...visible.map((det) => {
        const [x, y, w, h] = det.bbox_px;
        const box = el("div", {
          class: "det-box",
          style: `left:${x / currentImage.width * 100}%;` +
                 `top:${y / currentImage.height * 100}%;` +
                 `width:${w / currentImage.width * 100}%;` +
                 `height:${h / currentImage.height * 100}%;` +
                 `border-color:${classColor(det.class_id)}`,
        });
        box.addEventListener("mouseenter", () => {
          const attrs = det.attributes
            ? Object.entries(det.attributes)
                .map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(" · ")
            : null;
          detailPane.className = "det-detail";
          detailPane.replaceChildren(
            el("b", {}, det.class_name),
            ` — confidence ${(det.confidence * 100).toFixed(1)}%`,
            el("div", { class: "mono", style: "font-size:11px;margin-top:2px" },
              `geo [${det.bbox_geo.join(", ")}]`),
            attrs ? el("div", { style: "margin-top:2px;font-size:12.5px" }, attrs) : null);
        });
        return box;
      }));
  }

  const imageSelect = el("select", { class: "field" },
    bundle.images.map((img, i) => el("option", { value: i },
      `${img.name} (${img.n_detections})`)));
  imageSelect.addEventListener("change", () => {
    currentImage = bundle.images[Number(imageSelect.value)];
    renderStage();
  });

  const confSlider = el("input", {
    type: "range", min: 0, max: 1, step: 0.01, value: minConf, style: "width:140px" });
  const confLabel = el("span", { class: "mono", style: "font-size:12px" },
    minConf.toFixed(2));
  confSlider.addEventListener("input", () => {
    minConf = Number(confSlider.value);
    confLabel.textContent = minConf.toFixed(2);
    renderStage();
  });

  const classToggles = el("div", { class: "row wrap", style: "gap:6px" },
    Object.entries(classes).map(([id, name]) => {
      const badge = el("span", {
        class: "badge", style: "cursor:pointer",
        onclick: () => {
          const classId = Number(id);
          if (hiddenClasses.has(classId)) hiddenClasses.delete(classId);
          else hiddenClasses.add(classId);
          badge.style.opacity = hiddenClasses.has(classId) ? 0.35 : 1;
          renderStage();
        },
      }, el("span", { class: "dot", style: `background:${classColor(Number(id))}` }), name);
      return badge;
    }));

  const downloads = el("div", { class: "row wrap", style: "gap:8px" },
    (bundle.exports || []).map((name) =>
      el("a", { class: "btn ghost small", href: api.exportFileUrl(jobId, name),
                download: name }, name)));

  root.append(
    el("div", { class: "page-head" },
      el("div", { class: "row" },
        el("h2", {}, "Run results"),
        el("span", { class: "spacer" }),
        el("a", { class: "btn ghost small", href: `#/jobs/${jobId}` }, "Job log"),
        el("a", { class: "btn ghost small", href: `#/p/${pid}/results` }, "All runs")),
      el("p", { class: "muted" },
        `${bundle.params.model_type} · ${String(bundle.params.weights).split("/").pop()} · ` +
        `conf ≥ ${bundle.params.confidence_threshold} · NMS ${bundle.params.nms_iou_threshold}` +
        (bundle.attributes.length ? ` · attributes: ${bundle.attributes.join(", ")}` : ""))),
    el("div", { class: "filterbar" },
      el("div", {}, el("label", { class: "lbl" }, "Raster"), imageSelect),
      el("div", {}, el("label", { class: "lbl" }, `Min confidence`),
        el("div", { class: "row", style: "gap:8px" }, confSlider, confLabel)),
      el("div", {}, el("label", { class: "lbl" }, "Classes"), classToggles),
      el("span", { class: "spacer" }),
      countLabel),
    stage,
    detailPane,
    downloads.children.length
      ? el("div", { style: "margin-top:14px" },
          el("div", { class: "section-title", style: "margin-top:20px" }, "Downloads"),
          downloads)
      : null,
  );
  renderStage();
}

export async function render(root, pid, jobId) {
  return jobId ? renderViewer(root, pid, jobId) : renderList(root, pid);
}
