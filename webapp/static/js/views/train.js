// Train tab: launch OD-detector or MA-classifier training on this project's
// prepared dataset. Jobs run in the background with live logs and curves.

import { api } from "../api.js";
import { el, toast, formBuilder, statusPill } from "../ui.js";

const VARIANTS = {
  yolo: ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"],
  rtdetr: ["rtdetr-l", "rtdetr-x", "rtdetr-resnet50", "rtdetr-resnet101"],
  frcnn: ["fasterrcnn_resnet50_fpn", "fasterrcnn_resnet50_fpn_v2",
          "fasterrcnn_mobilenet_v3_large_fpn", "fasterrcnn_mobilenet_v3_large_320_fpn"],
  ssd: ["ssd300_vgg16", "ssdlite320_mobilenet_v3_large"],
};
const DEFAULT_VARIANT = { yolo: "yolo11m", rtdetr: "rtdetr-l",
  frcnn: "fasterrcnn_resnet50_fpn", ssd: "ssd300_vgg16" };
const VARIANT_KEY = { yolo: "yolo_variant", rtdetr: "rtdetr_variant",
  frcnn: "frcnn_variant", ssd: "ssd_variant" };
const IMG_SIZE_KEY = { yolo: "yolo_img_size", rtdetr: "rtdetr_img_size",
  frcnn: "frcnn_img_size", ssd: "ssd_img_size" };

export async function render(root, pid) {
  const { project, summary } = await api.project(pid);

  // ── Object-detection card ──────────────────────────────────────────────
  const od = formBuilder();
  const typeSelect = od.select("model_type", "Model type",
    [["yolo", "YOLO11"], ["rtdetr", "RT-DETR"], ["frcnn", "Faster R-CNN"], ["ssd", "SSD"]],
    "yolo");
  const variantSelect = od.select("variant", "Variant", VARIANTS.yolo, "yolo11m");
  typeSelect.addEventListener("change", () => {
    const list = VARIANTS[typeSelect.value];
    variantSelect.replaceChildren(...list.map((v) =>
      el("option", { value: v, selected: v === DEFAULT_VARIANT[typeSelect.value] ? "" : null }, v)));
  });
  od.num("img_size", "Image size (px)", 512, { min: 64, max: 2048 });
  od.num("epochs", "Epochs", 300, { min: 1 });
  od.num("batch_size", "Batch size (-1 auto)", -1, { min: -1 });
  od.num("learning_rate", "Learning rate", 0.001, { min: 0, step: 0.0001 });
  od.select("optimizer", "Optimizer", ["AdamW", "SGD", "Adam"], "AdamW");
  od.num("patience", "Early-stop patience", 10, { min: 1 });
  od.num("iou_threshold", "IoU threshold", 0.5, { min: 0, max: 1, step: 0.05 });
  od.num("weight_decay", "Weight decay", 0, { min: 0, step: 0.0001 });
  od.num("dropout", "Dropout", 0, { min: 0, max: 1, step: 0.05 });
  od.num("num_workers", "Dataloader workers", 4, { min: 0 });
  od.check("pretrained", "Start from COCO-pretrained weights", true);
  od.text("resume_checkpoint", "Warm-start from checkpoint (.pt path)", "",
    { placeholder: "blank to start fresh — continues a failed/interrupted run", class: "field mono" });

  // ── Custom backbone init (Faster R-CNN only) ──────────────────────────
  const backboneSelect = el("select", { class: "field" },
    el("option", { value: "" }, "Default (ImageNet backbone)"));
  const backboneList = el("div", { class: "backbone-list" });
  const nbName = el("input", { class: "field", placeholder: "name, e.g. RSP-MillionAID", style: "flex:1" });
  const nbPath = el("input", { class: "field mono", placeholder: "/path/to/backbone.pth", style: "flex:2" });

  async function refreshBackbones(selectPath) {
    let items = [];
    try { items = (await api.backbones()).backbones; } catch { /* offline */ }
    backboneSelect.replaceChildren(
      el("option", { value: "" }, "Default (ImageNet backbone)"),
      ...items.map((b) => el("option", {
        value: b.path, selected: b.path === selectPath ? "" : null,
        disabled: b.available ? null : "",
      }, b.available ? `${b.name} (${b.arch})` : `${b.name} — file missing`)));
    backboneList.replaceChildren(...(items.length
      ? items.map((b) => el("div", { class: "backbone-row" },
          el("span", { class: "dot", style: `background:${b.available ? "var(--good)" : "var(--bad)"}` }),
          el("span", {}, b.name),
          el("span", { class: "faint mono", style: "font-size:11px" }, b.arch),
          el("span", { class: "spacer" }),
          el("button", {
            class: "del", type: "button", title: "Unregister (file left on disk)",
            onclick: async () => {
              try { await api.removeBackbone(b.id); refreshBackbones(); }
              catch (err) { toast(err.message, "err"); }
            },
          }, "×")))
      : [el("span", { class: "faint", style: "font-size:12px" }, "No custom backbones registered yet.")]));
  }
  refreshBackbones();

  const backboneBlock = el("div", { class: "backbone-block" },
    el("label", { class: "lbl" }, "Backbone init (Faster R-CNN)"),
    backboneSelect,
    el("p", { class: "faint", style: "font-size:11.5px;margin:4px 0 8px" },
      "Overrides the ResNet-50 backbone with a registered checkpoint " +
      "(Satlas · RSP/MillionAID · CORONA-SSL). FPN + head stay randomly initialised."),
    backboneList,
    el("form", {
      class: "row", style: "gap:8px;margin-top:8px",
      onsubmit: async (e) => {
        e.preventDefault();
        if (!nbName.value.trim() || !nbPath.value.trim()) {
          toast("Give the backbone a name and a checkpoint path", "err"); return;
        }
        try {
          const res = await api.addBackbone(nbName.value, nbPath.value);
          nbName.value = ""; nbPath.value = "";
          toast("Backbone registered");
          refreshBackbones(res.backbone.path);
        } catch (err) { toast(err.message, "err"); }
      },
    }, nbName, nbPath, el("button", { class: "btn ghost small", type: "submit" }, "Register")));
  backboneBlock.style.display = typeSelect.value === "frcnn" ? "" : "none";
  typeSelect.addEventListener("change", () => {
    backboneBlock.style.display = typeSelect.value === "frcnn" ? "" : "none";
  });

  const odLaunch = el("button", { class: "btn accent" }, "Start OD training");
  odLaunch.addEventListener("click", async () => {
    const v = od.values();
    const cfg = {
      project_id: pid, model_type: v.model_type, epochs: v.epochs,
      batch_size: v.batch_size, learning_rate: v.learning_rate,
      optimizer: v.optimizer, patience: v.patience,
      iou_threshold: v.iou_threshold, weight_decay: v.weight_decay,
      dropout: v.dropout, num_workers: v.num_workers, pretrained: v.pretrained,
      [VARIANT_KEY[v.model_type]]: v.variant,
      [IMG_SIZE_KEY[v.model_type]]: v.img_size,
    };
    if (v.model_type === "frcnn" && backboneSelect.value) {
      cfg.frcnn_backbone_weights = backboneSelect.value;
    }
    if (v.resume_checkpoint) cfg.resume_checkpoint = v.resume_checkpoint;
    odLaunch.disabled = true;
    try {
      const job = await api.createJob("train_od",
        `Train ${v.model_type}/${v.variant} — ${project.name}`, cfg, pid);
      toast("Training started");
      location.hash = `#/jobs/${job.id}`;
    } catch (e) { toast(e.message, "err"); odLaunch.disabled = false; }
  });

  // ── MA-classifier card ─────────────────────────────────────────────────
  const ma = formBuilder();
  ma.select("backbone", "Backbone",
    ["resnet50", "resnet18", "convnext_tiny"], "resnet50");
  ma.num("img_size", "Crop image size (px)", 224, { min: 64, max: 1024 });
  ma.num("crop_margin", "Context margin (× bbox per side)", 0.5, { min: 0, max: 3, step: 0.25 });
  ma.num("epochs", "Epochs", 100, { min: 1 });
  ma.num("batch_size", "Batch size", 32, { min: 1 });
  ma.num("learning_rate", "Learning rate", 0.0001, { min: 0, step: 0.0001 });
  ma.select("optimizer", "Optimizer", ["AdamW", "SGD", "Adam"], "AdamW");
  ma.num("patience", "Early-stop patience", 10, { min: 1 });
  ma.num("num_workers", "Dataloader workers", 4, { min: 0 });
  ma.check("pretrained", "Start from ImageNet weights", true);
  ma.check("use_augmented_chips", "Also train on augmented chips", true);
  ma.text("resume_checkpoint", "Warm-start from checkpoint (.pt path)", "",
    { placeholder: "blank to start fresh — continues a failed/interrupted run", class: "field mono" });

  const maLaunch = el("button", { class: "btn accent" }, "Start MA training");
  const hasAttrs = summary.attributes.length > 0;
  if (!hasAttrs) maLaunch.disabled = true;
  maLaunch.addEventListener("click", async () => {
    const cfg = { project_id: pid, ...ma.values() };
    maLaunch.disabled = true;
    try {
      const job = await api.createJob("train_ma",
        `Train MA (${cfg.backbone}) — ${project.name}`, cfg, pid);
      toast("MA training started");
      location.hash = `#/jobs/${job.id}`;
    } catch (e) { toast(e.message, "err"); maLaunch.disabled = false; }
  });

  // ── Recent training jobs ───────────────────────────────────────────────
  const history = el("div", {});
  api.jobs({ project_id: pid }).then(({ jobs: records }) => {
    const trains = records.filter((r) => r.type.startsWith("train"));
    history.replaceChildren(trains.length
      ? el("div", { class: "runs-list" }, trains.map((r) =>
          el("a", { class: "run-row", href: `#/jobs/${r.id}` },
            statusPill(r.status),
            el("span", {}, r.title),
            el("span", { class: "spacer" }),
            el("span", { class: "faint", style: "font-size:12px" },
              r.created.replace("T", " ")))))
      : el("p", { class: "faint", style: "font-size:13px" },
          "No training runs yet."));
  }).catch(() => {});

  root.append(
    el("div", { class: "page-head" },
      el("h2", {}, "Train models"),
      el("p", {}, `Training runs on the prepared dataset of “${project.name}” ` +
        "as a background job — follow live logs and curves from the Jobs page.")),
    el("div", { class: "row wrap", style: "align-items:stretch;gap:16px" },
      el("div", { class: "card form-section", style: "flex:1.3;min-width:380px" },
        el("h3", {}, "Object detection"),
        el("div", { class: "form-grid" }, od.rows),
        backboneBlock,
        el("div", { style: "margin-top:14px" }, odLaunch)),
      el("div", { class: "card form-section", style: "flex:1;min-width:320px" },
        el("h3", {}, "Multi-attribute classifier"),
        hasAttrs
          ? el("p", { class: "muted", style: "font-size:12.5px;margin:0 0 10px" },
              `Attributes: ${summary.attributes.join(", ")}`)
          : el("p", { class: "muted", style: "font-size:12.5px;margin:0 0 10px" },
              "This dataset has no attributes yet — label some in the " +
              "Attributes tab first."),
        el("div", { class: "form-grid" }, ma.rows),
        el("div", { style: "margin-top:14px" }, maLaunch))),
    el("div", { class: "section-title" }, "Training history"),
    history,
  );
}
