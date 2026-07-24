// Bounding-box editor: Roboflow-style canvas annotation over one chip.
// Select / move / resize / draw / delete boxes, assign classes, zoom & pan,
// undo/redo. Saving persists to the YOLO label file, the dataset manifest
// and the COCO annotations via the API.

import { api } from "../api.js";
import { el, toast, classColor } from "../ui.js";
import { setNavGuard } from "../app.js";

const HANDLE_PX = 7;          // drawn handle size (screen px)
const HIT_PX = 7;             // hit tolerance around handles/edges
const MIN_BOX_PX = 4;         // minimum drawn box size (image px)

export async function render(root, pid, rawChipId) {
  const chipId = decodeURIComponent(rawChipId);
  const chip = await api.chip(pid, chipId);
  const readOnly = Boolean(chip.augmented_from);
  const classes = chip.classes;
  const classNames = Object.fromEntries(classes.map((c) => [c.class_id, c.class_name]));

  // ── State ──────────────────────────────────────────────────────────────
  let boxes = chip.boxes.map((b) => ({ ...b, bbox: [...b.bbox] }));
  let baseline = JSON.stringify(boxes);
  let selected = -1;
  let tool = "select";                    // select | draw | pan
  let currentClass = classes[0]?.class_id ?? 0;
  const view = { scale: 1, tx: 0, ty: 0 };
  const undoStack = [], redoStack = [];
  let drag = null;                        // active pointer gesture
  let spaceHeld = false;
  let cursorImg = null;                   // pointer position in image coords

  const dirty = () => JSON.stringify(boxes) !== baseline;

  // ── DOM scaffold ───────────────────────────────────────────────────────
  root.className = "wide";
  const canvas = el("canvas");
  const wrap = el("div", { class: "canvas-wrap" }, canvas);
  const statusPos = el("span");
  const statusZoom = el("span");
  const unsavedTag = el("span", { class: "unsaved" });
  const boxList = el("div");
  const classList = el("div");

  const toolButtons = {};
  const toolBtn = (name, label, key) => {
    const btn = el("button", {
      class: "tool-btn", style: "width:auto;padding:0 12px",
      title: `${label} (${key})`,
      onclick: () => setTool(name),
    }, label);
    toolButtons[name] = btn;
    return btn;
  };

  const saveBtn = el("button", { class: "btn accent small", onclick: save }, "Save");
  const undoBtn = el("button", { class: "tool-btn", title: "Undo (Ctrl+Z)", onclick: undo }, "↺");
  const redoBtn = el("button", { class: "tool-btn", title: "Redo (Ctrl+Shift+Z)", onclick: redo }, "↻");

  // prev / next within the gallery's current filter
  const idList = JSON.parse(sessionStorage.getItem(`odeon:chips:${pid}`) || "[]");
  const idx = idList.indexOf(chipId);
  const goto = (i) => { location.hash = `#/p/${pid}/edit/${encodeURIComponent(idList[i])}`; };
  const prevBtn = el("button", { class: "tool-btn", title: "Previous chip", onclick: () => goto(idx - 1) }, "←");
  const nextBtn = el("button", { class: "tool-btn", title: "Next chip", onclick: () => goto(idx + 1) }, "→");
  if (idx <= 0) prevBtn.disabled = true;
  if (idx < 0 || idx >= idList.length - 1) nextBtn.disabled = true;

  const toolbar = el("div", { class: "editor-toolbar" },
    el("a", { class: "btn ghost small", href: `#/p/${pid}/chips` }, "← Gallery"),
    prevBtn, nextBtn,
    el("div", { class: "sep" }),
    toolBtn("select", "Select", "V"),
    toolBtn("draw", "Draw box", "B"),
    toolBtn("pan", "Pan", "H"),
    el("div", { class: "sep" }),
    undoBtn, redoBtn,
    el("div", { class: "sep" }),
    el("button", { class: "tool-btn", title: "Zoom out", onclick: () => zoomBy(1 / 1.3) }, "−"),
    el("button", { class: "tool-btn", title: "Zoom in", onclick: () => zoomBy(1.3) }, "+"),
    el("button", { class: "tool-btn", style: "width:auto;padding:0 10px", title: "Fit image (F)", onclick: fitView }, "Fit"),
    el("span", { class: "spacer" }),
    unsavedTag,
    readOnly ? null : saveBtn);

  const aside = el("aside", {},
    el("div", { class: "side-section" },
      el("h4", {}, "Chip"),
      el("div", { class: "mono", style: "word-break:break-all;margin-bottom:8px" }, chipId),
      el("div", { class: "row wrap", style: "gap:5px" },
        el("span", { class: "badge" }, chip.split),
        el("span", { class: `badge ${chip.kind}` }, chip.kind === "pos" ? "features" : "background"),
        chip.augmented_from ? el("span", { class: "badge aug" }, "augmented") : null)),
    el("div", { class: "side-section" }, el("h4", {}, "Classes"), classList),
    el("div", { class: "side-section", style: "flex:1" }, el("h4", {}, "Boxes"), boxList),
    el("div", { class: "side-section faint", style: "font-size:11.5px;border-bottom:none" },
      "B draw · V select · Del remove · 1-9 class · arrows nudge · " +
      "wheel zoom · space pan · Ctrl+Z undo · Ctrl+S save"));

  root.append(el("div", { class: "editor" },
    el("div", { class: "canvas-side" },
      readOnly ? el("div", { class: "ro-banner" },
        `Augmented copy of “${chip.augmented_from}” — read-only. ` +
        "Edit the source chip; augmentation re-runs will pick the change up.") : null,
      toolbar, wrap,
      el("div", { class: "editor-status" },
        el("span", {}, "…"), statusPos, statusZoom,
        el("span", { class: "spacer" }),
        el("span", { class: "faint" }, chip.source_image.split("/").pop()))),
    aside));
  const statusSize = root.querySelector(".editor-status span");

  // ── Image + canvas plumbing ────────────────────────────────────────────
  const img = new Image();
  img.src = api.chipImageUrl(pid, chipId);
  img.onload = () => { statusSize.textContent = `${img.width} × ${img.height} px`; fitView(); };
  img.onerror = () => toast("Could not load chip image", "err");

  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const resizeObserver = new ResizeObserver(() => {
    canvas.width = wrap.clientWidth * dpr;
    canvas.height = wrap.clientHeight * dpr;
    canvas.style.width = `${wrap.clientWidth}px`;
    canvas.style.height = `${wrap.clientHeight}px`;
    draw();
  });
  resizeObserver.observe(wrap);

  const toImage = (sx, sy) => [(sx - view.tx) / view.scale, (sy - view.ty) / view.scale];
  const boxRectPx = (b) => {
    const [xc, yc, w, h] = b.bbox;
    return [(xc - w / 2) * img.width, (yc - h / 2) * img.height,
            w * img.width, h * img.height];
  };

  function fitView() {
    if (!img.width || !wrap.clientWidth) return;
    const pad = 30;
    view.scale = Math.min((wrap.clientWidth - pad * 2) / img.width,
                          (wrap.clientHeight - pad * 2) / img.height);
    view.tx = (wrap.clientWidth - img.width * view.scale) / 2;
    view.ty = (wrap.clientHeight - img.height * view.scale) / 2;
    draw();
  }

  function zoomBy(factor, cx = wrap.clientWidth / 2, cy = wrap.clientHeight / 2) {
    const next = Math.min(40, Math.max(0.05, view.scale * factor));
    view.tx = cx - (cx - view.tx) * (next / view.scale);
    view.ty = cy - (cy - view.ty) * (next / view.scale);
    view.scale = next;
    draw();
  }

  // ── Rendering ──────────────────────────────────────────────────────────
  function handlePoints(b) {
    const [x, y, w, h] = boxRectPx(b);
    const sx = x * view.scale + view.tx, sy = y * view.scale + view.ty;
    const sw = w * view.scale, sh = h * view.scale;
    return {
      nw: [sx, sy], n: [sx + sw / 2, sy], ne: [sx + sw, sy],
      e: [sx + sw, sy + sh / 2], se: [sx + sw, sy + sh],
      s: [sx + sw / 2, sy + sh], sw_: [sx, sy + sh], w: [sx, sy + sh / 2],
    };
  }

  function draw() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#ece8df";
    ctx.fillRect(0, 0, canvas.width / dpr, canvas.height / dpr);
    if (!img.width) return;

    ctx.save();
    ctx.translate(view.tx, view.ty);
    ctx.scale(view.scale, view.scale);
    ctx.imageSmoothingEnabled = view.scale < 3;
    ctx.drawImage(img, 0, 0);
    ctx.restore();

    boxes.forEach((b, i) => {
      const [x, y, w, h] = boxRectPx(b);
      const sx = x * view.scale + view.tx, sy = y * view.scale + view.ty;
      const sw = w * view.scale, sh = h * view.scale;
      const color = classColor(b.class_id);
      ctx.lineWidth = i === selected ? 2.5 : 1.75;
      ctx.strokeStyle = color;
      if (i === selected) { ctx.fillStyle = color + "26"; ctx.fillRect(sx, sy, sw, sh); }
      ctx.strokeRect(sx, sy, sw, sh);

      // class tag
      const label = classNames[b.class_id] ?? b.class_id;
      ctx.font = "11px -apple-system, 'Segoe UI', sans-serif";
      const tw = ctx.measureText(label).width + 10;
      const ty = sy > 18 ? sy - 17 : sy + 2;
      ctx.fillStyle = color;
      ctx.fillRect(sx - 1, ty, tw, 15);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, sx + 4, ty + 11);
    });

    if (selected >= 0 && boxes[selected] && !readOnly) {
      ctx.fillStyle = "#fff";
      ctx.strokeStyle = classColor(boxes[selected].class_id);
      ctx.lineWidth = 1.5;
      for (const [hx, hy] of Object.values(handlePoints(boxes[selected]))) {
        ctx.fillRect(hx - HANDLE_PX / 2, hy - HANDLE_PX / 2, HANDLE_PX, HANDLE_PX);
        ctx.strokeRect(hx - HANDLE_PX / 2, hy - HANDLE_PX / 2, HANDLE_PX, HANDLE_PX);
      }
    }

    if (drag?.mode === "create") {
      const [x0, y0] = drag.startImg, [x1, y1] = drag.currentImg;
      const sx = Math.min(x0, x1) * view.scale + view.tx;
      const sy = Math.min(y0, y1) * view.scale + view.ty;
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.75;
      ctx.strokeStyle = classColor(currentClass);
      ctx.strokeRect(sx, sy, Math.abs(x1 - x0) * view.scale, Math.abs(y1 - y0) * view.scale);
      ctx.setLineDash([]);
    }

    statusZoom.textContent = `${Math.round(view.scale * 100)}%`;
    unsavedTag.textContent = dirty() ? "● unsaved" : "";
    undoBtn.disabled = !undoStack.length;
    redoBtn.disabled = !redoStack.length;
  }

  // ── Undo / redo / mutation helpers ─────────────────────────────────────
  function pushUndo() {
    undoStack.push(JSON.stringify(boxes));
    if (undoStack.length > 100) undoStack.shift();
    redoStack.length = 0;
  }
  function undo() {
    if (!undoStack.length) return;
    redoStack.push(JSON.stringify(boxes));
    boxes = JSON.parse(undoStack.pop());
    selected = Math.min(selected, boxes.length - 1);
    afterMutation();
  }
  function redo() {
    if (!redoStack.length) return;
    undoStack.push(JSON.stringify(boxes));
    boxes = JSON.parse(redoStack.pop());
    selected = Math.min(selected, boxes.length - 1);
    afterMutation();
  }
  function afterMutation() { renderBoxList(); draw(); }

  function deleteBox(i) {
    if (readOnly || i < 0 || !boxes[i]) return;
    pushUndo();
    boxes.splice(i, 1);
    selected = -1;
    afterMutation();
  }

  function setBoxClass(i, classId) {
    if (readOnly || !boxes[i] || boxes[i].class_id === classId) return;
    pushUndo();
    boxes[i].class_id = classId;
    afterMutation();
  }

  async function save() {
    if (readOnly) return;
    try {
      const res = await api.saveBoxes(pid, chipId, boxes);
      baseline = JSON.stringify(boxes);
      toast(`Saved — ${res.n_boxes} box${res.n_boxes === 1 ? "" : "es"}`);
      draw();
    } catch (e) { toast(e.message, "err"); }
  }

  // ── Sidebar rendering ──────────────────────────────────────────────────
  function setTool(name) {
    if (readOnly && name === "draw") return;
    tool = name;
    for (const [key, btn] of Object.entries(toolButtons))
      btn.classList.toggle("active", key === tool);
    canvas.style.cursor = tool === "draw" ? "crosshair" : tool === "pan" ? "grab" : "default";
  }

  function renderClassList() {
    classList.replaceChildren(...classes.map((c, i) =>
      el("div", {
        class: `class-row ${c.class_id === currentClass ? "active" : ""}`,
        onclick: () => {
          currentClass = c.class_id;
          if (selected >= 0) setBoxClass(selected, c.class_id);
          renderClassList();
        },
      },
        el("span", { class: "dot", style: `background:${classColor(c.class_id)}` }),
        c.class_name,
        i < 9 ? el("span", { class: "key" }, String(i + 1)) : null)));
  }

  function renderBoxList() {
    if (!boxes.length) {
      boxList.replaceChildren(el("p", { class: "faint", style: "font-size:12.5px;margin:0" },
        readOnly ? "No boxes." : "No boxes — press B and drag to add one."));
      return;
    }
    boxList.replaceChildren(...boxes.map((b, i) => {
      const select = el("select", {
        onchange: (e) => setBoxClass(i, Number(e.target.value)),
        onclick: (e) => e.stopPropagation(),
        disabled: readOnly ? "" : null,
      }, classes.map((c) => el("option", {
        value: c.class_id, selected: c.class_id === b.class_id ? "" : null,
      }, c.class_name)));
      return el("div", {
        class: `box-row ${i === selected ? "active" : ""}`,
        onclick: () => { selected = i; afterMutation(); },
      },
        el("span", { class: "dot", style: `background:${classColor(b.class_id)}` }),
        select,
        el("span", { class: "faint", style: "font-size:11px" },
          b.feature_id >= 0 ? `#${b.feature_id}` : "new"),
        readOnly ? null : el("button", {
          class: "del", title: "Delete box",
          onclick: (e) => { e.stopPropagation(); deleteBox(i); },
        }, "×"));
    }));
  }

  // ── Hit testing ────────────────────────────────────────────────────────
  function hitHandle(sx, sy) {
    if (selected < 0 || !boxes[selected]) return null;
    for (const [name, [hx, hy]] of Object.entries(handlePoints(boxes[selected])))
      if (Math.abs(sx - hx) <= HIT_PX && Math.abs(sy - hy) <= HIT_PX) return name;
    return null;
  }
  function hitBox(sx, sy) {
    const [ix, iy] = toImage(sx, sy);
    for (let i = boxes.length - 1; i >= 0; i--) {
      const [x, y, w, h] = boxRectPx(boxes[i]);
      if (ix >= x && ix <= x + w && iy >= y && iy <= y + h) return i;
    }
    return -1;
  }

  // ── Pointer interaction ────────────────────────────────────────────────
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    const sx = e.offsetX, sy = e.offsetY;
    const panning = tool === "pan" || spaceHeld || e.button === 1;

    if (panning) { drag = { mode: "pan", last: [sx, sy] }; canvas.style.cursor = "grabbing"; return; }
    if (e.button !== 0) return;

    if (tool === "draw" && !readOnly) {
      const start = toImage(sx, sy);
      drag = { mode: "create", startImg: start, currentImg: start };
      return;
    }

    const handle = readOnly ? null : hitHandle(sx, sy);
    if (handle) {
      pushUndo();
      const [x, y, w, h] = boxRectPx(boxes[selected]);
      drag = { mode: "resize", handle, rect: [x, y, x + w, y + h] };
      return;
    }
    const hit = hitBox(sx, sy);
    if (hit >= 0) {
      selected = hit;
      renderBoxList();
      if (!readOnly) {
        pushUndo();
        const [ix, iy] = toImage(sx, sy);
        const [x, y] = boxRectPx(boxes[hit]);
        drag = { mode: "move", offset: [ix - x, iy - y], moved: false };
      }
      draw();
      return;
    }
    selected = -1;
    renderBoxList();
    draw();
  });

  canvas.addEventListener("pointermove", (e) => {
    const sx = e.offsetX, sy = e.offsetY;
    cursorImg = toImage(sx, sy);
    if (img.width) {
      const [ix, iy] = cursorImg;
      statusPos.textContent = (ix >= 0 && iy >= 0 && ix <= img.width && iy <= img.height)
        ? `x ${Math.round(ix)}, y ${Math.round(iy)}` : "";
    }

    if (!drag) {          // hover cursors
      if (tool === "select") {
        const handle = readOnly ? null : hitHandle(sx, sy);
        canvas.style.cursor = handle
          ? { nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw_: "nesw-resize",
              n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize" }[handle]
          : hitBox(sx, sy) >= 0 ? "move" : "default";
      }
      return;
    }

    if (drag.mode === "pan") {
      view.tx += sx - drag.last[0];
      view.ty += sy - drag.last[1];
      drag.last = [sx, sy];
      draw();
    } else if (drag.mode === "create") {
      drag.currentImg = toImage(sx, sy);
      draw();
    } else if (drag.mode === "move") {
      const b = boxes[selected];
      const [, , w, h] = boxRectPx(b);
      const [ix, iy] = toImage(sx, sy);
      const x = Math.max(0, Math.min(img.width - w, ix - drag.offset[0]));
      const y = Math.max(0, Math.min(img.height - h, iy - drag.offset[1]));
      b.bbox = [(x + w / 2) / img.width, (y + h / 2) / img.height,
                w / img.width, h / img.height];
      drag.moved = true;
      draw();
    } else if (drag.mode === "resize") {
      let [x0, y0, x1, y1] = drag.rect;
      const [ix, iy] = toImage(sx, sy);
      const cx = Math.max(0, Math.min(img.width, ix));
      const cy = Math.max(0, Math.min(img.height, iy));
      if (drag.handle.includes("w")) x0 = cx;
      if (drag.handle.includes("e")) x1 = cx;
      if (drag.handle.includes("n")) y0 = cy;
      if (drag.handle.includes("s") && drag.handle !== "sw_") y1 = cy;
      if (drag.handle === "sw_") { x0 = cx; y1 = cy; }
      const nx0 = Math.min(x0, x1), nx1 = Math.max(x0, x1);
      const ny0 = Math.min(y0, y1), ny1 = Math.max(y0, y1);
      boxes[selected].bbox = [((nx0 + nx1) / 2) / img.width, ((ny0 + ny1) / 2) / img.height,
                              Math.max(nx1 - nx0, 1) / img.width, Math.max(ny1 - ny0, 1) / img.height];
      draw();
    }
  });

  canvas.addEventListener("pointerup", () => {
    if (!drag) return;
    if (drag.mode === "create") {
      const [x0, y0] = drag.startImg, [x1, y1] = drag.currentImg;
      const w = Math.abs(x1 - x0), h = Math.abs(y1 - y0);
      if (w >= MIN_BOX_PX && h >= MIN_BOX_PX) {
        pushUndo();
        boxes.push({
          class_id: currentClass, feature_id: -1,
          bbox: [(Math.min(x0, x1) + w / 2) / img.width,
                 (Math.min(y0, y1) + h / 2) / img.height,
                 w / img.width, h / img.height],
        });
        selected = boxes.length - 1;
        renderBoxList();
      }
    } else if (drag.mode === "move" && !drag.moved) {
      undoStack.pop();          // plain click on a box: no actual change
    }
    drag = null;
    if (tool === "pan") canvas.style.cursor = "grab";
    afterMutation();
  });

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    zoomBy(Math.exp(-e.deltaY * 0.0016), e.offsetX, e.offsetY);
  }, { passive: false });

  canvas.addEventListener("dblclick", () => fitView());

  // ── Keyboard ───────────────────────────────────────────────────────────
  function onKeyDown(e) {
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    const mod = e.metaKey || e.ctrlKey;

    if (e.code === "Space") { spaceHeld = true; canvas.style.cursor = "grab"; e.preventDefault(); return; }
    if (mod && e.key.toLowerCase() === "s") { e.preventDefault(); save(); return; }
    if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
    if (mod && e.key.toLowerCase() === "y") { e.preventDefault(); redo(); return; }
    if (e.key === "v" || e.key === "V") setTool("select");
    else if (e.key === "b" || e.key === "B") setTool("draw");
    else if (e.key === "h" || e.key === "H") setTool("pan");
    else if (e.key === "f" || e.key === "F") fitView();
    else if (e.key === "Escape") { selected = -1; renderBoxList(); draw(); }
    else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); deleteBox(selected); }
    else if (/^[1-9]$/.test(e.key)) {
      const cls = classes[Number(e.key) - 1];
      if (cls) {
        currentClass = cls.class_id;
        if (selected >= 0) setBoxClass(selected, cls.class_id);
        renderClassList();
      }
    } else if (e.key.startsWith("Arrow") && selected >= 0 && !readOnly) {
      e.preventDefault();
      pushUndo();
      const step = (e.shiftKey ? 10 : 1);
      const b = boxes[selected].bbox;
      if (e.key === "ArrowLeft") b[0] -= step / img.width;
      if (e.key === "ArrowRight") b[0] += step / img.width;
      if (e.key === "ArrowUp") b[1] -= step / img.height;
      if (e.key === "ArrowDown") b[1] += step / img.height;
      b[0] = Math.max(b[2] / 2, Math.min(1 - b[2] / 2, b[0]));
      b[1] = Math.max(b[3] / 2, Math.min(1 - b[3] / 2, b[1]));
      draw();
    }
  }
  function onKeyUp(e) {
    if (e.code === "Space") { spaceHeld = false; if (!drag) setTool(tool); }
  }
  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", onKeyUp);

  const beforeUnload = (e) => { if (dirty()) { e.preventDefault(); e.returnValue = ""; } };
  window.addEventListener("beforeunload", beforeUnload);
  setNavGuard(() => !dirty() ||
    confirm("You have unsaved box edits. Leave without saving?"));

  // ── Init ───────────────────────────────────────────────────────────────
  setTool("select");
  renderClassList();
  renderBoxList();
  draw();

  return () => {
    window.removeEventListener("keydown", onKeyDown);
    window.removeEventListener("keyup", onKeyUp);
    window.removeEventListener("beforeunload", beforeUnload);
    resizeObserver.disconnect();
  };
}
