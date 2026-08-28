// Jobs: list of background runs, and a detail page with live log tail,
// training curves (for train jobs) and links to outputs. Polls while running.

import { api } from "../api.js";
import { el, toast, statusPill, classColor } from "../ui.js";

const TYPE_LABELS = { prepare: "Data preparation", augment: "Augmentation",
  train_od: "OD training", train_ma: "MA training", infer: "Inference" };

// ── Tiny SVG line chart ──────────────────────────────────────────────────
function lineChart(rows, keys, width = 420, height = 150) {
  const series = keys
    .map((key, i) => ({
      key, color: classColor(i),
      points: rows.map((r, x) => [x, r[key]]).filter(([, y]) => y !== null && isFinite(y)),
    }))
    .filter((s) => s.points.length > 0);
  if (!series.length) return null;

  const xs = series.flatMap((s) => s.points.map((p) => p[0]));
  const ys = series.flatMap((s) => s.points.map((p) => p[1]));
  const xMax = Math.max(...xs, 1);
  const yMin = Math.min(...ys, 0);
  const yMax = Math.max(...ys) || 1;
  const pad = 8;
  const sx = (x) => pad + (x / xMax) * (width - pad * 2);
  const sy = (y) => height - pad - ((y - yMin) / (yMax - yMin || 1)) * (height - pad * 2);

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "chart");
  for (const s of series) {
    const poly = document.createElementNS(svg.namespaceURI, "polyline");
    poly.setAttribute("points", s.points.map(([x, y]) => `${sx(x)},${sy(y)}`).join(" "));
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", s.color);
    poly.setAttribute("stroke-width", "2");
    svg.append(poly);
  }
  const legend = el("div", { class: "row wrap", style: "gap:10px;margin-top:6px" },
    series.map((s) => {
      const last = s.points[s.points.length - 1][1];
      return el("span", { class: "badge" },
        el("span", { class: "dot", style: `background:${s.color}` }),
        `${s.key.replace(/^(train|val|metrics)\//, "$1 ")}: ${last.toFixed(3)}`);
    }));
  return el("div", {}, svg, legend);
}

function chartsFor(metrics) {
  const { columns, rows } = metrics;
  if (!rows.length) return null;
  const lossKeys = columns.filter((c) => c.includes("loss"));
  const qualityKeys = columns.filter((c) =>
    /mAP|precision|recall|f1/i.test(c));
  const cards = [];
  const lossChart = lineChart(rows, lossKeys);
  const qualityChart = lineChart(rows, qualityKeys);
  if (lossChart) cards.push(el("div", { class: "card chart-card" },
    el("h4", {}, "Loss"), lossChart));
  if (qualityChart) cards.push(el("div", { class: "card chart-card" },
    el("h4", {}, "Validation quality"), qualityChart));
  return cards.length
    ? el("div", { class: "row wrap", style: "align-items:stretch;gap:14px" }, cards)
    : null;
}

// ── Job detail ───────────────────────────────────────────────────────────
async function renderDetail(root, jobId) {
  let record = await api.job(jobId);

  const pill = el("span", {}, statusPill(record.status));
  const logPane = el("pre", { class: "log-pane" }, "…");
  const chartsBox = el("div", { style: "margin:14px 0" });
  const outputsBox = el("div", {});
  const cancelBtn = el("button", {
    class: "btn ghost small",
    onclick: async () => {
      if (!confirm("Stop this job?")) return;
      try { record = await api.cancelJob(jobId); refreshHeader(); }
      catch (e) { toast(e.message, "err"); }
    },
  }, "Cancel");

  function refreshHeader() {
    pill.replaceChildren(statusPill(record.status));
    cancelBtn.style.display = record.status === "running" ? "" : "none";
    outputsBox.replaceChildren(...outputsFor(record));
  }

  function outputsFor(r) {
    const out = [];
    if (r.error) out.push(el("pre", { class: "log-pane", style: "max-height:150px" }, r.error));
    if (r.status !== "succeeded") return out;
    const o = r.outputs || {};
    if (r.type === "prepare" && o.project_id)
      out.push(el("a", { class: "btn accent small", href: `#/p/${o.project_id}` },
        "Open the new project"));
    if (r.type === "augment" && o.project_id)
      out.push(el("a", { class: "btn accent small", href: `#/p/${o.project_id}/chips` },
        `View chips (${o.n_augmented ?? "?"} augmented)`));
    if (o.weights)
      out.push(el("div", { class: "row", style: "gap:8px" },
        el("span", { class: "badge acc" }, "weights"),
        el("span", { class: "mono", style: "font-size:12px;word-break:break-all" }, o.weights)));
    if (r.type === "infer" && r.project_id)
      out.push(el("a", {
        class: "btn accent small",
        href: `#/p/${r.project_id}/results/${r.id}`,
      }, `View results (${o.n_detections ?? "?"} detections)`));
    return out;
  }

  const configChips = Object.entries(record.config || {})
    .filter(([k, v]) => v !== "" && v !== null && k !== "project_id")
    .slice(0, 14)
    .map(([k, v]) => el("span", { class: "badge", title: String(v) },
      `${k}: ${Array.isArray(v) ? v.join(",") : String(v).split("/").pop()}`));

  root.append(
    el("div", { class: "page-head" },
      el("div", { class: "row" },
        el("h2", {}, record.title), pill, el("span", { class: "spacer" }),
        cancelBtn,
        el("a", { class: "btn ghost small", href: "#/jobs" }, "All jobs")),
      el("p", { class: "muted" },
        `${TYPE_LABELS[record.type] || record.type} · started ${record.created.replace("T", " ")}`)),
    el("div", { class: "row wrap", style: "gap:6px;margin-bottom:14px" }, configChips),
    outputsBox,
    chartsBox,
    el("div", { class: "section-title" }, "Log"),
    logPane,
  );
  refreshHeader();

  let timer = null;
  async function poll() {
    try {
      const [{ log }, metrics] = await Promise.all([
        api.jobLog(jobId),
        record.type.startsWith("train") ? api.jobMetrics(jobId)
          : Promise.resolve(null),
      ]);
      const atBottom =
        logPane.scrollTop + logPane.clientHeight >= logPane.scrollHeight - 30;
      logPane.textContent = log || "(no output yet)";
      if (atBottom) logPane.scrollTop = logPane.scrollHeight;
      if (metrics) {
        const charts = chartsFor(metrics);
        chartsBox.replaceChildren(...(charts ? [charts] : []));
      }
      const previous = record.status;
      record = await api.job(jobId);
      if (record.status !== previous) refreshHeader();
      if (record.status !== "running") { clearInterval(timer); timer = null; }
    } catch { /* transient poll error — keep trying */ }
  }
  await poll();
  logPane.scrollTop = logPane.scrollHeight;
  if (record.status === "running") timer = setInterval(poll, 2500);

  return () => { if (timer) clearInterval(timer); };
}

// ── Job list ─────────────────────────────────────────────────────────────
async function renderList(root) {
  const list = el("div", { class: "runs-list" });

  async function refresh() {
    const { jobs: records } = await api.jobs({ limit: 100 });
    list.replaceChildren(...(records.length
      ? records.map((r) => el("a", { class: "run-row", href: `#/jobs/${r.id}` },
          statusPill(r.status),
          el("span", {}, r.title),
          el("span", { class: "badge" }, TYPE_LABELS[r.type] || r.type),
          el("span", { class: "spacer" }),
          el("span", { class: "faint", style: "font-size:12px" },
            r.created.replace("T", " "))))
      : [el("div", { class: "empty" },
          el("h3", {}, "No jobs yet"),
          el("p", {}, "Prepare a dataset, start a training run or launch " +
            "inference — background work shows up here."))]));
    return records.some((r) => r.status === "running");
  }

  root.append(
    el("div", { class: "page-head" },
      el("h2", {}, "Jobs"),
      el("p", {}, "Background pipeline runs: data preparation, training and " +
        "inference. Click a job for live logs.")),
    list);

  const anyRunning = await refresh();
  let timer = anyRunning ? setInterval(async () => {
    if (!(await refresh().catch(() => true))) { clearInterval(timer); timer = null; }
  }, 4000) : null;
  return () => { if (timer) clearInterval(timer); };
}

export async function render(root, jobId) {
  return jobId ? renderDetail(root, jobId) : renderList(root);
}
