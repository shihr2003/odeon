// Small shared UI helpers: element builder, toasts, class colors.

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "dataset") Object.assign(node.dataset, value);
    else node.setAttribute(key, value);
  }
  for (const child of children.flat(2)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(child));
  }
  return node;
}

export function toast(message, kind = "ok") {
  const box = document.getElementById("toasts");
  const item = el("div", { class: `toast ${kind === "err" ? "err" : ""}` }, message);
  box.append(item);
  setTimeout(() => item.remove(), kind === "err" ? 5200 : 2600);
}

// Muted, professional colors for detection classes (cycles past 8).
export const CLASS_COLORS = [
  "#96502a", "#3d6b8e", "#3e7350", "#8a5a8f",
  "#a8792a", "#527d7b", "#a63d2f", "#5c5f8e",
];
export const classColor = (id) =>
  CLASS_COLORS[((id % CLASS_COLORS.length) + CLASS_COLORS.length) % CLASS_COLORS.length];

export const fmt = (n) => (n ?? 0).toLocaleString("en-US");

export function debounce(fn, ms = 250) {
  let timer;
  return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), ms); };
}

// Declarative form builder: each call adds a labeled input to `rows` and a
// typed getter to `values()`. Keeps the pipeline-config forms readable.
export function formBuilder() {
  const getters = {};
  const rows = [];
  const add = (name, label, input, get) => {
    getters[name] = get;
    rows.push(el("div", { class: "form-field" },
      el("label", { class: "lbl" }, label), input));
    return input;
  };
  return {
    rows,
    text(name, label, value = "", attrs = {}) {
      const input = el("input", { class: "field", value, ...attrs });
      return add(name, label, input, () => input.value.trim());
    },
    num(name, label, value, attrs = {}) {
      const input = el("input", { class: "field", type: "number", value, ...attrs });
      return add(name, label, input, () => Number(input.value));
    },
    select(name, label, options, selected) {
      const input = el("select", { class: "field" },
        options.map((o) => {
          const [value, text] = Array.isArray(o) ? o : [o, o];
          return el("option", { value, selected: value === selected ? "" : null }, text);
        }));
      return add(name, label, input, () => input.value);
    },
    check(name, label, checked = false) {
      const input = el("input", { type: "checkbox" });
      input.checked = checked;
      rows.push(el("label", { class: "form-check" }, input, label));
      getters[name] = () => input.checked;
      return input;
    },
    values() {
      return Object.fromEntries(
        Object.entries(getters).map(([name, get]) => [name, get()]));
    },
  };
}

export const STATUS_LABELS = {
  running: "running", succeeded: "done", failed: "failed", canceled: "canceled",
};
export const statusPill = (status) =>
  el("span", { class: `status-pill ${status}` },
    status === "running" ? el("span", { class: "spin" }) : null,
    STATUS_LABELS[status] || status);
