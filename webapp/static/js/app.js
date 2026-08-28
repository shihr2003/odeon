// ODEON Web — hash router and top bar shell.
// Each view module exports render(root, ...params) and may return a cleanup
// function, called before the next navigation.

import { el } from "./ui.js";
import { api } from "./api.js";
import * as home from "./views/home.js";
import * as projects from "./views/projects.js";
import * as overview from "./views/overview.js";
import * as chips from "./views/chips.js";
import * as editor from "./views/editor.js";
import * as attributes from "./views/attributes.js";
import * as prepare from "./views/prepare.js";
import * as augment from "./views/augment.js";
import * as train from "./views/train.js";
import * as jobsView from "./views/jobs.js";
import * as results from "./views/results.js";

const routes = [
  { re: /^#?\/?$/, view: home },
  { re: /^#\/projects$/, view: projects },
  { re: /^#\/prepare$/, view: prepare },
  { re: /^#\/jobs\/([^/]+)$/, view: jobsView },
  { re: /^#\/jobs$/, view: jobsView },
  { re: /^#\/p\/([^/]+)$/, view: overview },
  { re: /^#\/p\/([^/]+)\/chips$/, view: chips },
  { re: /^#\/p\/([^/]+)\/edit\/(.+)$/, view: editor },
  { re: /^#\/p\/([^/]+)\/attributes$/, view: attributes },
  { re: /^#\/p\/([^/]+)\/augment$/, view: augment },
  { re: /^#\/p\/([^/]+)\/train$/, view: train },
  { re: /^#\/p\/([^/]+)\/results\/([^/]+)$/, view: results },
  { re: /^#\/p\/([^/]+)\/results$/, view: results },
];

let cleanup = null;       // current view's cleanup fn
let navGuard = null;      // returns false to block navigation (unsaved edits)
let currentHash = location.hash || "#/";
let ignoreNextHashChange = false;

export function setNavGuard(fn) { navGuard = fn; }

const projectNames = {};  // pid -> name, for the top bar

async function projectName(pid) {
  if (!projectNames[pid]) {
    try { projectNames[pid] = (await api.project(pid)).project.name; }
    catch { projectNames[pid] = pid; }
  }
  return projectNames[pid];
}

function jobsLink() {
  const badge = el("span", { class: "jobs-badge", style: "display:none" });
  const link = el("a", { href: "#/jobs" }, "Jobs", badge);
  api.jobs({ limit: 1 }).then(({ running }) => {
    if (running > 0) { badge.textContent = running; badge.style.display = ""; }
  }).catch(() => {});
  return link;
}

function renderTopbar(pid, section) {
  const bar = document.getElementById("topbar");
  bar.replaceChildren(
    el("a", { class: "brand", href: "#/" },
      el("span", { class: "mark" }, "◈"), "ODEON",
      el("span", { class: "ver" }, "web")),
  );
  const tab = (href, text, active) =>
    el("a", { href, class: active ? "active" : "" }, text);
  if (pid) {
    const label = el("div", { class: "topbar-project" }, "…");
    projectName(pid).then((name) => { label.textContent = name; });
    bar.append(
      label,
      el("nav", { class: "tabs" },
        tab(`#/p/${pid}`, "Overview", section === "overview"),
        tab(`#/p/${pid}/chips`, "Chips", section === "chips" || section === "edit"),
        tab(`#/p/${pid}/attributes`, "Attributes", section === "attributes"),
        tab(`#/p/${pid}/augment`, "Augment", section === "augment"),
        tab(`#/p/${pid}/train`, "Train", section === "train"),
        tab(`#/p/${pid}/results`, "Results", section === "results"),
        jobsLink(),
        el("a", { href: "#/projects" }, "Projects"),
      ),
    );
  } else {
    bar.append(el("nav", { class: "tabs" },
      tab("#/", "Home", location.hash === "#/" || !location.hash),
      tab("#/prepare", "New dataset", location.hash === "#/prepare"),
      jobsLink(),
      tab("#/projects", "Projects", location.hash === "#/projects"),
    ));
  }
}

async function route() {
  if (ignoreNextHashChange) { ignoreNextHashChange = false; return; }
  if (navGuard && !navGuard()) {          // view vetoed navigation: restore hash
    ignoreNextHashChange = true;
    location.hash = currentHash;
    return;
  }
  navGuard = null;
  if (cleanup) { try { cleanup(); } catch { /* view already gone */ } cleanup = null; }
  currentHash = location.hash || "#/";

  const root = document.getElementById("view");
  root.className = "";
  root.replaceChildren();

  for (const { re, view } of routes) {
    const match = currentHash.match(re);
    if (match) {
      const isProject = currentHash.startsWith("#/p/");
      const pid = isProject ? match[1] : null;
      const section = !isProject ? null
        : currentHash.includes("/edit/") ? "edit"
        : currentHash.endsWith("/chips") ? "chips"
        : currentHash.endsWith("/attributes") ? "attributes"
        : currentHash.endsWith("/augment") ? "augment"
        : currentHash.endsWith("/train") ? "train"
        : currentHash.includes("/results") ? "results"
        : "overview";
      renderTopbar(pid, section);
      try {
        cleanup = (await view.render(root, ...match.slice(1))) || null;
      } catch (e) {
        root.replaceChildren(el("div", { class: "empty" },
          el("h3", {}, "Something went wrong"),
          el("p", {}, e.message),
          el("a", { class: "btn ghost", href: "#/projects" }, "Back to projects")));
      }
      return;
    }
  }
  location.hash = "#/";
}

window.addEventListener("hashchange", route);
route();
