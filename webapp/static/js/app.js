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

const routes = [
  { re: /^#?\/?$/, view: home },
  { re: /^#\/projects$/, view: projects },
  { re: /^#\/p\/([^/]+)$/, view: overview },
  { re: /^#\/p\/([^/]+)\/chips$/, view: chips },
  { re: /^#\/p\/([^/]+)\/edit\/(.+)$/, view: editor },
  { re: /^#\/p\/([^/]+)\/attributes$/, view: attributes },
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

function renderTopbar(pid, section) {
  const bar = document.getElementById("topbar");
  bar.replaceChildren(
    el("a", { class: "brand", href: "#/" },
      el("span", { class: "mark" }, "◈"), "ODEON",
      el("span", { class: "ver" }, "web")),
  );
  if (pid) {
    const label = el("div", { class: "topbar-project" }, "…");
    projectName(pid).then((name) => { label.textContent = name; });
    const tab = (href, text, active) =>
      el("a", { href, class: active ? "active" : "" }, text);
    bar.append(
      label,
      el("nav", { class: "tabs" },
        tab(`#/p/${pid}`, "Overview", section === "overview"),
        tab(`#/p/${pid}/chips`, "Chips", section === "chips" || section === "edit"),
        tab(`#/p/${pid}/attributes`, "Attributes", section === "attributes"),
        el("span", { class: "soon", title: "Planned: run training and inference from the browser" },
          "Training", el("em", {}, "soon")),
        el("a", { href: "#/projects" }, "Projects"),
      ),
    );
  } else {
    bar.append(el("nav", { class: "tabs" },
      el("a", { href: "#/", class: location.hash === "#/" || !location.hash ? "active" : "" }, "Home"),
      el("a", { href: "#/projects", class: location.hash === "#/projects" ? "active" : "" }, "Projects"),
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
      const pid = match[1];
      const section = currentHash.includes("/edit/") ? "edit"
        : currentHash.endsWith("/chips") ? "chips"
        : currentHash.endsWith("/attributes") ? "attributes"
        : pid ? "overview" : null;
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
