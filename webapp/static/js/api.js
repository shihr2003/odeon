// Thin fetch wrapper over the ODEON Web JSON API.
// Every call resolves to parsed JSON or throws Error(detail).

async function request(method, url, body) {
  const res = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* keep */ }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  projects: () => request("GET", "api/projects"),
  addProject: (name, preparedDir) =>
    request("POST", "api/projects", { name, prepared_dir: preparedDir }),
  project: (id) => request("GET", `api/projects/${id}`),
  removeProject: (id) => request("DELETE", `api/projects/${id}`),

  chips: (id, params) =>
    request("GET", `api/projects/${id}/chips?` + new URLSearchParams(params)),
  chip: (id, chipId) =>
    request("GET", `api/projects/${id}/chips/${encodeURIComponent(chipId)}`),
  chipImageUrl: (id, chipId, thumb = false) =>
    `api/projects/${id}/chips/${encodeURIComponent(chipId)}/image` +
    (thumb ? "?thumb=true" : ""),
  saveBoxes: (id, chipId, boxes) =>
    request("PUT",
      `api/projects/${id}/chips/${encodeURIComponent(chipId)}/boxes`, { boxes }),

  features: (id, params) =>
    request("GET", `api/projects/${id}/features?` + new URLSearchParams(params)),
  cropUrl: (id, featureId, margin) =>
    `api/projects/${id}/features/${featureId}/crop?margin=${margin}`,
  setAttributes: (id, featureId, values) =>
    request("PUT", `api/projects/${id}/features/${featureId}/attributes`,
      { values }),
  addAttribute: (id, name) =>
    request("POST", `api/projects/${id}/attributes`, { name }),
};
