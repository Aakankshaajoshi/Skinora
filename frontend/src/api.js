const BASE = import.meta.env.VITE_API_URL || "";
const KEY = "skinora_token";
let token = null;
try { token = localStorage.getItem(KEY); } catch { /* storage may be blocked */ }

export const hasToken = () => !!token;
export function setToken(t) {
  token = t;
  try { t ? localStorage.setItem(KEY, t) : localStorage.removeItem(KEY); } catch { /* keep in memory */ }
}

export async function api(path, { method = "GET", json, form, blob } = {}) {
  const headers = {};
  if (token) headers.Authorization = "Bearer " + token;
  if (json) headers["Content-Type"] = "application/json";
  let r;
  try {
    r = await fetch(BASE + "/api" + path, { method, headers, body: json ? JSON.stringify(json) : form });
  } catch {
    throw new Error("The server is not reachable. Check that the backend is running.");
  }
  if (r.status === 401 && token && path !== "/auth/login") {
    setToken(null);
    window.dispatchEvent(new Event("skinora-signed-out"));
  }
  if (!r.ok) {
    let d = null;
    try { d = (await r.json()).detail; } catch { /* no JSON body */ }
    if (Array.isArray(d)) d = d.map((x) => x.msg.replace(/^Value error, /, "")).join(" ");
    throw new Error(d || "Something went wrong (" + r.status + ").");
  }
  if (r.status === 204) return null;
  return blob ? r.blob() : r.json();
}

export const figure = (name) => BASE + "/api/models/figures/" + name;
export const words = (s) => (s || "").replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
export const day = (d, year) => new Date(d).toLocaleDateString([], { day: "numeric", month: "short", ...(year && { year: "numeric" }) });
export const stamp = (d) => new Date(d).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
// Model probabilities are never exactly 0 or 1, so the ends are shown as bounds.
export const share = (v) => (v < 0.01 ? "<1%" : v > 0.99 ? ">99%" : pct(v));
export const pct = (v, n = 0) => (v == null ? "n/a" : (v * 100).toFixed(n) + "%");
export function save(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
