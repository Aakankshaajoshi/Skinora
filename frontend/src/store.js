/** Small per-browser preferences. Everything here is optional, so blocked storage is ignored. */
export function read(key, fallback) {
  try { return JSON.parse(localStorage.getItem("skinora_" + key)) ?? fallback; } catch { return fallback; }
}
export function write(key, value) {
  try { localStorage.setItem("skinora_" + key, JSON.stringify(value)); } catch { /* keep in memory only */ }
}
export function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  write("look", theme);
  document.querySelector("meta[name=theme-color]")?.setAttribute("content", theme === "dark" ? "#110d20" : "#221850");
}
