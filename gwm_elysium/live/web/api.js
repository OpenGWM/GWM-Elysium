const API_BASE = (() => {
  const p = location.pathname.replace(/\/index\.html$/i, "");
  return p.endsWith("/") ? p.slice(0, -1) : p;
})();
export const apiUrl = (path) => `${API_BASE}${path.startsWith("/") ? path : "/" + path}`;
export const wsUrl = (path) => {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.host}${API_BASE}${path.startsWith("/") ? path : "/" + path}`;
};

export async function request(path, data) {
  const response = await fetch(apiUrl(path), data === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({}));
    const message = Array.isArray(detail) ? detail.map(item => item.msg).join("，") : detail;
    throw new Error(message || response.statusText);
  }
  return response.json();
}

export function stopRemote(sid) {
  return fetch(apiUrl(`/api/stop/${sid}`), { method: "POST", keepalive: true });
}
