// Who is using the app: a signed-in account, or an anonymous guest session.
// The identity is attached to every API call so each person only sees their own
// datasets and runs.

const TOKEN_KEY = "automl.token";
const USER_KEY = "automl.user";
const GUEST_KEY = "automl.guest";
const memoryStorage = new Map();

function read(key) {
  try { return window.localStorage.getItem(key); } catch { return memoryStorage.get(key) ?? null; }
}
function write(key, value) {
  if (value === null || value === undefined) memoryStorage.delete(key);
  else memoryStorage.set(key, value);
  try {
    if (value === null || value === undefined) window.localStorage.removeItem(key);
    else window.localStorage.setItem(key, value);
  } catch { /* storage unavailable: identity just lasts for this tab */ }
}

let memoryGuest = null;

export function getGuestId() {
  let id = read(GUEST_KEY) || memoryGuest;
  if (!id) {
    const bytes = new Uint8Array(12);
    (window.crypto || window.msCrypto).getRandomValues(bytes);
    id = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    memoryGuest = id;
    write(GUEST_KEY, id);
  }
  return id;
}

export function getToken() { return read(TOKEN_KEY); }

export function getUser() {
  try { return JSON.parse(read(USER_KEY) || "null"); } catch { return null; }
}

export function setSession(token, user) {
  write(TOKEN_KEY, token);
  write(USER_KEY, JSON.stringify(user));
  window.dispatchEvent(new Event("automl-session"));
}

export function clearSession() {
  write(TOKEN_KEY, null);
  write(USER_KEY, null);
  window.dispatchEvent(new Event("automl-session"));
}

export function identityHeaders() {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : { "X-Guest-Id": getGuestId() };
}

// Plain links (downloads) cannot send headers, so identity travels in the URL.
export function withIdentity(url) {
  const token = getToken();
  const extra = token ? `access_token=${encodeURIComponent(token)}` : `guest_id=${encodeURIComponent(getGuestId())}`;
  return url + (url.includes("?") ? "&" : "?") + extra;
}

// Older services call fetch() directly. Wrapping fetch once means every call to
// our API carries the identity without touching each service.
export function installIdentity() {
  if (window.__automlIdentityInstalled) return;
  window.__automlIdentityInstalled = true;
  const original = window.fetch.bind(window);
  window.fetch = (input, init = {}) => {
    const url = typeof input === "string" ? input : input?.url || "";
    let isOwnApi = false;
    try {
      const target = new URL(url, window.location.origin);
      isOwnApi = target.origin === window.location.origin && target.pathname.startsWith("/api/");
    } catch { /* leave unsupported fetch inputs unchanged */ }
    if (isOwnApi) {
      const headers = new Headers(init.headers || (typeof input !== "string" ? input.headers : undefined) || {});
      Object.entries(identityHeaders()).forEach(([k, v]) => { if (!headers.has(k)) headers.set(k, v); });
      init = { ...init, headers };
    }
    return original(input, init);
  };
}
