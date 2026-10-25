// HTTP Basic Auth for every route of the published Library (publish.py), a Cloudflare Pages site.
//
// Credentials come from the `LIBRARY_CREDENTIALS` environment variable (set as a
// Pages *secret*), formatted as a comma-separated list of `user:password`
// pairs, e.g. "alice:hunter2,bob:s3cret". Any matching pair is accepted.
//
// Notes:
//   * Passwords may contain ":" (we split each pair on the FIRST colon only),
//     but not "," (that separates pairs) — avoid commas in passwords.
//   * Fail closed: if `LIBRARY_CREDENTIALS` is unset/empty, every request is
//     denied. A misconfiguration locks the site rather than exposing it.

export async function onRequest(context) {
  const { request, env, next } = context;

  const configured = (env.LIBRARY_CREDENTIALS || "").trim();
  if (!configured) return unauthorized(); // fail closed

  const header = request.headers.get("Authorization") || "";
  const [scheme, encoded] = header.split(" ");
  if (scheme !== "Basic" || !encoded) return unauthorized();

  let decoded;
  try {
    // the browser sends the login as UTF-8: decode its bytes as such, not one char per byte
    decoded = new TextDecoder().decode(Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0)));
  } catch {
    return unauthorized();
  }

  const sep = decoded.indexOf(":");
  if (sep === -1) return unauthorized();
  const user = decoded.slice(0, sep);
  const pass = decoded.slice(sep + 1);

  let ok = false;
  for (const raw of configured.split(",")) {
    const pair = raw.trim();
    const s = pair.indexOf(":");
    if (s === -1) continue;
    const u = pair.slice(0, s);
    const p = pair.slice(s + 1);
    // Evaluate both halves every time (avoid short-circuit timing leaks).
    const uOk = timingSafeEqual(user, u);
    const pOk = timingSafeEqual(pass, p);
    if (uOk && pOk) ok = true;
  }

  return ok ? next() : unauthorized();
}

function unauthorized() {
  return new Response("Authentication required.", {
    status: 401,
    headers: {
      "WWW-Authenticate": 'Basic realm="Library", charset="UTF-8"',
      "Cache-Control": "no-store",
    },
  });
}

function timingSafeEqual(a, b) {
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  if (ab.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ab.length; i++) diff |= ab[i] ^ bb[i];
  return diff === 0;
}
