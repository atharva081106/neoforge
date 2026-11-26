/**
 * Cloudflare Worker entrypoint for NeuroForge edge SPA + /api/* backend proxy.
 * Serves frontend/dist via Workers Static Assets and streams /api/* calls to BACKEND_ORIGIN.
 */

const EDGE_SECURITY_HEADERS = {
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "no-referrer",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Resource-Policy": "same-origin",
  "Content-Security-Policy":
    "default-src 'self'; " +
    "script-src 'self'; " +
    "style-src 'self'; " +
    "img-src 'self' data:; " +
    "font-src 'self'; " +
    "connect-src 'self'; " +
    "object-src 'none'; " +
    "base-uri 'self'; " +
    "frame-ancestors 'none'; " +
    "form-action 'self'",
};

function withEdgeSecurityHeaders(response) {
  const headers = new Headers(response.headers);
  for (const [key, value] of Object.entries(EDGE_SECURITY_HEADERS)) {
    if (!headers.has(key)) {
      headers.set(key, value);
    }
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

function parseBackendOrigin(rawOrigin) {
  const trimmed = typeof rawOrigin === "string" ? rawOrigin.trim().replace(/\/+$/, "") : "";
  if (!trimmed) {
    return null;
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
      return null;
    }
    return parsed.origin;
  } catch {
    return null;
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (url.pathname.startsWith("/api/")) {
      const origin = parseBackendOrigin(env.BACKEND_ORIGIN);
      if (!origin) {
        return Response.json(
          {
            error_type: "BackendNotConfigured",
            detail:
              "BACKEND_ORIGIN is not set on the Cloudflare Worker. Deploy the Render/Docker API service or tunnel and configure BACKEND_ORIGIN.",
          },
          {
            status: 503,
            headers: { "Cache-Control": "no-store" },
          },
        );
      }

      const targetUrl = `${origin}${url.pathname}${url.search}`;
      const forwardHeaders = new Headers();
      for (const headerName of ["accept", "content-type"]) {
        const val = request.headers.get(headerName);
        if (val) forwardHeaders.set(headerName, val);
      }

      const hasBody = request.method !== "GET" && request.method !== "HEAD";
      try {
        const upstream = await fetch(targetUrl, {
          method: request.method,
          headers: forwardHeaders,
          body: hasBody ? request.body : undefined,
        });
        const respHeaders = new Headers(upstream.headers);
        respHeaders.set("Cache-Control", "no-store");
        return new Response(upstream.body, {
          status: upstream.status,
          statusText: upstream.statusText,
          headers: respHeaders,
        });
      } catch (err) {
        console.error(
          JSON.stringify({
            event: "backend_proxy_error",
            path: url.pathname,
            error: err instanceof Error ? err.message : String(err),
          }),
        );
        return Response.json(
          {
            error_type: "BackendUnavailable",
            detail:
              "Could not reach the Python ML backend at BACKEND_ORIGIN. If using Render free tier, wait ~30-60s for cold wake-up and retry.",
          },
          {
            status: 502,
            headers: { "Cache-Control": "no-store" },
          },
        );
      }
    }

    const assetResponse = await env.ASSETS.fetch(request);
    return withEdgeSecurityHeaders(assetResponse);
  },
};
