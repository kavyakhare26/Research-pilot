/**
 * Central API client connected to the FastAPI ResearchPilot backend.
 * Uses exact endpoint paths and response schemas defined in backend/main.py & backend/models.py.
 */

const RAW_VITE_API_URL = String(import.meta.env.VITE_API_URL || "").trim().replace(/\/+$/, "");
const IS_PROD = Boolean(import.meta.env.PROD);

export const API_CONFIG_ERROR =
  IS_PROD && !RAW_VITE_API_URL
    ? "Frontend environment variable VITE_API_URL is not configured for production."
    : "";

export const API_BASE_URL = RAW_VITE_API_URL || (IS_PROD ? "" : "http://localhost:8000");
const TOKEN_STORAGE_KEY = "rp_access_token";

export function buildApiUrl(path) {
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE_URL}${normalizedPath}`;
}

export function getStoredToken() {
  return localStorage.getItem(TOKEN_STORAGE_KEY);
}

export function setStoredToken(token) {
  if (token) {
    localStorage.setItem(TOKEN_STORAGE_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  }
}

export class ApiError extends Error {
  constructor(message, status, detail, kind = "api") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.kind = kind; // "config" | "offline" | "cors" | "network" | "server" | "rate_limit" | "auth" | "api"
  }
}

// Cached/deduplicated health probe state (10s TTL) to avoid repeated network spam
let _healthCache = { checkedAt: 0, result: null };
let _healthInFlight = null;

export const healthApi = {
  check: async ({ force = false } = {}) => {
    if (API_CONFIG_ERROR) {
      return { ok: false, status: 0, kind: "config", error: API_CONFIG_ERROR, data: null };
    }
    const now = Date.now();
    if (!force && _healthCache.result && now - _healthCache.checkedAt < 10_000) {
      return _healthCache.result;
    }
    if (!force && _healthInFlight) {
      return _healthInFlight;
    }

    _healthInFlight = (async () => {
      try {
        const res = await fetch(buildApiUrl("/health"), { method: "GET" });
        const data = (res.headers.get("content-type") || "").includes("application/json")
          ? await res.json().catch(() => null)
          : null;
        const result = res.ok
          ? { ok: true, status: res.status, kind: "ok", error: "", data }
          : { ok: false, status: res.status, kind: "server", error: `Backend health check returned HTTP ${res.status}.`, data };
        _healthCache = { checkedAt: Date.now(), result };
        return result;
      } catch {
        const result = { ok: false, status: 0, kind: "network", error: `Cannot reach ${API_BASE_URL}/health`, data: null };
        _healthCache = { checkedAt: Date.now(), result };
        return result;
      } finally {
        _healthInFlight = null;
      }
    })();

    return _healthInFlight;
  },
};

async function diagnoseNetworkFailure(rawErr) {
  if (API_CONFIG_ERROR) {
    return new ApiError(API_CONFIG_ERROR, 0, null, "config");
  }
  if (typeof navigator !== "undefined" && navigator.onLine === false) {
    return new ApiError("You appear to be offline. Check your internet connection and try again.", 0, null, "offline");
  }

  // Probe /health with mode: "cors" first so a Render cold-start 502 or request timeout
  // is not falsely blamed on CORS when CORS itself is already succeeding.
  try {
    const corsProbe = await fetch(buildApiUrl("/health"), { method: "GET", mode: "cors" });
    if (corsProbe.ok) {
      return new ApiError(
        `Request to ${API_BASE_URL} was interrupted (${rawErr?.message || "connection reset or backend timeout"}), although the server is reachable. Please retry.`,
        0,
        null,
        "network"
      );
    }
    return new ApiError(
      `Backend returned HTTP ${corsProbe.status} while checking health. On Render Free, the service may be restarting or waking up—wait ~30s and retry.`,
      corsProbe.status,
      null,
      "server"
    );
  } catch {
    // Only fall back to no-cors when /health itself also failed in CORS mode
    try {
      await fetch(buildApiUrl("/health"), { method: "GET", mode: "no-cors" });
      const origin = typeof window !== "undefined" ? window.location.origin : "this origin";
      return new ApiError(
        `Request from ${origin} to ${API_BASE_URL} was blocked by CORS or a sleeping/restarting Render edge proxy (502 without CORS headers). Wait ~30s and retry, or verify CORS_ORIGINS / CORS_ORIGIN_REGEX.`,
        0,
        null,
        "cors"
      );
    } catch {
      return new ApiError(
        `Cannot reach backend API at ${API_BASE_URL} (${rawErr?.message || "network error"}). If deployed on Render Free, the instance may be waking up—wait ~30s and retry.`,
        0,
        null,
        "network"
      );
    }
  }
}

function buildHttpApiError(status, detail) {
  const msg = typeof detail === "string" ? detail : JSON.stringify(detail);
  if (status === 401) {
    return new ApiError(msg || "Unauthorized. Please check your access token.", status, detail, "auth");
  }
  if (status === 429) {
    return new ApiError(msg || "Rate limit exceeded. Please wait a moment and try again.", status, detail, "rate_limit");
  }
  if (status >= 500) {
    return new ApiError(`Backend server error (HTTP ${status}): ${msg}`, status, detail, "server");
  }
  return new ApiError(msg || `Request failed with status ${status}`, status, detail, "api");
}

async function apiRequest(path, options = {}) {
  if (API_CONFIG_ERROR) {
    throw new ApiError(API_CONFIG_ERROR, 0, null, "config");
  }

  const token = getStoredToken();
  const headers = {
    ...(options.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
    ...(options.headers || {}),
  };

  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let response;
  try {
    response = await fetch(buildApiUrl(path), {
      ...options,
      headers,
    });
  } catch (networkErr) {
    throw await diagnoseNetworkFailure(networkErr);
  }

  if (response.status === 204) {
    return null;
  }

  let data = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    data = await response.json();
  } else {
    const text = await response.text();
    data = text ? { detail: text } : null;
  }

  if (!response.ok) {
    if (response.status === 401) {
      setStoredToken(null);
      window.dispatchEvent(new Event("rp:unauthorized"));
    }
    const detail = data?.detail || `Request failed with status ${response.status}`;
    throw buildHttpApiError(response.status, detail);
  }

  return data;
}

// ============================================================================
// Shared Access Token & Auth Endpoints
// ============================================================================
export const accessApi = {
  status: () => apiRequest("/api/access/status"),
  verify: (token) =>
    apiRequest("/api/access/verify", {
      method: "POST",
      body: JSON.stringify({ token }),
    }),
};

export const authApi = {
  register: (payload) =>
    apiRequest("/api/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  login: (payload) =>
    apiRequest("/api/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  me: () => apiRequest("/api/auth/me"),
};

// ============================================================================
// Project Workspace Endpoints
// ============================================================================
export const projectsApi = {
  list: () => apiRequest("/api/projects"),
  get: (projectId) => apiRequest(`/api/projects/${projectId}`),
  create: (payload) =>
    apiRequest("/api/projects", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  remove: (projectId) =>
    apiRequest(`/api/projects/${projectId}`, {
      method: "DELETE",
    }),
};

// ============================================================================
// Papers, Multi-PDF Upload (with XHR upload progress), and Structured Extraction
// ============================================================================
export const papersApi = {
  list: (projectId) => apiRequest(`/api/projects/${projectId}/papers`),
  detail: (projectId, paperId) => apiRequest(`/api/projects/${projectId}/papers/${paperId}`),
  remove: (projectId, paperId) =>
    apiRequest(`/api/projects/${projectId}/papers/${paperId}`, {
      method: "DELETE",
    }),
  extract: (projectId, paperId, force = false) =>
    apiRequest(`/api/projects/${projectId}/papers/${paperId}/extract?force=${force}`, {
      method: "POST",
    }),
  extractAll: (projectId, force = false) =>
    apiRequest(`/api/projects/${projectId}/extract-all?force=${force}`, {
      method: "POST",
    }),
  reprocess: (projectId, paperId) =>
    apiRequest(`/api/projects/${projectId}/papers/${paperId}/reprocess`, {
      method: "POST",
    }),
  reprocessAll: (projectId) =>
    apiRequest(`/api/projects/${projectId}/reprocess-all`, {
      method: "POST",
    }),
  processVision: (projectId, paperId, force = false) =>
    apiRequest(`/api/projects/${projectId}/papers/${paperId}/vision/process?force=${force}`, {
      method: "POST",
    }),

  /**
   * Upload multiple PDFs via XHR so the UI receives real upload percentage updates.
   * Returns PaperUploadItemResponse[].
   */
  upload: (projectId, files, onProgress) =>
    new Promise((resolve, reject) => {
      if (API_CONFIG_ERROR) {
        reject(new ApiError(API_CONFIG_ERROR, 0, null, "config"));
        return;
      }
      const formData = new FormData();
      Array.from(files).forEach((file) => formData.append("files", file));

      const xhr = new XMLHttpRequest();
      xhr.open("POST", buildApiUrl(`/api/projects/${projectId}/papers/upload`));

      const token = getStoredToken();
      if (token) {
        xhr.setRequestHeader("Authorization", `Bearer ${token}`);
      }

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && typeof onProgress === "function") {
          const pct = Math.round((event.loaded / event.total) * 100);
          onProgress(pct);
        }
      };

      xhr.onload = () => {
        let parsed = null;
        try {
          parsed = xhr.responseText ? JSON.parse(xhr.responseText) : null;
        } catch {
          parsed = null;
        }

        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed || []);
        } else {
          if (xhr.status === 401) {
            setStoredToken(null);
            window.dispatchEvent(new Event("rp:unauthorized"));
          }
          const detail = parsed?.detail || `Upload failed with status ${xhr.status}`;
          reject(buildHttpApiError(xhr.status, detail));
        }
      };

      xhr.onerror = async () => {
        reject(await diagnoseNetworkFailure(new Error("Upload network error")));
      };

      xhr.send(formData);
    }),
};

// ============================================================================
// RAG Q&A, Comparison Matrix, Claims, and Source Citations
// ============================================================================
export const ragApi = {
  ask: (projectId, { question, top_k = 6 }) =>
    apiRequest(`/api/projects/${projectId}/ask`, {
      method: "POST",
      body: JSON.stringify({ question, top_k }),
    }),
  transcribeAudio: (projectId, audioBlob, filename = "voice-query.webm") => {
    const formData = new FormData();
    formData.append("audio", audioBlob, filename);
    return apiRequest(`/api/projects/${projectId}/speech/transcribe`, {
      method: "POST",
      body: formData,
    });
  },
  askAudio: (projectId, audioBlob, topK = 6, filename = "voice-query.webm") => {
    const formData = new FormData();
    formData.append("audio", audioBlob, filename);
    formData.append("top_k", String(topK));
    return apiRequest(`/api/projects/${projectId}/ask-audio`, {
      method: "POST",
      body: formData,
    });
  },
};

export const matrixApi = {
  get: (projectId, { sort_by = "title", order = "asc" } = {}) =>
    apiRequest(`/api/projects/${projectId}/matrix?sort_by=${encodeURIComponent(sort_by)}&order=${encodeURIComponent(order)}`),
};

export const claimsApi = {
  list: (projectId, paperId = null) => {
    const qs = paperId ? `?paper_id=${encodeURIComponent(paperId)}` : "";
    return apiRequest(`/api/projects/${projectId}/claims${qs}`);
  },
};

export const citationsApi = {
  getChunk: (projectId, chunkId) => apiRequest(`/api/projects/${projectId}/chunks/${chunkId}`),
  getPageChunks: (projectId, paperId, pageNumber) =>
    apiRequest(`/api/projects/${projectId}/papers/${paperId}/pages/${pageNumber}/chunks`),
};

// ============================================================================
// Group D: Contradictions, Evidence Scores, Research Gaps, Paper Graph
// ============================================================================
export const contradictionsApi = {
  list: (projectId, threshold = 5.0) =>
    apiRequest(`/api/projects/${projectId}/contradictions?threshold=${encodeURIComponent(threshold)}`),
  detect: (projectId, threshold = 5.0) =>
    apiRequest(`/api/projects/${projectId}/contradictions/detect?threshold=${encodeURIComponent(threshold)}`, {
      method: "POST",
    }),
};

export const evidenceApi = {
  get: (projectId) => apiRequest(`/api/projects/${projectId}/evidence`),
  compute: (projectId) =>
    apiRequest(`/api/projects/${projectId}/evidence/compute`, {
      method: "POST",
    }),
};

export const gapsApi = {
  list: (projectId) => apiRequest(`/api/projects/${projectId}/gaps`),
  detect: (projectId, maxClusters = 5) =>
    apiRequest(`/api/projects/${projectId}/gaps/detect?max_clusters=${encodeURIComponent(maxClusters)}`, {
      method: "POST",
    }),
};

export const graphApi = {
  get: (projectId) => apiRequest(`/api/projects/${projectId}/graph`),
  refresh: (projectId) =>
    apiRequest(`/api/projects/${projectId}/graph/refresh`, {
      method: "POST",
    }),
};

// ============================================================================
// Literature Review & Evaluation Suite
// ============================================================================
export const reviewApi = {
  generate: (projectId) =>
    apiRequest(`/api/projects/${projectId}/literature-review`, {
      method: "POST",
    }),
  exportMarkdown: async (projectId) => {
    if (API_CONFIG_ERROR) {
      throw new ApiError(API_CONFIG_ERROR, 0, null, "config");
    }
    const token = getStoredToken();
    const headers = token ? { Authorization: `Bearer ${token}` } : {};
    let res;
    try {
      res = await fetch(buildApiUrl(`/api/projects/${projectId}/literature-review/export`), { headers });
    } catch (networkErr) {
      throw await diagnoseNetworkFailure(networkErr);
    }
    if (!res.ok) {
      throw buildHttpApiError(res.status, "Failed to export Markdown");
    }
    return res.text();
  },
};

export const evalApi = {
  templates: (projectId) => apiRequest(`/api/projects/${projectId}/eval/templates`),
  run: (projectId, payload = {}) =>
    apiRequest(`/api/projects/${projectId}/eval/run`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};

// ============================================================================
// Vision Workspace & Image Q&A
// ============================================================================
export function buildApiImageUrl(relativeUrl) {
  if (!relativeUrl) return "";
  const full = relativeUrl.startsWith("http") ? relativeUrl : buildApiUrl(relativeUrl);
  const token = getStoredToken();
  if (!token) return full;
  const sep = full.includes("?") ? "&" : "?";
  return `${full}${sep}token=${encodeURIComponent(token)}`;
}

export const visionApi = {
  list: (projectId) => apiRequest(`/api/projects/${projectId}/vision/items`),
  rerun: (projectId, chunkId) =>
    apiRequest(`/api/projects/${projectId}/vision/chunks/${chunkId}/rerun`, {
      method: "POST",
    }),
  addToComparison: (projectId, chunkId) =>
    apiRequest(`/api/projects/${projectId}/vision/chunks/${chunkId}/add-to-comparison`, {
      method: "POST",
    }),
  uploadImage: (projectId, { image, question = "", title = "" }) => {
    const formData = new FormData();
    formData.append("image", image);
    if (question.trim()) formData.append("question", question.trim());
    if (title.trim()) formData.append("title", title.trim());
    return apiRequest(`/api/projects/${projectId}/vision/upload`, {
      method: "POST",
      body: formData,
    });
  },
  ask: (projectId, { question, image = null, chunkId = null, uploadId = null }) => {
    const formData = new FormData();
    formData.append("question", question);
    if (image) formData.append("image", image);
    if (chunkId !== null && chunkId !== undefined) formData.append("chunk_id", String(chunkId));
    if (uploadId !== null && uploadId !== undefined) formData.append("upload_id", String(uploadId));
    return apiRequest(`/api/projects/${projectId}/vision/ask`, {
      method: "POST",
      body: formData,
    });
  },
};
