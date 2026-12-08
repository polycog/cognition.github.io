// LLM backends behind one interface:
//   const backend = createBackend(choice, config, onProgress)
//   await backend.load()                       -> resolves when ready
//   await backend.generate(request)            -> { text, model, backend }
// where request = { messages: [{role, content}], schema, schemaName, temperature, maxTokens }.
// Part of the template: you shouldn't need to edit this file.

export const WEBLLM_URL = "https://esm.run/@mlc-ai/web-llm@0.2.89";

export const BACKENDS = {
  webllm: "In-browser model (WebLLM)",
  openai: "OpenAI-compatible API (your key)",
  mock: "Mock responses (no LLM)",
  none: "No LLM",
};

/** What this browser can do: { webgpu, f16, lowMemory, reason } */
export async function detectCapabilities() {
  // only devices that report little memory (navigator.deviceMemory: Chrome, Edge, Android) get the
  // smaller model; Safari doesn't report it, and recent iPhones run the default model fine
  const lowMemory = Boolean(navigator.deviceMemory && navigator.deviceMemory <= 4);
  if (!("gpu" in navigator)) {
    return { webgpu: false, f16: false, lowMemory, reason: "This browser doesn't support WebGPU." };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { webgpu: false, f16: false, lowMemory, reason: "No WebGPU adapter is available on this device." };
    return { webgpu: true, f16: adapter.features.has("shader-f16"), lowMemory, reason: null };
  } catch (e) {
    return { webgpu: false, f16: false, lowMemory, reason: `WebGPU failed to start: ${e.message}` };
  }
}

/** Picks the WebLLM model id for this device from the config */
export function pickWebLLMModel(cfg, caps) {
  const w = cfg ?? {};
  return fitToGPU(caps.lowMemory && w.lowMemoryModel ? w.lowMemoryModel : w.model, caps);
}

/** q4f16 models need the GPU's shader-f16 feature; without it, use the q4f32 build of the same model */
export function fitToGPU(id, caps) {
  return !caps.f16 && id && id.includes("q4f16") ? id.replace("q4f16", "q4f32") : id;
}

/** Models offered in LLM settings when a demo doesn't list its own (llm.webllm.choices) */
export const DEFAULT_MODEL_CHOICES = [
  "Qwen2.5-0.5B-Instruct-q4f16_1-MLC",
  "Qwen2.5-1.5B-Instruct-q4f16_1-MLC",
  "Qwen2.5-3B-Instruct-q4f16_1-MLC",
];

/**
 * The text models built into this WebLLM version, smallest first: [{ id, mb }] (mb = GPU memory
 * needed). Embedding and image models are left out. Returns null if the catalog can't be loaded.
 */
export async function modelCatalog() {
  try {
    const webllm = await import(WEBLLM_URL);
    return webllm.prebuiltAppConfig.model_list
      .filter((m) => !m.model_type) // 0 / missing = text model (1 = embedding, 2 = vision)
      .map((m) => ({ id: m.model_id, mb: m.vram_required_MB }))
      .sort((a, b) => (a.mb ?? Infinity) - (b.mb ?? Infinity) || a.id.localeCompare(b.id));
  } catch {
    return null;
  }
}

// ---------- downloaded models (WebLLM keeps them in this site's Cache Storage) ----------

const MODEL_ID = /\/([^/]+-MLC[^/]*)\/resolve\//; // e.g. huggingface.co/mlc-ai/<model id>/resolve/main/…

async function webllmCaches() {
  if (!("caches" in self)) return [];
  return (await caches.keys()).filter((name) => name.startsWith("webllm/"));
}

/**
 * What WebLLM has stored for this site: { models: [{ id, bytes }], otherBytes }
 */
export async function modelStorage() {
  const sizes = new Map();
  let otherBytes = 0;
  for (const name of await webllmCaches()) {
    const cache = await caches.open(name);
    for (const request of await cache.keys()) {
      const response = await cache.match(request);
      let bytes = Number(response?.headers.get("content-length") || 0);
      if (!bytes && response) bytes = (await response.blob()).size;
      const id = request.url.match(MODEL_ID)?.[1];
      if (id) sizes.set(id, (sizes.get(id) || 0) + bytes);
      else otherBytes += bytes;
    }
  }
  return { models: [...sizes].map(([id, bytes]) => ({ id, bytes })).sort((a, b) => b.bytes - a.bytes), otherBytes };
}

/** Removes one downloaded model (weights, config and its compiled GPU code) */
export async function removeModel(id) {
  try {
    const webllm = await import(WEBLLM_URL);
    await webllm.deleteModelAllInfoInCache(id);
  } catch {
    // not in WebLLM's built-in list (e.g. a custom id): fall through to the sweep below
  }
  for (const name of await webllmCaches()) {
    const cache = await caches.open(name);
    for (const request of await cache.keys()) if (request.url.includes(id)) await cache.delete(request);
  }
}

/** Removes everything WebLLM downloaded for this site */
export async function removeAllModels() {
  for (const name of await webllmCaches()) await caches.delete(name);
}

export function createBackend(kind, settings, onProgress) {
  switch (kind) {
    case "webllm":
      return new WebLLMBackend(settings.webllmModel, onProgress);
    case "openai":
      return new OpenAIBackend(settings.openai ?? {});
    case "mock":
      return { kind, label: "mock", load: async () => {}, generate: async () => ({ useMock: true }) };
    default:
      return {
        kind: "none",
        label: "none",
        load: async () => {},
        generate: async () => {
          throw new Error("This demo is running without an LLM (backend: none). Pick one in LLM settings.");
        },
      };
  }
}

class WebLLMBackend {
  constructor(model, onProgress) {
    this.kind = "webllm";
    this.model = model;
    this.label = model.replace(/-MLC$/, "");
    this.onProgress = onProgress;
    this.queue = Promise.resolve();
  }

  async load() {
    const webllm = await import(WEBLLM_URL);
    const worker = new Worker(new URL("./llm-worker.js", import.meta.url), { type: "module" });
    this.engine = await webllm.CreateWebWorkerMLCEngine(worker, this.model, {
      initProgressCallback: (r) => this.onProgress?.(r.text, r.progress),
    });
  }

  generate(req) {
    // WebLLM handles one request at a time
    const run = async () => {
      const body = { messages: req.messages, stream: false };
      if (req.temperature != null) body.temperature = req.temperature;
      if (req.maxTokens != null) body.max_tokens = req.maxTokens;
      if (req.schema) body.response_format = { type: "json_object", schema: JSON.stringify(req.schema) };
      const out = await this.engine.chat.completions.create(body);
      return { text: out.choices[0].message.content ?? "", model: this.model, backend: "webllm", usage: out.usage };
    };
    const result = this.queue.then(run, run);
    this.queue = result.catch(() => {});
    return result;
  }
}

class OpenAIBackend {
  constructor({ baseUrl, model, apiKey }) {
    this.kind = "openai";
    this.baseUrl = (baseUrl || "https://api.openai.com/v1").replace(/\/+$/, "");
    this.model = model;
    this.apiKey = apiKey;
    this.label = model || "(no model set)";
  }

  async load() {
    if (!this.model) throw new Error("No model name set for the OpenAI-compatible backend (see LLM settings).");
  }

  async generate(req) {
    const body = { model: this.model, messages: req.messages };
    if (req.temperature != null) body.temperature = req.temperature;
    if (req.maxTokens != null) body.max_tokens = req.maxTokens;
    if (req.schema) {
      body.response_format = {
        type: "json_schema",
        json_schema: { name: safeName(req.schemaName), schema: req.schema, strict: false },
      };
    }
    const headers = { "Content-Type": "application/json" };
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;

    const payload = JSON.stringify(body);
    let res;
    try {
      res = await fetch(`${this.baseUrl}/chat/completions`, { method: "POST", headers, body: payload });
    } catch (e) {
      throw new Error(await this.diagnose(e));
    }
    const raw = await res.text();
    let data = {};
    try {
      data = JSON.parse(raw);
    } catch {}
    if (!res.ok) throw new Error(`${res.status} from ${this.baseUrl}: ${data.error?.message ?? res.statusText}`);
    return {
      text: data.choices?.[0]?.message?.content ?? "",
      model: data.model ?? this.model,
      backend: "openai",
      usage: data.usage,
      host: new URL(this.baseUrl).host,
      sent: new TextEncoder().encode(payload).length,
      received: new TextEncoder().encode(raw).length,
    };
  }

  /** Works out why a request failed outright (browsers only say "Failed to fetch") */
  async diagnose(err) {
    const target = new URL(this.baseUrl);
    if (location.protocol === "https:" && target.protocol === "http:" && !["localhost", "127.0.0.1", "[::1]"].includes(target.hostname)) {
      return `This page is served over HTTPS, so the browser blocks plain-HTTP requests to ${target.host}. Use an https:// base URL.`;
    }
    try {
      // an opaque (no-cors) request succeeds if the server is up, even when it doesn't allow CORS
      await fetch(`${this.baseUrl}/models`, { mode: "no-cors" });
      return (
        `${target.host} is reachable but doesn't allow requests from this page (CORS). ` +
        `Enable CORS on the server: in LM Studio, turn on "Enable CORS" in the Developer tab's server settings ` +
        `(or run \`lms server start --cors\`); for Ollama, set OLLAMA_ORIGINS=${location.origin}.`
      );
    } catch {
      return `Could not reach ${this.baseUrl} (${err.message}). Is the server running, and is the base URL right?`;
    }
  }
}

function safeName(name) {
  return (name || "output").replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64);
}
