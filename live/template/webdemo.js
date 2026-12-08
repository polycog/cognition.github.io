// webdemo.js: the page side of the web demo template.
//
//   import config from "./demo.config.js";
//   import { start } from "./template/webdemo.js";
//   start(config);
//
// It shows the loading screen, starts Python (py-worker.js) and the LLM (llm.js),
// then wires the page's HTML to your Python actions:
//
//   Triggers (call a Python @demo.action):
//     <form data-action="solve">            on submit; named fields become keyword arguments
//     <button data-action="reset">          on click; uses its enclosing form's fields (if any)
//     <input name="step" data-action="show_step">   on change ("input" for sliders; override with data-on)
//     data-arg-<name>="value"               extra fixed argument (JSON values allowed)
//     (field triggers inside a form also send the form's other fields)
//     <button data-cancel="plan">           asks a running action to stop (Python checks demo.cancelled)
//
//   Bindings (re-render when Python updates state; keys may be dotted, e.g. "problem.vol1"):
//     data-text="key"     text content          data-html="key"   inner HTML (trusted)
//     data-show="key"     visible when truthy   data-hide="key"   hidden when truthy
//     data-value="key"    form field value      data-table="key"  table from {columns, rows} or [{...}]
//     data-options="key"  <select> options from ["a", ...] or [{value, label}, ...]
//     data-bind-<attr>="key"   sets an attribute, e.g. data-bind-max="last_step"
//     data-render="name"  calls a renderer you register: renderer("name", (el, state) => {...})
//   Built-in state: $busy (an action is running), $busy_<action> (that action is running),
//     $error (last error message), $llm (LLM status), $config (the demo's config, e.g. $config.title)
//
//   Playback (for plans and other step sequences; runs in the page, no Python round trips):
//     <div data-player="frames" data-frame="frame">   frames: [{label, ...}, ...]; writes the frame index
//       <div data-player-controls></div>               Back / Play / Next, auto-paced
//       <ol data-player-steps></ol>                    numbered step labels; click to jump
//     </div>
//     During playback --wd-step-ms on <html> holds the per-step duration (for CSS transitions).
//
//   Panels: data-ledger ("what ran where": setup, LLM calls (click to expand the prompt, schema and reply),
//           plus demo.note(...) from Python), data-log (demo.log + Python logging),
//           data-llm-log (a standalone list of LLM calls, for demos without a ledger)
//
//   URL flags: ?llm=mock|webllm|openai|none   ?log=DEBUG  or  ?log=cognition=DEBUG,app=INFO
//              ?freeze (install the latest matching packages, then offer a lock file pinning them)
//
// Part of the template: you shouldn't need to edit this file.

import { BACKENDS, DEFAULT_MODEL_CHOICES, createBackend, detectCapabilities, fitToGPU, modelCatalog, modelStorage, pickWebLLMModel, removeAllModels, removeModel } from "./llm.js";

const state = {};
const pendingCalls = new Map();
const running = new Map(); // action -> { queued: args | null }
const llmEntries = new Map();
const renderers = {};
const players = new WeakMap();
let currentBackendKind = null;
let worker;
let callSeq = 0;
let config;
let settingsKey;

// ===========================================================================
// Startup
// ===========================================================================

export async function start(demoConfig) {
  const startedAt = performance.now();
  config = withDefaults(demoConfig);
  applyLogOverride(config);
  settingsKey = `webdemo:${config.id}:llm`;
  if (!document.title) document.title = config.title;
  state.$config = jsonSafe(config); // bindable, e.g. data-text="$config.title" or "$config.params.maxPlannerSteps"

  applyTheme(savedTheme());
  const loader = buildLoader();
  document.body.append(loader.el);
  buildChrome();

  // --- LLM: decide the backend, start loading it alongside Python ---------
  const settings = loadSettings();
  const caps = await detectCapabilities();
  let choice = new URLSearchParams(location.search).get("llm") || settings.backend || config.llm.backend;
  if (choice === "auto") choice = caps.webgpu ? "webllm" : null;

  let backend = null;
  let llmProblem = null; // set while the visitor needs to pick another LLM option
  const llmReady = deferred(); // resolves once some backend is ready
  state.$llm = "starting";

  // when the configured LLM can't run here, offer the alternatives instead of failing
  const offerFallback = (why) => {
    llmProblem = why;
    loader.label("llm", "Language model");
    loader.choice("llm", `${why} The demo can use mock responses, or your own API key.`, [
      { label: "Use mock responses", run: () => startBackend("mock") },
      { label: "Use my API key…", run: () => openSettings("openai") },
    ]);
    setLLMStatus("needs a choice", "error");
  };

  const startBackend = (kind) => {
    llmProblem = null;
    // a saved model id only counts when the visitor explicitly chose the in-browser model
    const chosenModel = settings.backend === "webllm" ? fitToGPU(settings.webllmModel, caps) : "";
    const effective = { ...settings, webllmModel: chosenModel || pickWebLLMModel(config.llm.webllm, caps) };
    if (kind === "webllm" && !caps.webgpu) return offerFallback(caps.reason);
    currentBackendKind = kind;
    backend = createBackend(kind, effective, (text, progress) => {
      loader.stage("llm", "active", text, progress);
      setLLMStatus(`loading ${Math.round((progress ?? 0) * 100)}%`, "loading", backend);
    });
    loader.label("llm", `Language model: ${BACKENDS[backend.kind] ?? backend.kind}`);
    loader.stage("llm", "active", backend.kind === "webllm" ? `Preparing ${backend.label}…` : "");
    setLLMStatus("loading", "loading", backend);
    const loadStarted = performance.now();
    backend.load().then(
      () => {
        if (backend.kind === "webllm") {
          addLedger({ where: "setup", what: `Loaded the language model ${backend.label} onto your GPU (downloaded on the first visit, then cached).`, ms: performance.now() - loadStarted });
        }
        loader.stage("llm", "done", describeBackend(backend));
        setLLMStatus("ready", "ready", backend);
        llmReady.resolve(backend);
      },
      (e) => {
        const msg = e.message || String(e);
        console.error(`[webdemo] ${backend.kind} backend failed to load:`, e);
        offerFallback(
          backend.kind === "webllm"
            ? `The in-browser model couldn't start in this browser (${msg}).`
            : `The ${BACKENDS[backend.kind] ?? backend.kind} backend failed: ${msg}`
        );
      }
    );
  };

  if (choice) startBackend(choice);
  else offerFallback(caps.reason);

  // --- Python --------------------------------------------------------------
  worker = new Worker(new URL("./py-worker.js", import.meta.url), { type: "module" });
  const pyReady = deferred();
  worker.onmessage = ({ data: msg }) => {
    switch (msg.type) {
      case "stage":
        return loader.stage(msg.id, msg.status, msg.detail, msg.progress);
      case "ready":
        state.$jspi = msg.jspi;
        addLedger({
          where: "setup",
          what: `Started Python ${msg.python} (Pyodide ${msg.pyodide}) and installed ${(config.python.packages || []).join(", ") || "no packages"}.`,
          ms: performance.now() - startedAt,
        });
        return pyReady.resolve(msg);
      case "note":
        return addLedger({ where: msg.where || "cpu", what: msg.text, ms: msg.ms });
      case "lockfile":
        return offerLockFile(msg);
      case "failed":
        return pyReady.reject(new Error(msg.error));
      case "result":
        return settleCall(msg);
      case "update":
        return applyPatch(msg.patch);
      case "log":
        return appendLog(msg);
      case "llm-log":
        return updateLLMEntry(msg.entry);
      case "stdout":
        return console.log("[python]", msg.line);
      case "stderr":
        return console.warn("[python]", msg.line);
      case "llm-request":
        return (llmProblem ? Promise.reject(new Error(`No LLM is available yet: ${llmProblem} Pick an option from the LLM pill.`)) : llmReady.promise)
          .then((b) => b.generate(msg.request))
          .then(
            (value) => worker.postMessage({ type: "llm-result", id: msg.id, ok: true, value }),
            (e) => worker.postMessage({ type: "llm-result", id: msg.id, ok: false, error: e.message || String(e) })
          );
    }
  };
  worker.onerror = (e) => pyReady.reject(new Error(e.message || "The Python worker failed to start."));
  const freeze = new URLSearchParams(location.search).has("freeze");
  worker.postMessage({ type: "init", config: jsonSafe(config), base: location.href, freeze });

  // --- Reveal --------------------------------------------------------------
  try {
    await pyReady.promise;
  } catch (e) {
    loader.fail(e.message);
    return;
  }
  wireTriggers();
  render();

  if (config.llm.waitForModel) {
    loader.waitingOn("llm");
    await llmReady.promise; // if the LLM fails, the loader offers alternatives (or the visitor skips ahead)
  }
  loader.reveal();
}

/** ?log=DEBUG (everything) or ?log=cognition=DEBUG,app=INFO (per logger) overrides python.logLevel */
function applyLogOverride(cfg) {
  const raw = new URLSearchParams(location.search).get("log");
  if (!raw) return;
  const base = cfg.python.logLevel;
  const levels = typeof base === "string" ? { "": base } : { ...(base || {}) };
  for (const part of raw.split(",")) {
    const [name, level] = part.includes("=") ? part.split("=") : ["", part];
    if (level?.trim()) levels[name.trim()] = level.trim().toUpperCase();
  }
  cfg.python.logLevel = levels;
}

function withDefaults(c) {
  // the page is the source for the name and subtitle: <title> and <meta name="description">
  const title = c.title || document.title.trim() || "Demo";
  const subtitle = c.subtitle ?? document.querySelector('meta[name="description"]')?.content?.trim() ?? "";
  return {
    ...c,
    id: c.id || title || location.pathname,
    title,
    subtitle,
    python: { root: "python/", files: ["app.py"], main: "app", packages: [], ...(c.python || {}) },
    llm: { backend: "auto", waitForModel: true, webllm: {}, openai: {}, ...(c.llm || {}) },
  };
}

function describeBackend(b) {
  switch (b.kind) {
    case "webllm":
      return `${b.label} is ready (cached in this browser for next time)`;
    case "openai":
      return `Using ${b.model} at ${new URL(b.baseUrl).host}`;
    case "mock":
      return "Using the demo's @demo.mock function instead of an LLM";
    default:
      return "Running without an LLM";
  }
}

// ===========================================================================
// Loading screen
// ===========================================================================

const STAGES = [
  ["python", "Python runtime (Pyodide)"],
  ["packages", "Python packages (micropip)"],
  ["code", "Demo code"],
  ["llm", "Language model"],
];

function buildLoader() {
  const el = h("div", { class: "wd-loader", role: "status", "aria-live": "polite" });
  const card = h("div", { class: "wd-loader-card" });
  card.append(
    h("h1", {}, config.title),
    config.subtitle ? h("p", { class: "wd-loader-sub" }, config.subtitle) : "",
    h(
      "p",
      { class: "wd-loader-note" },
      "Everything runs in your browser. The first visit downloads Python, its packages and a language model (usually 0.5–2 GB); " +
        "your browser keeps them so later visits start fast. You can remove the model any time in LLM settings."
    )
  );
  const list = h("ol", { class: "wd-stages" });
  const rows = {};
  for (const [id, label] of STAGES) {
    const row = h("li", { class: "wd-stage", "data-status": "pending" });
    const name = h("span", { class: "wd-stage-label" }, label);
    const detail = h("span", { class: "wd-stage-detail" });
    const bar = h("progress", { max: "1", hidden: "" });
    const actions = h("span", { class: "wd-stage-actions" });
    row.append(h("span", { class: "wd-stage-icon", "aria-hidden": "true" }), h("span", { class: "wd-stage-body" }, name, detail, bar, actions));
    list.append(row);
    rows[id] = { row, name, detail, bar, actions };
  }
  const footer = h("div", { class: "wd-loader-footer" });
  card.append(list, footer);
  el.append(card);

  return {
    el,
    label(id, text) {
      rows[id].name.textContent = text;
    },
    stage(id, status, detail = "", progress = null) {
      const r = rows[id];
      if (!r) return;
      r.row.dataset.status = status;
      r.detail.textContent = detail ?? "";
      r.detail.title = detail ?? "";
      r.actions.replaceChildren();
      if (progress != null && status === "active") {
        r.bar.hidden = false;
        r.bar.value = progress;
      } else {
        r.bar.hidden = true;
      }
    },
    choice(id, text, options) {
      this.stage(id, "choice", text);
      rows[id].actions.replaceChildren(
        ...options.map((o) => h("button", { type: "button", class: "wd-btn wd-btn-small", onclick: o.run }, o.label))
      );
    },
    waitingOn(id) {
      if (rows[id].row.dataset.status === "done") return;
      footer.replaceChildren(
        h("button", { type: "button", class: "wd-btn wd-btn-quiet", onclick: () => this.reveal() }, "Open the demo now")
      );
    },
    fail(message) {
      footer.replaceChildren(
        h("p", { class: "wd-loader-error" }, message),
        h("button", { type: "button", class: "wd-btn", onclick: () => location.reload() }, "Try again")
      );
    },
    reveal() {
      if (el.dataset.gone) return;
      el.dataset.gone = "1";
      el.classList.add("wd-loader-done");
      setTimeout(() => el.remove(), 400);
      document.body.classList.add("wd-ready");
    },
  };
}

// ===========================================================================
// State & bindings
// ===========================================================================

function applyPatch(patch) {
  if (!patch) return;
  Object.assign(state, patch);
  render(document, new Set(Object.keys(patch)));
}

function lookup(path) {
  return path.split(".").reduce((v, k) => (v == null ? undefined : v[k]), state);
}

function truthy(v) {
  return Array.isArray(v) ? v.length > 0 : v != null && v !== false && v !== "" && v !== 0;
}

function asText(v) {
  if (v == null) return "";
  return typeof v === "object" ? JSON.stringify(v, null, 2) : String(v);
}

/**
 * Registers a custom renderer for elements with data-render="name". It's called with
 * (element, state) after every state change, so it should update the DOM incrementally
 * (e.g. change heights rather than rebuild) to let CSS transitions animate.
 */
export function renderer(name, fn) {
  renderers[name] = fn;
}

/**
 * Re-renders bindings. `changed` holds the state keys an update just set: form fields bound with
 * data-value are only written when their key is in it, so re-renders never undo a visitor's edits.
 */
function render(root = document, changed = null) {
  for (const el of root.querySelectorAll("[data-player]")) renderPlayer(el);
  for (const el of root.querySelectorAll("[data-text]")) el.textContent = asText(lookup(el.dataset.text));
  for (const el of root.querySelectorAll("select[data-options]")) renderOptions(el, lookup(el.dataset.options));
  for (const el of root.querySelectorAll("[data-html]")) {
    const v = lookup(el.dataset.html) ?? "";
    if (el._wdHtml !== v) {
      el._wdHtml = v;
      el.innerHTML = v;
    }
  }
  for (const el of root.querySelectorAll("[data-show]")) el.hidden = !truthy(lookup(el.dataset.show));
  for (const el of root.querySelectorAll("[data-hide]")) el.hidden = truthy(lookup(el.dataset.hide));
  for (const el of root.querySelectorAll("[data-value]")) {
    if (!changed?.has(el.dataset.value.split(".")[0])) continue;
    const v = lookup(el.dataset.value);
    if (v === undefined) continue;
    if (el.type === "checkbox") el.checked = !!v;
    else el.value = v ?? "";
  }
  for (const el of root.querySelectorAll("[data-table]")) renderTable(el, lookup(el.dataset.table));
  for (const el of root.querySelectorAll("*")) {
    for (const attr of el.attributes) {
      if (!attr.name.startsWith("data-bind-")) continue;
      const name = attr.name.slice("data-bind-".length);
      const v = lookup(attr.value);
      if (v == null || v === false) el.removeAttribute(name);
      else el.setAttribute(name, v === true ? "" : String(v));
    }
  }
  for (const el of root.querySelectorAll("[data-render]")) {
    const fn = renderers[el.dataset.render];
    if (!fn) continue;
    try {
      fn(el, state);
    } catch (e) {
      console.error(`[webdemo] renderer "${el.dataset.render}" failed:`, e);
    }
  }
  document.body.toggleAttribute("data-busy", !!state.$busy);
}

function renderOptions(el, options) {
  const list = (options || []).map((o) => (o && typeof o === "object" ? o : { value: o, label: o }));
  const key = JSON.stringify(list);
  if (el._wdOptions === key) return;
  el._wdOptions = key;
  const previous = el.value;
  el.replaceChildren(...list.map((o) => h("option", { value: String(o.value ?? "") }, String(o.label ?? o.value ?? ""))));
  if (list.some((o) => String(o.value ?? "") === previous)) el.value = previous;
}

// ===========================================================================
// Playback
// ===========================================================================

function renderPlayer(el) {
  let p = players.get(el);
  if (!p) {
    p = { el, frames: undefined, timer: null, key: el.dataset.frame || "frame" };
    p.controls = el.querySelector("[data-player-controls]");
    p.steps = el.querySelector("[data-player-steps]");
    if (p.controls) {
      p.back = h("button", { type: "button", class: "wd-btn wd-btn-quiet", onclick: () => (stopPlayer(p), setFrame(p, frameOf(p) - 1)) }, "Back");
      p.play = h("button", { type: "button", class: "wd-btn wd-btn-quiet", onclick: () => togglePlay(p) }, "Play");
      p.next = h("button", { type: "button", class: "wd-btn wd-btn-quiet", onclick: () => (stopPlayer(p), setFrame(p, frameOf(p) + 1)) }, "Next");
      p.counter = h("span", { class: "wd-player-counter", "aria-live": "polite" });
      p.controls.classList.add("wd-player-controls");
      p.controls.replaceChildren(p.back, p.play, p.next, p.counter);
    }
    if (p.steps) p.steps.classList.add("wd-player-steps");
    players.set(el, p);
  }

  const frames = lookup(el.dataset.player);
  if (frames !== p.frames) {
    // a new sequence: stop, rewind, and rebuild the step list
    stopPlayer(p);
    p.frames = frames;
    state[p.key] = 0;
    if (p.steps) {
      p.steps.replaceChildren(
        ...(frames || []).slice(1).map((f, i) =>
          h(
            "li",
            {
              tabindex: "0",
              onclick: () => (stopPlayer(p), setFrame(p, i + 1)),
              onkeydown: (e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  stopPlayer(p);
                  setFrame(p, i + 1);
                }
              },
            },
            String(f?.label ?? `Step ${i + 1}`)
          )
        )
      );
    }
  }

  const n = Array.isArray(frames) ? frames.length : 0;
  const i = frameOf(p);
  if (p.controls) {
    p.controls.hidden = n < 2;
    p.back.disabled = i <= 0;
    p.next.disabled = i >= n - 1;
    p.play.textContent = p.timer ? "Pause" : i >= n - 1 && n > 1 ? "Replay" : "Play";
    p.counter.textContent = n > 1 ? `Step ${i} of ${n - 1}` : "";
  }
  if (p.steps) {
    [...p.steps.children].forEach((li, k) => {
      if (k === i - 1) li.setAttribute("aria-current", "step");
      else li.removeAttribute("aria-current");
    });
  }
}

function frameOf(p) {
  return Number(state[p.key] ?? 0);
}

function setFrame(p, i) {
  const n = Array.isArray(p.frames) ? p.frames.length : 0;
  state[p.key] = Math.max(0, Math.min(i, n - 1));
  render(document, new Set([p.key]));
}

function stopPlayer(p) {
  if (p.timer) clearInterval(p.timer);
  p.timer = null;
}

function togglePlay(p) {
  if (p.timer) {
    stopPlayer(p);
    return render();
  }
  const n = p.frames?.length ?? 0;
  if (n < 2) return;
  if (frameOf(p) >= n - 1) setFrame(p, 0);
  // ~0.9 s per step for short sequences; long ones finish in about 30 s (override with data-step-ms)
  const delay = Number(p.el.dataset.stepMs) || Math.max(60, Math.min(900, 30000 / (n - 1)));
  document.documentElement.style.setProperty("--wd-step-ms", `${Math.round(Math.min(450, delay * 0.8))}ms`);
  p.timer = setInterval(() => {
    if (frameOf(p) >= n - 1) {
      stopPlayer(p);
      render();
    } else setFrame(p, frameOf(p) + 1);
  }, delay);
  render();
}

function renderTable(el, value) {
  const table = el.tagName === "TABLE" ? el : el.querySelector("table") || el.appendChild(h("table", { class: "wd-table" }));
  if (!value) return table.replaceChildren();
  let columns, rows;
  if (Array.isArray(value)) {
    columns = value.length ? Object.keys(value[0]) : [];
    rows = value.map((r) => columns.map((c) => r[c]));
  } else {
    ({ columns = [], rows = [] } = value);
  }
  const selected = el.dataset.selected != null ? lookup(el.dataset.selected) : null;
  table.replaceChildren(
    h("thead", {}, h("tr", {}, ...columns.map((c) => h("th", {}, asText(c))))),
    h(
      "tbody",
      {},
      ...rows.map((r, i) => h("tr", i === selected ? { "aria-current": "true" } : {}, ...r.map((c) => h("td", {}, asText(c)))))
    )
  );
}

// ===========================================================================
// Actions
// ===========================================================================

function wireTriggers() {
  document.addEventListener("submit", (e) => {
    const form = e.target.closest("form[data-action]");
    if (!form) return;
    e.preventDefault();
    trigger(form.dataset.action, { ...formArgs(form), ...fixedArgs(form) }, form);
  });

  document.addEventListener("click", (e) => {
    const cancel = e.target.closest("[data-cancel]");
    if (cancel) {
      e.preventDefault();
      worker.postMessage({ type: "cancel", action: cancel.dataset.cancel });
      return;
    }
    const el = e.target.closest("[data-action]");
    if (!el || el.tagName === "FORM" || isField(el)) return;
    e.preventDefault();
    const form = el.closest("form");
    const args = { ...(form ? formArgs(form) : {}), ...fixedArgs(el) };
    if (el.name) args[el.name] = el.value;
    trigger(el.dataset.action, args, el);
  });

  const onField = (e) => {
    const el = e.target;
    if (!isField(el) || !el.dataset.action) return;
    const wanted = el.dataset.on || (el.type === "range" ? "input" : "change");
    if (e.type !== wanted) return;
    const fire = () => {
      const form = el.closest("form");
      trigger(el.dataset.action, { ...(form ? formArgs(form) : {}), [el.name || "value"]: fieldValue(el), ...fixedArgs(el) }, el);
    };
    const wait = Number(el.dataset.debounce || 0);
    if (!wait) return fire();
    clearTimeout(el._wdTimer);
    el._wdTimer = setTimeout(fire, wait);
  };
  document.addEventListener("input", onField);
  document.addEventListener("change", onField);
}

function isField(el) {
  return ["INPUT", "SELECT", "TEXTAREA"].includes(el.tagName);
}

function fieldValue(el) {
  if (el.type === "checkbox") return el.checked;
  if (el.type === "number" || el.type === "range") return el.value === "" ? null : Number(el.value);
  if (el.tagName === "SELECT" && el.multiple) return [...el.selectedOptions].map((o) => o.value);
  return el.value;
}

function formArgs(form) {
  const args = {};
  for (const el of form.elements) {
    if (!el.name || el.disabled || !isField(el) || el.type === "file") continue;
    if (el.type === "radio") {
      if (el.checked) args[el.name] = el.value;
      continue;
    }
    args[el.name] = fieldValue(el);
  }
  return args;
}

function fixedArgs(el) {
  const args = {};
  for (const attr of el.attributes) {
    if (!attr.name.startsWith("data-arg-")) continue;
    let v = attr.value;
    try {
      v = JSON.parse(v);
    } catch {}
    args[attr.name.slice("data-arg-".length).replace(/-/g, "_")] = v;
  }
  return args;
}

/** Runs an action; while it runs, newer calls to the same action collapse into one follow-up call. */
async function trigger(action, args, el) {
  const slot = running.get(action);
  if (slot) {
    slot.queued = { args, el };
    return;
  }
  running.set(action, { queued: null });
  setBusy(action, el, true);
  try {
    const res = await callPython(action, args);
    if (res.ok) {
      if (state.$error) state.$error = null;
      applyPatch(res.patch);
    } else {
      showError(action, res);
    }
  } finally {
    const next = running.get(action).queued;
    running.delete(action);
    setBusy(action, el, false);
    if (next) trigger(action, next.args, next.el);
  }
}

/** Calls a Python action directly; resolves to { ok, patch } or { ok: false, error, traceback, hint } */
export function callPython(action, args = {}) {
  const id = ++callSeq;
  return new Promise((resolve) => {
    pendingCalls.set(id, resolve);
    worker.postMessage({ type: "call", id, action, args });
  });
}

function settleCall(msg) {
  const resolve = pendingCalls.get(msg.id);
  pendingCalls.delete(msg.id);
  resolve?.(msg);
}

function setBusy(action, el, busy) {
  state.$busy = running.size > 0;
  state[`$busy_${action}`] = busy;
  if (el) {
    el.classList.toggle("wd-busy", busy);
    // a submitted form (or its submit button) disables its submit buttons; other triggers (live checks,
    // example chips, extra buttons) leave them alone
    const form = el.tagName === "FORM" ? el : el.type === "submit" ? el.closest?.("form") : null;
    for (const b of form?.querySelectorAll("button[type=submit], button:not([type])") ?? []) b.disabled = busy;
  }
  render();
}

/** ?freeze: offers the lock file the worker just made (exact versions of every package) */
function offerLockFile({ file, json }) {
  window.webdemoLockFile = json; // also reachable from the console
  const url = URL.createObjectURL(new Blob([json], { type: "application/json" }));
  const name = file.split("/").pop();
  const note = h(
    "div",
    { class: "wd-toast wd-toast-info", role: "status" },
    h("button", { type: "button", class: "wd-toast-close", "aria-label": "Dismiss", onclick: () => note.remove() }, "×"),
    h("strong", {}, "Lock file ready"),
    h("p", {}, "It pins every Python package to the exact version installed just now. Save it next to demo.config.js and set ", h("code", {}, `python.lockFile: "${name}"`), "."),
    h("p", {}, h("a", { href: url, download: name, class: "wd-btn wd-btn-small" }, `Download ${name}`))
  );
  document.querySelector(".wd-toasts").append(note);
}

function showError(action, res) {
  state.$error = res.error;
  console.error(`[webdemo] action "${action}" failed:\n${res.traceback || res.error}`);
  const toast = h(
    "div",
    { class: "wd-toast", role: "alert" },
    h("button", { type: "button", class: "wd-toast-close", "aria-label": "Dismiss", onclick: () => toast.remove() }, "×"),
    h("strong", {}, `Action “${action}” failed`),
    h("p", {}, res.error),
    res.hint ? h("p", { class: "wd-toast-hint" }, res.hint) : "",
    res.traceback ? h("details", {}, h("summary", {}, "Python traceback"), h("pre", {}, res.traceback)) : ""
  );
  document.querySelector(".wd-toasts").append(toast);
}

// ===========================================================================
// Logs & LLM call inspector
// ===========================================================================

function appendLog({ level, text }) {
  (level === "ERROR" || level === "CRITICAL" ? console.error : console.log)(`[python] ${text}`);
  for (const el of document.querySelectorAll("[data-log]")) {
    el.append(h("div", { class: "wd-log-line", "data-level": level }, text));
    while (el.childElementCount > 500) el.firstElementChild.remove();
    el.scrollTop = el.scrollHeight;
  }
}

// ---------- "what ran where" ledger ----------

// where the work ran: Python (Pyodide/WebAssembly) on the CPU, WebLLM on the GPU (WebGPU);
// "setup" is one-time work (downloads on the first visit, then loading from cache)
const WHERE = { setup: "Setup", cpu: "Your CPU", gpu: "Your GPU", local: "Your CPU", network: "Network", mock: "Mock" };
const WHERE_ICON = (body) =>
  `<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
const WHERE_ICONS = {
  setup: WHERE_ICON('<path d="M12 3v12M7 10l5 5 5-5M4 20h16"/>'),
  cpu: WHERE_ICON('<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>'),
  // a graphics card: two fans (curved blades) and the connector tab underneath
  gpu: WHERE_ICON('<rect x="1.5" y="5" width="21" height="12" rx="2"/><circle cx="7.5" cy="11" r="3.6"/><circle cx="16.5" cy="11" r="3.6"/><path stroke-width="1.4" d="M7.5 11Q5.7 9.7 7.5 8.2M7.5 11Q7.3 13.2 5.1 12.4M7.5 11Q9.5 10.1 9.9 12.4M16.5 11Q14.7 9.7 16.5 8.2M16.5 11Q16.3 13.2 14.1 12.4M16.5 11Q18.5 10.1 18.9 12.4"/><path d="M5 17v3h7v-3"/>'),
  network: WHERE_ICON('<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>'),
  mock: WHERE_ICON('<path d="M9 3h6M10 3v6l-5.2 9.1A2 2 0 0 0 6.5 21h11a2 2 0 0 0 1.7-2.9L14 9V3"/><path d="M7.4 15h9.2"/>'),
};
WHERE_ICONS.local = WHERE_ICONS.cpu;

function whereBadge(where) {
  const badge = h("span", { class: "wd-where", "data-where": where });
  badge.innerHTML = WHERE_ICONS[where] ?? "";
  badge.append(WHERE[where] ?? where);
  return badge;
}

const CHEVRON =
  '<svg class="wd-chevron" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg>';

/**
 * Adds a ledger row, or updates the row with the same `key` in place. `detail` is an optional
 * function returning nodes to show when the row is expanded (e.g. an LLM call's prompt and reply).
 */
function addLedger({ where = "cpu", what, ms = null, key = null, detail = null }) {
  for (const el of document.querySelectorAll("[data-ledger]")) {
    let body = el.querySelector("tbody");
    if (!body) {
      el.querySelector(".wd-empty")?.remove();
      body = h("tbody");
      el.append(
        h(
          "div",
          { class: "wd-table-wrap" },
          h("table", { class: "wd-ledger" }, h("thead", {}, h("tr", {}, h("th", {}, "Where"), h("th", {}, "What happened"), h("th", {}, "Time"))), body)
        )
      );
    }

    const old = key ? body.querySelector(`tr[data-key="${key}"]`) : null;
    const oldDetail = old?.nextElementSibling?.classList.contains("wd-ledger-detail") ? old.nextElementSibling : null;
    const open = old?.getAttribute("aria-expanded") === "true";

    const whatCell = h("td", {});
    if (detail) whatCell.innerHTML = CHEVRON;
    whatCell.append(what);
    const row = h("tr", key ? { "data-key": key } : {}, h("td", {}, whereBadge(where)), whatCell, h("td", { class: "wd-num" }, ms == null ? "" : formatMs(ms)));

    let detailRow = null;
    if (detail) {
      detailRow = h("tr", { class: "wd-ledger-detail" }, h("td", { colspan: "3" }, ...detail()));
      detailRow.hidden = !open;
      row.classList.add("wd-expandable");
      row.tabIndex = 0;
      row.setAttribute("aria-expanded", String(open));
      const toggle = () => {
        const now = row.getAttribute("aria-expanded") !== "true";
        row.setAttribute("aria-expanded", String(now));
        detailRow.hidden = !now;
      };
      row.addEventListener("click", toggle);
      row.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          toggle();
        }
      });
    }

    if (old) {
      old.replaceWith(row);
      if (oldDetail) oldDetail.remove();
      if (detailRow) row.after(detailRow);
    } else {
      if (detailRow) body.prepend(detailRow);
      body.prepend(row);
    }
  }
}

function formatMs(ms) {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)} s`;
}

function formatBytes(n) {
  return n < 1024 ? `${n} B` : `${(n / 1024).toFixed(1)} KB`;
}

function ledgerForLLM(e) {
  const kind = e.backend ?? currentBackendKind;
  const where = kind === "openai" ? "network" : kind === "mock" ? "mock" : "gpu";
  const base = { key: `llm-${e.id}`, where, ms: e.status === "pending" ? null : e.ms, detail: () => llmDetail(e) };
  if (e.status === "pending") return addLedger({ ...base, what: "Asking the language model…" });
  if (e.status === "error") return addLedger({ ...base, what: `Language model call failed: ${e.error}` });
  if (kind === "openai") {
    return addLedger({
      ...base,
      what: `${e.model} at ${e.host} answered${tokensText(e.usage)}. Sent ${formatBytes(e.sent ?? 0)}, received ${formatBytes(e.received ?? 0)}.`,
    });
  }
  if (kind === "mock") return addLedger({ ...base, what: "The demo's @demo.mock function stood in for the language model." });
  const speed = e.usage?.extra?.decode_tokens_per_s;
  addLedger({
    ...base,
    what: `Language model ${String(e.model ?? "").replace(/-MLC$/, "")} answered${tokensText(e.usage)}${speed ? ` (${Math.round(speed)} tokens/s)` : ""}.`,
  });
}

/** ": 812 tokens in, 46 out" from an OpenAI-style usage object (empty when there's none) */
function tokensText(usage) {
  if (!usage || usage.prompt_tokens == null) return "";
  const n = (x) => Number(x ?? 0).toLocaleString();
  return `: ${n(usage.prompt_tokens)} tokens in, ${n(usage.completion_tokens)} out`;
}

function updateLLMEntry(update) {
  const entry = { ...(llmEntries.get(update.id) || {}), ...update };
  llmEntries.set(update.id, entry);
  ledgerForLLM(entry);
  for (const panel of document.querySelectorAll("[data-llm-log]")) {
    let node = panel.querySelector(`[data-llm-id="${entry.id}"]`);
    const fresh = renderLLMEntry(entry);
    if (node) {
      fresh.open = node.open;
      node.replaceWith(fresh);
    } else {
      panel.querySelector(".wd-empty")?.remove();
      panel.prepend(fresh);
    }
  }
}

function renderLLMEntry(e) {
  const meta = [e.backend, e.model].filter(Boolean).join(" · ") || "LLM";
  const status = e.status === "pending" ? "running…" : e.status === "error" ? "failed" : `${e.ms} ms`;
  return h(
    "details",
    { class: "wd-llm-entry", "data-llm-id": e.id, "data-status": e.status },
    h("summary", {}, h("span", {}, `Call ${e.id}`), h("span", { class: "wd-muted" }, `${meta} · ${status}`)),
    ...llmDetail(e)
  );
}

/** An LLM call's messages, output schema and reply (or error), as nodes */
function llmDetail(e) {
  return [
    ...(e.messages || []).map((m) => h("div", { class: "wd-msg", "data-role": m.role }, h("span", { class: "wd-msg-role" }, m.role), h("pre", {}, m.content))),
    e.schema ? h("details", { class: "wd-schema" }, h("summary", {}, "Output schema (JSON)"), h("pre", {}, JSON.stringify(e.schema, null, 2))) : "",
    e.response != null ? h("div", { class: "wd-msg", "data-role": "assistant" }, h("span", { class: "wd-msg-role" }, "reply"), h("pre", {}, prettyJSON(e.response))) : "",
    e.status === "pending" ? h("p", { class: "wd-muted" }, "Waiting for the reply…") : "",
    e.error ? h("p", { class: "wd-loader-error" }, e.error) : "",
  ].filter((n) => n !== "");
}

function prettyJSON(text) {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

// ===========================================================================
// LLM status pill & settings
// ===========================================================================

function buildChrome() {
  document.body.append(
    h("div", { class: "wd-toasts", "aria-live": "assertive" }),
    h(
      "button",
      { type: "button", class: "wd-llm-pill", "data-state": "loading", onclick: () => openSettings(), title: "LLM settings" },
      h("span", { class: "wd-dot", "aria-hidden": "true" }),
      h("span", { class: "wd-llm-pill-text" }, "LLM: starting")
    )
  );
  themeToggle();
  for (const panel of document.querySelectorAll("[data-llm-log]")) {
    panel.append(h("p", { class: "wd-empty wd-muted" }, "No LLM calls yet."));
  }
  for (const panel of document.querySelectorAll("[data-ledger]")) {
    panel.append(h("p", { class: "wd-empty wd-muted" }, "Nothing has run yet."));
  }
}

// ---------- light / dark / system theme (remembered per browser) ----------

const THEMES = ["system", "light", "dark"];
const THEME_KEY = "webdemo:theme";
const THEME_LABELS = { system: "System", light: "Light", dark: "Dark" };
const ICON = (body) =>
  `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
const THEME_ICONS = {
  system: ICON('<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/>'),
  light: ICON('<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'),
  dark: ICON('<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>'),
};

/**
 * Adds the light / dark / system button (bottom-left) and applies the saved choice. start() calls it;
 * pages that don't run a demo (like a list of demos) can call it themselves:
 *   import { themeToggle } from "./template/webdemo.js"; themeToggle();
 */
export function themeToggle() {
  if (!document.querySelector(".wd-theme-toggle")) {
    document.body.append(h("button", { type: "button", class: "wd-theme-toggle", onclick: cycleTheme }));
  }
  applyTheme(savedTheme());
}

function savedTheme() {
  try {
    const t = localStorage.getItem(THEME_KEY);
    return THEMES.includes(t) ? t : "system";
  } catch {
    return "system";
  }
}

let currentTheme = "system";

function applyTheme(theme) {
  currentTheme = theme;
  if (theme === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  const btn = document.querySelector(".wd-theme-toggle");
  if (btn) {
    btn.innerHTML = `${THEME_ICONS[theme]}<span>${THEME_LABELS[theme]}</span>`;
    const next = THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length];
    btn.title = `Theme: ${THEME_LABELS[theme]} (click for ${THEME_LABELS[next]})`;
    btn.setAttribute("aria-label", btn.title);
  }
}

function cycleTheme() {
  const next = THEMES[(THEMES.indexOf(currentTheme) + 1) % THEMES.length];
  try {
    if (next === "system") localStorage.removeItem(THEME_KEY);
    else localStorage.setItem(THEME_KEY, next);
  } catch {}
  applyTheme(next);
}

function setLLMStatus(text, kind, backend) {
  const pill = document.querySelector(".wd-llm-pill");
  const label = backend ? `${backend.kind === "webllm" ? backend.label : backend.kind === "openai" ? backend.label : backend.kind}` : "";
  state.$llm = kind;
  if (pill) {
    pill.dataset.state = kind;
    pill.querySelector(".wd-llm-pill-text").textContent = `LLM: ${label ? `${label} · ` : ""}${text}`;
  }
  render();
}

function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(settingsKey) || "{}");
    const key = sessionStorage.getItem(`${settingsKey}:key`) || saved.openai?.apiKey || "";
    return { ...saved, openai: { ...config.llm.openai, ...(saved.openai || {}), apiKey: key } };
  } catch {
    return { openai: { ...config.llm.openai } };
  }
}

function saveSettings(s) {
  try {
    const { apiKey, ...openai } = s.openai || {};
    const stored = { ...s, openai: s.remember ? { ...openai, apiKey } : openai };
    localStorage.setItem(settingsKey, JSON.stringify(stored));
    if (!s.remember && apiKey) sessionStorage.setItem(`${settingsKey}:key`, apiKey);
    else sessionStorage.removeItem(`${settingsKey}:key`);
  } catch {}
}

function openSettings(preselect) {
  const s = loadSettings();
  // "default" = no saved choice: use whatever demo.config.js says (an older saved "auto" counts as that too)
  const current = preselect || (s.backend && s.backend !== "auto" ? s.backend : "default");
  const demoModel = (config.llm.webllm.model || "").replace(/-MLC$/, "");
  const inBrowser = demoModel ? `in-browser ${demoModel}` : "in-browser model";
  const demoLabel =
    config.llm.backend === "auto" ? `${inBrowser}, when this browser can run it`
    : config.llm.backend === "webllm" ? inBrowser
    : (BACKENDS[config.llm.backend] ?? config.llm.backend);
  const dlg = h("dialog", { class: "wd-dialog" });
  const form = h("form", { method: "dialog" });

  const options = [["default", `Demo's default (${demoLabel})`], ...Object.entries(BACKENDS)];
  const radios = options.map(([value, label]) =>
    h("label", { class: "wd-radio" }, h("input", { type: "radio", name: "backend", value, ...(value === current ? { checked: "" } : {}) }), label)
  );
  const field = (label, name, value, attrs = {}) =>
    h("label", { class: "wd-field" }, h("span", {}, label), h("input", { name, value: value ?? "", ...attrs }));

  form.append(
    h("h2", {}, "LLM settings"),
    h("fieldset", {}, h("legend", {}, "Where should LLM calls go?"), ...radios),
    h(
      "fieldset",
      { class: "wd-when", "data-when": "webllm" },
      h("legend", {}, "In-browser model"),
      modelPicker(s.webllmModel)
    ),
    h(
      "fieldset",
      { class: "wd-when", "data-when": "openai" },
      h("legend", {}, "OpenAI-compatible API"),
      field("Base URL", "baseUrl", s.openai.baseUrl, { placeholder: "https://api.openai.com/v1", spellcheck: "false" }),
      field("Model", "model", s.openai.model, { spellcheck: "false" }),
      field("API key", "apiKey", s.openai.apiKey, { type: "password", autocomplete: "off" }),
      h("label", { class: "wd-radio" }, h("input", { type: "checkbox", name: "remember", ...(s.remember ? { checked: "" } : {}) }), "Remember the key on this device"),
      h("p", { class: "wd-muted" }, "Requests go straight from this browser to that URL; the key never leaves your device otherwise. Without “remember”, it's kept only for this tab.")
    ),
    h(
      "fieldset",
      {},
      h("legend", {}, "Storage on this device"),
      h("div", { class: "wd-storage" }, h("p", { class: "wd-muted" }, "Checking…"))
    ),
    h(
      "div",
      { class: "wd-dialog-actions" },
      h("button", { type: "button", class: "wd-btn wd-btn-quiet", onclick: () => { localStorage.removeItem(settingsKey); sessionStorage.removeItem(`${settingsKey}:key`); location.reload(); } }, "Reset to default"),
      h("button", { type: "button", class: "wd-btn wd-btn-quiet", onclick: () => dlg.close() }, "Cancel"),
      h("button", { type: "submit", class: "wd-btn", value: "save" }, "Save and reload")
    )
  );

  const sync = () => {
    // only explicit choices show their settings; "Demo's default" uses the demo's own
    const chosen = form.elements.backend.value;
    for (const fs of form.querySelectorAll(".wd-when")) fs.hidden = !fs.dataset.when.split(" ").includes(chosen);
  };
  form.addEventListener("change", sync);
  form.addEventListener("submit", (e) => {
    if (e.submitter?.value !== "save") return;
    const f = form.elements;
    saveSettings({
      backend: f.backend.value === "default" ? undefined : f.backend.value, // nothing saved = follow the demo
      webllmModel: f.backend.value === "webllm" ? pickedModel(f) : "",
      remember: f.remember.checked,
      openai: { baseUrl: f.baseUrl.value.trim(), model: f.model.value.trim(), apiKey: f.apiKey.value.trim() },
    });
    const url = new URL(location.href);
    url.searchParams.delete("llm");
    location.href = url.toString();
  });
  dlg.addEventListener("close", () => dlg.remove());
  dlg.append(form);
  document.body.append(dlg);
  sync();
  dlg.showModal();
  showStorage(form.querySelector(".wd-storage"));
  describeModelChoices(form);
}

const OTHER_MODEL = "__other__";

/** The in-browser models offered in LLM settings: the demo's list (or the defaults), plus its own models */
function modelChoices() {
  const w = config.llm.webllm;
  return [...new Set([...(w.choices || DEFAULT_MODEL_CHOICES), w.model, w.lowMemoryModel].filter(Boolean))];
}

/** A dropdown of suggested models, plus "More models…" for everything else in WebLLM's catalog */
function modelPicker(saved) {
  const choices = modelChoices();
  const initial = saved ? (choices.includes(saved) ? saved : OTHER_MODEL) : config.llm.webllm.model || choices[0];
  const select = h(
    "select",
    { name: "webllmChoice", "aria-label": "In-browser model" },
    ...choices.map((id) => h("option", { value: id }, id.replace(/-MLC$/, ""))),
    h("option", { value: OTHER_MODEL }, "More models…")
  );
  select.value = initial;

  // "More models…": every model in the catalog (filled in once it loads), or a text box if it can't load
  const more = h(
    "label",
    { class: "wd-field wd-more-models" },
    h("span", {}, "All models built into WebLLM"),
    h("select", { name: "webllmMore", "data-saved": initial === OTHER_MODEL ? saved : "" }, h("option", { value: "" }, "Loading the list…"))
  );
  const typed = h(
    "label",
    { class: "wd-field" },
    h("span", {}, "Model id"),
    h("input", { name: "webllmModel", value: initial === OTHER_MODEL ? saved : "", spellcheck: "false", placeholder: "e.g. Llama-3.2-1B-Instruct-q4f16_1-MLC" })
  );
  typed.hidden = true; // only if the catalog can't be loaded
  const sync = () => {
    const other = select.value === OTHER_MODEL;
    more.hidden = !other || more.dataset.failed === "1";
    typed.hidden = !other || more.dataset.failed !== "1";
  };
  select.addEventListener("change", sync);
  more.addEventListener("wd-loaded", sync);
  sync();

  return h(
    "div",
    {},
    h("label", { class: "wd-field" }, h("span", {}, "Model"), select),
    more,
    typed,
    h(
      "p",
      { class: "wd-muted" },
      "Bigger models read more reliably but take longer to download and need more memory. Models run in your browser with ",
      h("a", { href: "https://github.com/mlc-ai/web-llm", target: "_blank", rel: "noopener" }, "WebLLM"),
      "."
    )
  );
}

/** The chosen model id from the picker's fields */
function pickedModel(f) {
  if (f.webllmChoice.value !== OTHER_MODEL) return f.webllmChoice.value;
  const more = f.webllmMore;
  return (more && !more.closest("label").hidden ? more.value : f.webllmModel.value).trim();
}

/** Labels each model with its size and whether it's downloaded, and fills the "More models…" list */
async function describeModelChoices(form) {
  const select = form.elements.webllmChoice;
  const moreSelect = form.elements.webllmMore;
  if (!select) return;
  const [catalog, stored] = await Promise.all([modelCatalog(), modelStorage().catch(() => ({ models: [] }))]);
  const sizes = Object.fromEntries((catalog || []).map((m) => [m.id, m.mb]));
  const downloaded = new Set(stored.models.map((m) => m.id));
  const label = (id) => {
    const parts = [id.replace(/-MLC$/, "")];
    if (id === config.llm.webllm.model) parts[0] += " (the demo's default)";
    if (sizes[id]) parts.push(`~${(sizes[id] / 1000).toFixed(1)} GB`);
    if (downloaded.has(id) || downloaded.has(id.replace("q4f16", "q4f32"))) parts.push("downloaded");
    return parts.join(" · ");
  };
  for (const option of select.options) if (option.value !== OTHER_MODEL) option.textContent = label(option.value);

  const moreLabel = moreSelect.closest("label");
  if (!catalog) {
    moreLabel.dataset.failed = "1"; // offline or blocked: fall back to typing an id
  } else {
    const saved = moreSelect.dataset.saved;
    const ids = catalog.map((m) => m.id);
    if (saved && !ids.includes(saved)) ids.unshift(saved); // keep a custom id someone saved earlier
    moreSelect.replaceChildren(...ids.map((id) => h("option", { value: id }, label(id))));
    moreSelect.value = saved || config.llm.webllm.model || ids[0];
  }
  moreLabel.dispatchEvent(new Event("wd-loaded"));
}

/** Fills the settings dialog's storage section: downloaded models, sizes, and Remove buttons */
async function showStorage(box) {
  let info;
  try {
    info = await modelStorage();
  } catch (e) {
    box.replaceChildren(h("p", { class: "wd-muted" }, `Couldn't check storage (${e.message}).`));
    return;
  }
  const size = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`);
  const busy = (button, run) => async () => {
    button.disabled = true;
    button.textContent = "Removing…";
    await run();
    showStorage(box);
  };

  const rows = info.models.map(({ id, bytes }) => {
    const remove = h("button", { type: "button", class: "wd-btn wd-btn-quiet wd-btn-small" }, "Remove");
    remove.addEventListener("click", busy(remove, () => removeModel(id)));
    return h("li", {}, h("span", {}, `${id.replace(/-MLC$/, "")} · ${size(bytes)}`), remove);
  });

  const parts = [];
  if (rows.length) {
    parts.push(h("p", {}, "Language models downloaded by this site:"), h("ul", { class: "wd-storage-list" }, ...rows));
    if (info.otherBytes > 0) parts.push(h("p", { class: "wd-muted" }, `Plus ${size(info.otherBytes)} of supporting files.`));
    const all = h("button", { type: "button", class: "wd-btn wd-btn-quiet wd-btn-small" }, "Remove all downloaded models");
    all.addEventListener("click", busy(all, removeAllModels));
    parts.push(
      h("p", {}, all),
      h("p", { class: "wd-muted" }, "A model in use keeps working until you reload; it downloads again the next time it's needed.")
    );
  } else {
    parts.push(h("p", { class: "wd-muted" }, "No language models are stored for this site."));
  }
  const total = info.models.reduce((sum, m) => sum + m.bytes, info.otherBytes);
  if (total > 0) parts.push(h("p", { class: "wd-muted" }, `In total, about ${size(total)} of this browser's storage.`));
  box.replaceChildren(...parts);
}

// ===========================================================================
// Helpers
// ===========================================================================

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "value" && tag !== "button") el.value = v;
    else el.setAttribute(k, v);
  }
  for (const c of children) if (c !== "" && c != null) el.append(c);
  return el;
}

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => ((resolve = res), (reject = rej)));
  return { promise, resolve, reject };
}

function jsonSafe(obj) {
  return JSON.parse(JSON.stringify(obj));
}
