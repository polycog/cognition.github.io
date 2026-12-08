// Python worker: loads Pyodide, installs packages, runs the demo's Python code,
// and relays action calls / LLM requests to and from the page (webdemo.js).
// Part of the template: you shouldn't need to edit this file.

const PYODIDE_VERSION = "314.0.8";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

let pyodide = null;
let demo = null; // the Python `webdemo.demo` object (PyProxy)
let actionKinds = {}; // name -> true if async
const pendingLLM = new Map();
const cancelled = new Set(); // actions asked to stop (Python polls demo.cancelled)
let llmSeq = 0;
let onStdout = (line) => post({ type: "stdout", line });

const post = (msg) => self.postMessage(msg);
const stage = (id, status, detail = "", progress = null) =>
  post({ type: "stage", id, status, detail, progress });

self.onmessage = async ({ data: msg }) => {
  switch (msg.type) {
    case "init":
      return init(msg);
    case "call":
      cancelled.delete(msg.action);
      return call(msg);
    case "cancel":
      cancelled.add(msg.action);
      return;
    case "llm-result": {
      const p = pendingLLM.get(msg.id);
      pendingLLM.delete(msg.id);
      if (!p) return;
      return msg.ok ? p.resolve(JSON.stringify(msg.value)) : p.reject(new Error(msg.error));
    }
  }
};

async function init({ config, base, freeze }) {
  let current = "python";
  try {
    const packages = config.python?.packages ?? [];
    const lockFile = config.python?.lockFile;
    // a lock file pins every package to an exact version (skipped while making a new one with ?freeze)
    const lock = lockFile && !freeze ? await readLock(new URL(lockFile, base).href) : null;

    // --- 1. Python itself -------------------------------------------------
    stage("python", "active", `Downloading Pyodide ${PYODIDE_VERSION}…`);
    const { loadPyodide } = await import(`${PYODIDE_URL}pyodide.mjs`);
    pyodide = await loadPyodide({
      indexURL: PYODIDE_URL,
      ...(lock ? { lockFileURL: lock } : {}),
      stdout: (line) => onStdout(line),
      stderr: (line) => post({ type: "stderr", line }),
    });
    const pyVersion = pyodide.runPython("import sys; sys.version.split()[0]");
    stage("python", "done", `Python ${pyVersion} (Pyodide ${pyodide.version})`);

    // --- 2. Packages ------------------------------------------------------
    current = "packages";
    if (lock) {
      // exact versions, straight from the lock file: no dependency resolution against PyPI
      stage("packages", "active", "Loading pinned packages…");
      await pyodide.loadPackage(packages.map(packageName), {
        messageCallback: (m) => stage("packages", "active", m),
        errorCallback: (m) => post({ type: "stderr", line: m }),
      });
      stage("packages", "done", `${packages.join(", ")} (pinned by ${lockFile})`);
    } else {
      stage("packages", "active", "Loading micropip…");
      await pyodide.loadPackage("micropip", {
        messageCallback: (m) => stage("packages", "active", m),
        errorCallback: (m) => post({ type: "stderr", line: m }),
      });
      if (packages.length) {
        // micropip reports progress on stdout when verbose
        onStdout = (line) => {
          post({ type: "stdout", line });
          if (line.trim()) stage("packages", "active", line.trim());
        };
        pyodide.globals.set("_webdemo_pkgs", pyodide.toPy(packages));
        await pyodide.runPythonAsync(
          "import micropip\nawait micropip.install(_webdemo_pkgs, verbose=True)\ndel _webdemo_pkgs"
        );
        onStdout = (line) => post({ type: "stdout", line });
      }
      stage("packages", "done", packages.length ? packages.join(", ") : "none requested");
      if (freeze) {
        // ?freeze: record exactly what was installed, for python.lockFile
        const full = JSON.parse(await pyodide.runPythonAsync("import micropip\nmicropip.freeze()"));
        post({ type: "lockfile", file: lockFile || "pyodide-lock.json", json: JSON.stringify(trimLock(full, packages.map(packageName)), null, 1) });
      }
    }

    // --- 3. Demo code -----------------------------------------------------
    current = "code";
    stage("code", "active", "Fetching demo code…");
    const appDir = "/home/pyodide/demo";
    pyodide.FS.mkdirTree(appDir);

    const runtime = await fetchText(new URL("./webdemo.py", import.meta.url));
    pyodide.FS.writeFile(`${appDir}/webdemo.py`, runtime);

    const root = new URL(config.python?.root ?? "python/", base);
    for (const file of config.python?.files ?? []) {
      const path = `${appDir}/${file}`;
      pyodide.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
      pyodide.FS.writeFile(path, await fetchText(new URL(file, root)));
    }

    pyodide.registerJsModule("_webdemo_js", {
      post: (json) => post(JSON.parse(json)),
      cancelled: (action) => cancelled.has(action),
      llm: (json) =>
        new Promise((resolve, reject) => {
          const id = ++llmSeq;
          pendingLLM.set(id, { resolve, reject });
          post({ type: "llm-request", id, request: JSON.parse(json) });
        }),
    });

    pyodide.runPython(`import sys\nsys.path.insert(0, ${JSON.stringify(appDir)})`);
    demo = pyodide.pyimport("webdemo").demo;
    demo._setup(JSON.stringify(config));

    const main = config.python?.main ?? "app";
    stage("code", "active", `Running ${main}.py…`);
    // the main module may use top-level `await`-free setup code; run it with JSPI available
    // so that synchronous LLM calls at import time also work where supported
    await pyodide.runPythonAsync(`import ${main}`);

    const actions = JSON.parse(demo._describe());
    actionKinds = Object.fromEntries(actions.map((a) => [a.name, a.async]));
    stage("code", "done", `${actions.length} action${actions.length === 1 ? "" : "s"}: ${actions.map((a) => a.name).join(", ")}`);

    post({ type: "ready", actions, jspi: typeof WebAssembly.Suspending === "function", python: pyVersion, pyodide: pyodide.version });
  } catch (e) {
    stage(current, "error", errorText(e));
    post({ type: "failed", stage: current, error: errorText(e) });
  }
}

async function call({ id, action, args }) {
  try {
    const argsJson = JSON.stringify(args ?? {});
    let out;
    if (!(action in actionKinds)) {
      out = demo._call_sync(action, argsJson); // produces a helpful "no such action" error
    } else if (actionKinds[action]) {
      out = await demo._call_async(action, argsJson);
    } else if (demo._call_sync.callPromising) {
      // lets synchronous code block on promises (e.g. agent.run_sync) where JSPI exists
      out = await demo._call_sync.callPromising(action, argsJson);
    } else {
      out = demo._call_sync(action, argsJson);
    }
    post({ type: "result", id, ...JSON.parse(out) });
  } catch (e) {
    post({ type: "result", id, ok: false, error: errorText(e) });
  }
}

/** "polycog-cognition[extra]==1.0.6" -> "polycog-cognition" */
function packageName(spec) {
  return spec.split(/[<>=!~\[;\s]/)[0].trim();
}

function canonical(name) {
  return name.toLowerCase().replace(/[-_.]+/g, "-");
}

/**
 * Keeps only the requested packages and their dependencies from a full lock file, and makes
 * Pyodide's own wheel paths absolute so the lock works from wherever the demo is served.
 */
function trimLock(lock, roots) {
  const byName = new Map(Object.keys(lock.packages).map((k) => [canonical(k), k]));
  const keep = {};
  const todo = roots.map(canonical);
  while (todo.length) {
    const key = byName.get(todo.pop());
    if (!key || keep[key]) continue;
    const entry = { ...lock.packages[key] };
    if (!/^[a-z]+:\/\//i.test(entry.file_name)) entry.file_name = PYODIDE_URL + entry.file_name;
    keep[key] = entry;
    todo.push(...(entry.depends || []).map(canonical));
  }
  return {
    // the lock format itself doesn't record which Pyodide made it; readLock() checks this
    webdemo_pyodide_version: PYODIDE_VERSION,
    ...lock,
    packages: Object.fromEntries(Object.entries(keep).sort(([a], [b]) => a.localeCompare(b))),
  };
}

/** The lock file's URL if it exists and matches this Pyodide; otherwise null (with a warning) */
async function readLock(url) {
  const warn = (text) => post({ type: "log", level: "WARNING", name: "webdemo", text: `webdemo: ${text}` });
  try {
    const res = await fetch(url, { cache: "no-cache" });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    const data = await res.json();
    const made = data.webdemo_pyodide_version;
    if (made && made !== PYODIDE_VERSION) {
      warn(`ignoring ${url}: it was made for Pyodide ${made}, but this template uses ${PYODIDE_VERSION}. Regenerate it with ?freeze.`);
      return null;
    }
    return url;
  } catch (e) {
    warn(`couldn't use the lock file ${url} (${e.message}); installing the latest matching packages instead.`);
    return null;
  }
}

async function fetchText(url) {
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error(`Could not fetch ${url} (${res.status} ${res.statusText})`);
  return res.text();
}

function errorText(e) {
  return (e && (e.message || String(e))) || "Unknown error";
}
