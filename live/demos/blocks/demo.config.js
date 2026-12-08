// Demo configuration: what to load, and which LLM to use.
// (The name and subtitle come from index.html's <title> and <meta name="description">.)
export default {
  python: {
    // installed with micropip (PyPI names; pin versions for reproducible demos)
    packages: ["polycog-cognition==1.0.6"],
    // exact versions of every package (make one with ?freeze; see the README)
    lockFile: "pyodide-lock.json",
    // your Python files, relative to `root`; `main` is imported at startup
    root: "python/",
    files: ["app.py", "blocks.py", "blocksllm.py"],
    main: "app",
    // forward Python logging to the browser console and data-log panels: one level ("WARNING"),
    // levels per logger ("" = everything else), or null for none. Override with ?log=... in the URL.
    // note cognition is chatty at INFO/DEBUG (every decision-process phase is logged)
    logLevel: { "": "WARNING", app: "INFO" },
  },

  llm: {
    // "auto" (WebLLM when WebGPU is available, else ask), "webllm", "openai", "mock", or "none".
    // Visitors can override this from the LLM pill, and you can with ?llm=mock in the URL.
    backend: "auto",
    // keep the loading screen up until the model is ready (visitors can skip ahead)
    waitForModel: true,
    webllm: {
      // ids from WebLLM's prebuilt model list; q4f16 builds fall back to q4f32 when the GPU needs it
      // 3B: on 15 test descriptions it read 7 correctly with the "facts" reading (direct: 4); 1.5B read 6 (2).
      // It reads all four example chips correctly with facts, and none with direct.
      // (about 1.7 GB to download, once; Water jugs uses the same model, so it's often cached)
      model: "Qwen2.5-1.5B-Instruct-q4f16_1-MLC",
      // used on devices that report 4 GB of memory or less (Chrome/Edge/Android report it; Safari doesn't)
      lowMemoryModel: "Qwen2.5-0.5B-Instruct-q4f16_1-MLC",
    },
    // defaults for the "your own API key" option (visitors enter the key)
    openai: { baseUrl: "https://api.openai.com/v1", model: "gpt-4.1-mini" },
  },

  // the demo's own settings (Python reads them as demo.params); the search needs no step budget
  params: {},
};
