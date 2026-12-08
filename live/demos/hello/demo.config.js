// Demo configuration: what to load, and which LLM to use.
// (The name and subtitle come from index.html's <title> and <meta name="description">.)
export default {
  python: {
    // installed with micropip (PyPI names). polycog-cognition also brings pydantic-ai,
    // which demo.model needs; keep it when you copy this folder for a cognition demo.
    packages: ["polycog-cognition==1.0.6"],
    // exact versions of every package (make one with ?freeze; see the README)
    lockFile: "pyodide-lock.json",
    root: "python/",
    files: ["app.py"],
    main: "app",
    logLevel: { "": "WARNING", app: "INFO" },
  },

  llm: {
    backend: "auto",
    waitForModel: true,
    webllm: {
      model: "Qwen2.5-1.5B-Instruct-q4f16_1-MLC",
      // used on devices that report 4 GB of memory or less (Chrome/Edge/Android report it; Safari doesn't)
      lowMemoryModel: "Qwen2.5-0.5B-Instruct-q4f16_1-MLC",
    },
    openai: { baseUrl: "https://api.openai.com/v1", model: "gpt-4.1-mini" },
  },

  // the demo's own settings (Python reads them as demo.params)
  params: {},
};
