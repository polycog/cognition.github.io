# Polycog web demo template

A copy-and-customize template for running [polycog-cognition](https://docs.polycog.ai) demos entirely in the browser:

- **Python** runs in [Pyodide](https://pyodide.org) (in a Web Worker, so the page stays responsive).
- **Packages** are installed with micropip from PyPI.
- **The LLM** runs in the browser with [WebLLM](https://github.com/mlc-ai/web-llm) on WebGPU. You can also use a mock written in Python, or an OpenAI-compatible API with the visitor's own key.
- A **loading screen** shows each setup stage, then reveals the demo.
- The **UI is plain HTML** with a few `data-` attributes. There's no build step, no npm and no frontend framework. You write Python actions, and the page re-renders from the state they return.

This folder holds the shared template and three demos built on it:

- **Hello** (`demos/hello/`): the starter. A language model sorts a message into one of a few intents (cognition's `AsyncEnumClassifier`), and plain code writes the reply. Copy this one to start a new demo.
- **Water jugs** (`demos/waterjug/`): the full showcase. It reads a puzzle into a typed, editable contract, plans with cognition's `SearchPlanner`, and plays the plan back on an animated stage. It started from the [web-wj](https://github.com/polycog/cognition/tree/main/examples/web-wj) Streamlit example, and its contract, planner and layout come from an earlier gateway-based version of the demo.
- **Blocks World** (`demos/blocks/`): the same shape as Water jugs, with two toggles. The language model either writes the stacks itself or writes short facts ("C on A") that code turns into stacks and checks; the planner searches breadth-first or with A* (a misplaced-blocks heuristic), and the page compares the two.

## Layout

```
index.html                ← the list of demos
icon.svg                  ← its favicon
template/                 ← shared by every demo; don't edit inside a demo
  webdemo.js / .css       ← loading screen, bindings, playback, ledger, LLM routing, settings
  polycog-theme.css       ← the polycog.ai look
  webdemo.py              ← Python side: demo.action, demo.update, demo.model, demo.mock, ...
  py-worker.js            ← Pyodide worker (installs packages, runs your Python)
  llm.js, llm-worker.js   ← WebLLM / OpenAI-compatible / mock backends
demos/
  hello/                  ← the starter
    index.html            ← the page (HTML + data- attributes)
    demo.config.js        ← title, packages, Python files, LLM choice, params
    pyodide-lock.json     ← exact package versions (see "Pinning packages")
    icon.svg              ← favicon
    python/app.py         ← @demo.action functions and the mock
  waterjug/               ← the same, plus:
    ui.js                 ← a custom renderer (the animated jugs)
    apple-touch-icon.png  ← 180×180 home-screen icon for iOS
    python/jugs.py, jugllm.py
  blocks/                 ← Blocks World: the same layout as waterjug
    python/blocks.py, blocksllm.py
```

Each demo's page loads the template with `../../template/…`, so a template fix reaches every demo at once. To publish a single demo on its own, copy its folder and `template/` side by side and change those paths to `template/…`.

## Running it

Serve the top folder over HTTP. Opening it as a `file://` page doesn't work, because browsers block module workers there.

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000 for the list, or a demo directly, e.g. http://localhost:8000/demos/hello/. Useful URL flags:

- `?llm=mock` uses your `@demo.mock` function. No model download, and good for development and tests.
- `?llm=webllm`, `?llm=openai` and `?llm=none` force the other backends.
- `?log=DEBUG` forwards all Python logging at that level; `?log=cognition=DEBUG,app=INFO` sets levels per logger. Either overrides `python.logLevel` for that visit.
- `?freeze` installs the latest matching packages and offers a lock file pinning them (see "Pinning packages").

To deploy, upload the top folder to any static host (for example GitHub Pages). No special headers are required.

## Starting a new demo

1. Copy `demos/hello/` to `demos/<your-demo>/`.
2. In `index.html`, set the `<title>` (the demo's name) and `<meta name="description">` (a one-line subtitle); the loading screen and link previews use both. In `demo.config.js`, list your Python files under `python.files` and add any packages. Put demo-specific values in `params`.
3. Write your actions in `python/app.py` (split into more files as it grows). Pass `demo.model` to cognition's language helpers (or to any Pydantic AI `Agent`), and write a `@demo.mock` so the demo works with `?llm=mock`.
4. Rewrite `index.html`: forms and buttons with `data-action`, results with `data-text`, `data-show` and the other bindings (see "HTML side"). Keep the `data-ledger` panel if you want "what ran where".
5. Replace `icon.svg`, and add an `apple-touch-icon.png` if people may save the demo to a phone's home screen.
6. If you changed `python.packages`, make a new lock file: visit the demo with `?freeze`, download the file it offers, and save it as `pyodide-lock.json` in the demo folder.
7. Add a card for it to the top-level `index.html`.

Reach for a custom renderer (`ui.js`, as in Water jugs) only when bindings can't express a visual, e.g. animation.

## Pinning packages

`python.packages` names what to install, but their dependencies (pydantic-ai, httpx2 and so on) would otherwise resolve to the newest matching releases on every visit, so a demo that works today could break after an upstream release. A lock file pins every package to an exact version and download URL. It also skips dependency resolution, so startup is much faster: Water jugs went from about 11 s to 2.4 s here.

- **Make one:** open the demo with `?freeze` (`?llm=mock&freeze` avoids loading the model). After installing, the page offers **Download pyodide-lock.json**. Save it in the demo folder. It lists only your packages and their dependencies.
- **Use it:** set `python: { lockFile: "pyodide-lock.json" }` in `demo.config.js`. The loading screen then says the packages are "pinned by pyodide-lock.json".
- **Update it** whenever you change `python.packages`, want newer versions, or move to a new Pyodide. A lock file belongs to one Pyodide version; if they don't match, or the file is missing, the template logs a warning and installs the latest matching packages instead.

## Configuration

`demo.config.js` has two kinds of keys:

- **Template settings** (`python`, `llm`) configure template features. The template reads them.
- **`params`** belongs to your demo. The template never reads it; it's handed to Python as `demo.params` (a plain dict). Use it for example prompts, limits, feature flags and similar demo-specific values, so they don't end up hard-coded in Python or mixed in with template settings.

```js
params: { maxPlannerSteps: 250000 },
```

```python
MAX_PLANNER_STEPS = int(demo.params.get("maxPlannerSteps", 250_000))
```

The demo's name and subtitle aren't in the config: the loading screen reads them from the page's `<title>` and `<meta name="description">`, so they're written once (and link previews and search engines use the same tags). `title` and `subtitle` still work in the config as overrides.

`python.logLevel` sets which Python `logging` output reaches the browser console and `data-log` panels. It accepts one level for everything (`"WARNING"`), a level per logger name (`{ "": "WARNING", app: "INFO" }`, where `""` covers all other loggers and the most specific name wins), or `null` for none.

## Python side

```python
from pydantic_ai import Agent
from webdemo import LLMRequest, demo

agent = Agent(demo.model, output_type=MyOutput)   # demo.model: a Pydantic AI Model backed by the page's LLM

@demo.action
async def solve(description: str, max_steps: int = 100):
    demo.update(phase="Thinking…")                # push state at any time
    result = await agent.run(description)
    return {"answer": result.output, "phase": ""} # a returned dict updates state too

@demo.mock
def fake_llm(request: LLMRequest) -> MyOutput:    # used when the backend is "mock"
    return MyOutput(...)                          # or a str / dict; union outputs are wrapped for you
```

- **Action arguments** come from the triggering form's named fields. Number and range inputs arrive as numbers and checkboxes as booleans. Fields the function doesn't accept are ignored.
- **Return values:** a returned `dict` is merged into page state. `None` changes nothing. Any other value is stored under the action's name. Pydantic models and dataclasses are serialized for you.
- **Exceptions** appear in a toast with the Python traceback.
- **`demo.log(...)`** writes to `data-log` panels. With `python.logLevel` set, Python `logging` output is forwarded there too.
- **`demo.params`** holds the `params` object from `demo.config.js`.
- **`Tone`** (from `webdemo`) names the colors that status lines and alert boxes understand: `Tone.SUCCESS` (green), `Tone.WARNING` (amber), `Tone.ERROR` (red) and `Tone.NEUTRAL`. Return one for an element bound with `data-bind-data-tone`, e.g. `{"status": "Saved", "status_tone": Tone.SUCCESS}`.
- **`demo.note(text, ms=None, where=Where.CPU)`** adds a row to the "what ran where" ledger (`data-ledger`). `Where` (from `webdemo`) lists the places; a typo raises an error rather than producing an odd row. Rows show where the work ran, each with a small icon: **Setup** (one-time: starting Python and loading the model, downloaded on the first visit and cached after), **Your CPU** (Python: your actions, the planner), **Your GPU** (the in-browser model's answers), **Network** (an API backend, with bytes sent) or **Mock**. Setup rows and every LLM call are added automatically.
- **Long-running actions** can show progress and be stopped. Call `demo.update(...)` as you go, and every so often `if await demo.checkpoint(): ...stop...`. `checkpoint()` yields to the browser and returns True once the visitor pressed a `data-cancel="<action>"` button. This needs an `async def` action.
- **`demo.model`** works anywhere a Pydantic AI `Model` is expected: `Agent(...)`, and cognition's language helpers: `EnumClassifier`, `ModelPopulator` and `describe_facts`, or their async twins `AsyncEnumClassifier`, `AsyncModelPopulator` and `describe_facts_async` (cognition 1.0.6+). Structured output uses the JSON schema directly: the schema is included in the prompt, and WebLLM constrains decoding to match it. For union outputs (`A | B`), the model is shown a flat "one of these objects" schema rather than Pydantic AI's `{"result": {"kind", "data"}}` wrapper, and the reply is wrapped back before validation. Small models handle the flat form far better. Function tools also work, via a JSON "pick a tool" schema.

### Sync or async?

Both work, and the template detects which one you wrote for each action:

- **`async def` + `await agent.run(...)`** works in every browser. So do cognition's async helpers: `await AsyncModelPopulator(...)(text, demo.model)` and the like.
- **Plain `def` + `agent.run_sync(...)`** (and cognition's synchronous `EnumClassifier`, `ModelPopulator` and `describe_facts`) also works in browsers with [JSPI](https://caniuse.com/wf-wasm-jspi). Chrome and Edge have it, and Firefox and Safari are adding it in recent releases. Where JSPI is missing, the action fails with a message suggesting you switch to `async`.

Prefer async. WaterJug's `read_puzzle` uses `AsyncEnumClassifier` and `AsyncModelPopulator`, so it needs no JSPI; the sync classes would work the same way in browsers that have it.

## HTML side

| Attribute | Effect |
|---|---|
| `<form data-action="solve">` | On submit, calls `solve(**fields)` |
| `<button data-action="reset">` | On click, calls `reset(**fields of enclosing form)` |
| `<input name="step" data-action="show_step">` | On change, calls `show_step(step=value)`, plus the other fields of its form if it's in one. Sliders fire on `input`; override with `data-on` and `data-debounce="ms"` (handy for live validation as you type) |
| `<button data-cancel="plan">` | Asks the running `plan` action to stop (see `demo.checkpoint()`) |
| `data-arg-foo="1"` | Adds a fixed argument (JSON values are parsed) |
| `data-text="key"` | Text content (keys can be dotted: `problem.vol1`) |
| `data-html="key"` | Inner HTML (e.g. an SVG string built in Python) |
| `data-show` / `data-hide="key"` | Visibility based on whether the value is truthy |
| `data-value="key"` | Form field value, written only when an update from Python includes that key (so re-renders never undo a visitor's edits) |
| `<select data-options="key">` | Options from `["a", "b"]` or `[{"value": ..., "label": ...}]`; the current choice is kept if it still exists |
| `data-table="key"` | Table from `{"columns": [...], "rows": [[...]]}` or a list of dicts. `data-selected="key"` highlights a row |
| `data-bind-<attr>="key"` | Any attribute, e.g. `data-bind-max="last_step"` or `data-bind-data-tone="tone"` |
| `data-render="name"` | Calls a renderer you register in JS, `renderer("name", (el, state) => …)`, after every update (see `ui.js`) |
| `data-player="frames"` | Playback for a list of `{label, …}` frames; writes the current index to `data-frame` (default `frame`). Put `data-player-controls` (Back / Play / Next, auto-paced) and `data-player-steps` (clickable numbered steps) inside it. While playing, `--wd-step-ms` on `<html>` holds the per-step time for CSS transitions |
| `data-ledger` | "What ran where": setup, every LLM call, and `demo.note(...)` rows. An LLM call's row appears when the call starts and expands (click it) to show the prompt messages, output schema and reply |
| `data-llm-log` | A standalone list of LLM calls with the same details, for demos without a ledger |
| `data-log` | Output from `demo.log` and Python logging |

Built-in state you can bind to: `$config` (the demo's config, e.g. `data-text="$config.params.maxPlannerSteps"`), `$busy` (an action is running), `$busy_<action>` (that action is running, e.g. `data-show="$busy_plan"` on a Stop button), `$error` (last error message) and `$llm` (LLM status).

### Custom visuals

When bindings aren't enough (animation, drawing), register a renderer in a small JS file and import it before `start()`:

```js
// ui.js
import { renderer } from "./template/webdemo.js";
renderer("jugs", (el, state) => { /* build once, then update incrementally */ });
```

It runs after every state change with the whole state, so keep updates incremental: change heights, don't rebuild. That way CSS transitions can animate between steps.

`template/webdemo.css` provides a few optional classes: `wd-page`, `wd-card`, `wd-field`, `wd-btn`, `wd-alert[data-tone]`, `wd-grid`, `wd-row`, `wd-chips`/`wd-chip` (example buttons), `wd-msg-line[data-tone]` (status lines) and `wd-sr` (screen-reader-only text). It supports light and dark mode: visitors can follow their system setting or pick Light or Dark with the theme button (bottom-left), and the choice is remembered in their browser. You can also force a theme with `<html data-theme="light">`. To restyle, override the `--wd-*` custom properties.

`template/polycog-theme.css` layers the polycog.ai look on top: warm paper background with soft purple and gold glows, DM Serif Display headings, Quicksand text, purple and gold accents, and square uppercase buttons. It includes a matching dark mode (the site itself has none) and adds a `wd-eyebrow` class for the small purple label above a title. Link it after `webdemo.css`; remove that `<link>` for the neutral look.

## LLM backends

| Backend | When | Notes |
|---|---|---|
| `webllm` | Default when WebGPU is available | The model downloads on first visit and is cached by the browser (visitors can see its size and remove it under **LLM settings → Storage on this device**). Devices that report 4 GB of memory or less (Chrome, Edge and Android report it; Safari doesn't) get `lowMemoryModel`. GPUs without f16 support get the q4f32 build automatically |
| `mock` | `?llm=mock`, or the visitor picks it when WebGPU is missing | Your `@demo.mock` function, in Python |
| `openai` | The visitor picks it in **LLM settings** (the pill in the bottom-right corner) | Any OpenAI-compatible `/chat/completions` endpoint that allows browser (CORS) requests. The key stays on the visitor's device |
| `none` | `?llm=none` | LLM calls raise an error |

With `"auto"` and no WebGPU, the loading screen asks the visitor whether to use mock responses or enter their own API key. The same choice appears if the in-browser model fails to load.

Visitors can override the backend in **LLM settings**. **Demo's default** saves nothing and follows `llm.backend` in `demo.config.js`; picking any other option saves that choice in their browser. Picking **In-browser model** shows a dropdown of models with their sizes and whether they're already downloaded, plus **More models…**, which lists every text model built into this WebLLM version (smallest first, with sizes), so visitors never need to know or paste a model id. If that catalog can't load, a text box for an id appears instead. The list defaults to Qwen2.5 0.5B, 1.5B and 3B (plus the demo's own models); a demo can set its own with `llm.webllm.choices: ["…-MLC", …]`.

## Versions

- Pyodide 314.0.8 (Python 3.14): set in `template/py-worker.js`.
- WebLLM 0.2.89: set in `template/llm.js` and `template/llm-worker.js`.
- polycog-cognition 1.0.6 (with pydantic-ai-slim 2.78) and everything under it: pinned by each demo's `pyodide-lock.json`.
