"""
webdemo: the Python side of the web demo template.

Your demo code (``app.py`` and friends) imports ``demo`` and registers actions::

    from webdemo import demo

    @demo.action
    async def solve(description: str, max_steps: int = 100):
        result = await agent.run(description)      # agent built with demo.model
        return {"answer": result.output}           # a dict updates the UI state

The pieces:

* ``@demo.action``: exposes a function (sync or async) to the page. The page
  triggers it with ``data-action="name"``; form fields become keyword arguments.
* ``demo.update(**state)``: pushes values to the page at any time; elements
  bound with ``data-text="key"`` (and friends) re-render.
* ``demo.model``: a Pydantic AI ``Model`` backed by the browser's LLM (WebLLM,
  an OpenAI-compatible API, or your mock), so ``Agent(demo.model, ...)`` and
  cognition's language helpers just work.
* ``@demo.mock``: a Python function that stands in for the LLM (testing, and
  browsers without WebGPU).
* ``demo.log(...)``: appends a line to any ``data-log`` element on the page.
* ``demo.params``: the demo's own settings (``params`` in demo.config.js).
* ``demo.note(text, ms=..., where=Where.CPU)``: adds a row to the page's "what ran where" ledger (``data-ledger``).
* ``Tone``: the colors status lines and alert boxes understand (``Tone.SUCCESS``, ``Tone.ERROR``, ...).
* ``await demo.checkpoint()`` / ``demo.cancelled``: for long-running async actions, lets the page
  update and returns True once the visitor pressed a ``data-cancel`` button for this action.

This file is part of the template: you shouldn't need to edit it.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import logging
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import _webdemo_js  # type: ignore[import-not-found]  # registered by py-worker.js
from pydantic_core import to_jsonable_python

__all__ = ["demo", "Demo", "LLMRequest", "Tone", "Where"]

_logger = logging.getLogger("webdemo")

# the action currently running (per asyncio task), so demo.cancelled knows which cancel button applies
_current_action: contextvars.ContextVar[str | None] = contextvars.ContextVar("webdemo_action", default=None)


def _jsonable(value: Any) -> Any:
    return to_jsonable_python(value, fallback=str)


def _post(message: dict[str, Any]) -> None:
    _webdemo_js.post(json.dumps(message, default=str))


# ===========================================================================
# Where work ran (for the "what ran where" ledger)
# ===========================================================================


class Where(str, Enum):
    """Where work ran, for ``demo.note(..., where=Where.GPU)``; plain strings like "gpu" work too"""

    SETUP = "setup"  # one-time work: downloads on the first visit, then loading from cache
    CPU = "cpu"  # your Python, running in the visitor's browser (the default)
    GPU = "gpu"  # the in-browser language model
    NETWORK = "network"  # a remote API
    MOCK = "mock"  # the @demo.mock stand-in for the language model


class Tone(str, Enum):
    """
    Colors for elements with ``data-bind-data-tone`` (``wd-alert`` boxes, ``wd-msg-line`` status lines),
    matching the template's CSS: ``return {"status": "Done!", "status_tone": Tone.SUCCESS}``
    """

    NEUTRAL = ""  # the default look
    SUCCESS = "success"  # green
    WARNING = "warning"  # amber / gold
    ERROR = "error"  # red


# ===========================================================================
# LLM request handed to mocks
# ===========================================================================


@dataclass
class LLMRequest:
    """
    What the agent asked the LLM for (given to ``@demo.mock`` functions)

    :ivar messages: chat messages (``{"role": ..., "content": ...}``)
    :ivar schema: JSON schema the reply must satisfy (``None`` for free text)
    :ivar output_kinds: for union output types, the member names (e.g. ``["ProblemConfig", "ConfigFail"]``)
    """

    messages: list[dict[str, str]]
    schema: dict[str, Any] | None = None
    output_kinds: list[str] = field(default_factory=list)

    @property
    def prompt(self) -> str:
        """The most recent user message"""
        for m in reversed(self.messages):
            if m["role"] == "user":
                return m["content"]
        return ""

    @property
    def system(self) -> str:
        """All system messages, joined"""
        return "\n\n".join(m["content"] for m in self.messages if m["role"] == "system")


# ---------------------------------------------------------------------------
# Union outputs: Pydantic AI asks for {"result": {"kind": <name>, "data": {...}}}.
# Small models do much better with a flat "one of these objects" schema (it also
# matches how prompts usually show examples), so the model sees the flat form and
# replies are wrapped back before Pydantic AI validates them.
# ---------------------------------------------------------------------------


def _union_branches(schema: dict[str, Any] | None) -> list[tuple[str, dict[str, Any]]]:
    """(kind, data schema) for each member of a Pydantic AI union output schema; [] if not a union"""
    try:
        branches = []
        for b in schema["properties"]["result"]["anyOf"]:  # type: ignore[index]
            data = dict(b["properties"]["data"])
            for key in ("title", "description"):
                if key in b:
                    data.setdefault(key, b[key])
            branches.append((b["properties"]["kind"]["const"], data))
        return branches
    except (KeyError, TypeError):
        return []


def _rewrap_union(text: str, branches: list[tuple[str, dict[str, Any]]]) -> str:
    """Wraps a flat reply as {"result": {"kind": ..., "data": ...}}, picking the best-matching member"""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return text  # let Pydantic AI report it (and retry)
    if not isinstance(value, dict):
        return text
    if isinstance(value.get("result"), dict) and "kind" in value["result"]:
        return text  # already wrapped

    keys = set(value)
    best: tuple[int, str] | None = None
    for kind, s in branches:
        props, required = set(s.get("properties", {})), set(s.get("required", []))
        if not required <= keys:
            continue
        score = len(keys & props) - len(keys - props)
        if best is None or score > best[0]:
            best = (score, kind)
    kind = best[1] if best else branches[0][0]  # no full match: validation will explain what's missing
    return json.dumps({"result": {"kind": kind, "data": value}})


def _encode_mock_reply(value: Any, schema: dict[str, Any] | None, kinds: list[str]) -> str:
    """
    Turns whatever a mock returned into the text an LLM would have produced
    (handling Pydantic AI's union / scalar wrappers so mocks can return plain objects)
    """

    if isinstance(value, Enum):
        value = value.value
    if schema is None:  # free-text output
        return value if isinstance(value, str) else json.dumps(_jsonable(value))

    props = schema.get("properties", {})
    wraps_scalar = set(props) == {"response"}  # str / int / enum outputs arrive as {"response": ...}
    if isinstance(value, str) and not wraps_scalar:
        return value  # the mock wrote the JSON itself

    if kinds and not (isinstance(value, dict) and "result" in value):
        kind = type(value).__name__
        if kind not in kinds:
            raise TypeError(f"Mock returned {kind}, but the agent expects one of {kinds}")
        return json.dumps({"result": {"kind": kind, "data": _jsonable(value)}})

    if wraps_scalar and not (isinstance(value, dict) and "response" in value):
        return json.dumps({"response": _jsonable(value)})

    return json.dumps(_jsonable(value))


# ===========================================================================
# Pydantic AI model backed by the page
# ===========================================================================


def _build_model(owner: Demo) -> Any:
    """Creates a Pydantic AI FunctionModel whose function calls the page's LLM"""

    from pydantic_ai._json_schema import InlineDefsJsonSchemaTransformer
    from pydantic_ai.profiles import DEFAULT_PROMPTED_OUTPUT_TEMPLATE
    from pydantic_ai.messages import (
        ModelMessage,
        ModelRequest,
        ModelResponse,
        RetryPromptPart,
        SystemPromptPart,
        TextPart,
        ToolCallPart,
        ToolReturnPart,
        UserPromptPart,
    )
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    text_kind = "__text__"

    def user_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        return "\n".join(c if isinstance(c, str) else f"[{type(c).__name__} not supported]" for c in content)

    def to_chat(messages: list[ModelMessage], instructions: str | None) -> list[dict[str, str]]:
        system: list[str] = []
        chat: list[dict[str, str]] = []
        for message in messages:
            if isinstance(message, ModelRequest):
                for part in message.parts:
                    if isinstance(part, SystemPromptPart):
                        system.append(part.content)
                    elif isinstance(part, UserPromptPart):
                        chat.append({"role": "user", "content": user_text(part.content)})
                    elif isinstance(part, ToolReturnPart):
                        chat.append(
                            {"role": "user", "content": f"Result of tool `{part.tool_name}`: {part.model_response_str()}"}
                        )
                    elif isinstance(part, RetryPromptPart):
                        chat.append({"role": "user", "content": part.model_response()})
            elif isinstance(message, ModelResponse):
                for part in message.parts:
                    if isinstance(part, TextPart):
                        chat.append({"role": "assistant", "content": part.content})
                    elif isinstance(part, ToolCallPart):
                        call = {"tool": part.tool_name, "arguments": part.args_as_dict()}
                        chat.append({"role": "assistant", "content": json.dumps(call)})
        if instructions:
            system.append(instructions)
        if system:
            chat.insert(0, {"role": "system", "content": "\n\n".join(system)})
        return chat

    def add_system(chat: list[dict[str, str]], text: str) -> None:
        if chat and chat[0]["role"] == "system":
            chat[0] = {"role": "system", "content": f"{chat[0]['content']}\n\n{text}"}
        else:
            chat.insert(0, {"role": "system", "content": text})

    def tool_schema(info: AgentInfo) -> tuple[dict[str, Any], str]:
        """Expresses 'call one of these tools (or answer in text)' as one JSON schema"""
        tools = [*info.function_tools, *info.output_tools]
        branches: list[dict[str, Any]] = [
            {
                "type": "object",
                "properties": {"tool": {"const": t.name}, "arguments": t.parameters_json_schema},
                "required": ["tool", "arguments"],
            }
            for t in tools
        ]
        lines = [f"- {t.name}: {t.description or '(no description)'}" for t in tools]
        if info.allow_text_output:
            branches.append(
                {
                    "type": "object",
                    "properties": {"tool": {"const": text_kind}, "text": {"type": "string"}},
                    "required": ["tool", "text"],
                }
            )
            lines.append(f'- {text_kind}: reply to the user in plain text (put it in "text")')
        guide = (
            "Respond with a JSON object choosing exactly one tool, "
            '{"tool": <name>, "arguments": {...}}. Tools:\n' + "\n".join(lines)
        )
        return {"anyOf": branches}, guide

    async def request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        params = info.model_request_parameters
        chat = to_chat(messages, info.instructions)
        settings = info.model_settings or {}

        use_tools = bool(info.function_tools) or params.output_mode == "tool"
        schema: dict[str, Any] | None = None
        branches: list[tuple[str, dict[str, Any]]] = []
        if use_tools:
            schema, guide = tool_schema(info)
            add_system(chat, guide)
        elif params.output_object is not None and params.output_mode == "prompted":
            # Pydantic AI has already put its own schema instructions in the prompt
            schema = params.output_object.json_schema
        elif params.output_object is not None and params.output_mode in ("native", "auto"):
            schema = params.output_object.json_schema
            branches = _union_branches(schema)
            if branches:
                schema = {"anyOf": [s for _, s in branches]}
            # the schema is enforced while decoding (WebLLM) or by the API, but models also do
            # better when they can read it; this is the compact schema, not Pydantic AI's wrapper
            add_system(chat, DEFAULT_PROMPTED_OUTPUT_TEMPLATE.replace("{schema}", json.dumps(schema)).strip())

        text, meta = await owner._llm_complete(
            chat,
            schema,
            name=(params.output_object.name if params.output_object else None),
            temperature=settings.get("temperature"),
            max_tokens=settings.get("max_tokens"),
            kinds=[k for k, _ in branches],
        )
        if branches:
            text = _rewrap_union(text, branches)

        parts: list[Any]
        if use_tools:
            try:
                choice = json.loads(text)
            except json.JSONDecodeError:
                choice = {"tool": text_kind, "text": text}
            if choice.get("tool") == text_kind:
                parts = [TextPart(content=str(choice.get("text", "")))]
            else:
                owner._tool_calls += 1
                parts = [
                    ToolCallPart(
                        tool_name=str(choice.get("tool")),
                        args=choice.get("arguments") or {},
                        tool_call_id=f"webdemo_{owner._tool_calls}",
                    )
                ]
        else:
            parts = [TextPart(content=text)]

        usage = meta.get("usage") or {}
        return ModelResponse(
            parts=parts,
            model_name=meta.get("model") or "webdemo",
            # token counts from WebLLM / the API, so Pydantic AI's result.usage() is accurate
            usage=RequestUsage(
                input_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
            ),
        )

    profile = {
        "supports_tools": True,
        "supports_json_schema_output": True,
        "supports_json_object_output": True,
        "default_structured_output_mode": "native",
        # request() adds its own (compact) schema instructions; Pydantic AI's include the union
        # wrapper, which small models get badly confused by
        "native_output_requires_schema_in_instructions": False,
        # $ref/$defs are a common stumbling block for grammar engines and small models
        "json_schema_transformer": InlineDefsJsonSchemaTransformer,
    }

    return FunctionModel(request, model_name="webdemo", profile=profile)  # type: ignore[arg-type]


# ===========================================================================
# The demo object
# ===========================================================================


class _ForwardToPage(logging.Handler):
    """
    Sends log records to the page, with a threshold per logger name: the most specific
    configured prefix wins (``{"": "WARNING", "app": "INFO"}`` shows app's INFO, others' WARNING+).
    Filtering here (rather than with logger levels) survives libraries that reset their own levels.
    """

    def __init__(self, levels: dict[str, int]) -> None:
        super().__init__()
        self.levels = levels

    def threshold(self, name: str) -> int:
        best, best_len = self.levels.get("", logging.WARNING), -1
        for prefix, level in self.levels.items():
            if prefix and (name == prefix or name.startswith(prefix + ".")) and len(prefix) > best_len:
                best, best_len = level, len(prefix)
        return best

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= self.threshold(record.name)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            _post({"type": "log", "level": record.levelname, "name": record.name, "text": self.format(record)})
        except Exception:  # pylint: disable=broad-exception-caught
            pass


class Demo:
    """The bridge between your Python code and the page (use the ``demo`` instance)"""

    def __init__(self) -> None:
        self._actions: dict[str, Callable[..., Any]] = {}
        self._mock: Callable[[LLMRequest], Any] | None = None
        self._model: Any = None
        self._tool_calls = 0
        self._llm_calls = 0
        self.config: dict[str, Any] = {}

    # --- registration -----------------------------------------------------

    def action(self, fn: Callable[..., Any] | None = None, *, name: str | None = None) -> Any:
        """
        Exposes a function to the page as an action (use as ``@demo.action`` or ``@demo.action(name="...")``)

        * Arguments come from the triggering form/element; extra fields the function doesn't accept are ignored.
        * Return a dict to update UI state (same as ``demo.update(**result)``); any other non-None value is
          stored under the action's name.
        * ``async def`` actions work in every browser. Plain ``def`` actions also work, and may even call
          ``agent.run_sync(...)`` in browsers with JSPI (Chrome/Edge, recent Firefox/Safari).
        """

        def register(f: Callable[..., Any]) -> Callable[..., Any]:
            self._actions[name or f.__name__] = f
            return f

        return register(fn) if fn is not None else register

    def mock(self, fn: Callable[[LLMRequest], Any]) -> Callable[[LLMRequest], Any]:
        """
        Registers a stand-in for the LLM: ``fn(request: LLMRequest)`` returns a string, a dict, or an instance
        of the expected output type (Pydantic model/dataclass). Used when the page's LLM backend is "mock".
        """

        self._mock = fn
        return fn

    # --- talking to the page ---------------------------------------------

    def update(self, **state: Any) -> None:
        """Pushes state to the page (``demo.update(answer=42)`` re-renders ``data-text="answer"``)"""
        _post({"type": "update", "patch": _jsonable(state)})

    def log(self, *parts: Any) -> None:
        """Appends a line to the page's ``data-log`` elements (and the browser console)"""
        _post({"type": "log", "level": "INFO", "name": "demo", "text": " ".join(str(p) for p in parts)})

    def note(self, text: str, ms: float | None = None, where: Where | str = Where.CPU) -> None:
        """
        Adds a row to the page's ``data-ledger`` ("what ran where"), e.g.
        ``demo.note("Searched 91 states", ms=35)`` or ``demo.note("…", where=Where.GPU)``.
        ``where`` defaults to ``Where.CPU``, since your Python runs on the visitor's CPU.
        """
        try:
            where = Where(where)
        except ValueError:
            options = ", ".join(f"Where.{w.name}" for w in Where)
            raise ValueError(f"demo.note(where={where!r}) isn't a known place; use one of {options}") from None
        _post({"type": "note", "text": text, "ms": ms, "where": where.value})

    @property
    def cancelled(self) -> bool:
        """True once the visitor asked the running action to stop (a ``data-cancel="<action>"`` button)"""
        name = _current_action.get()
        return bool(name and _webdemo_js.cancelled(name))

    async def checkpoint(self) -> bool:
        """
        Yields to the browser (so progress updates show and a cancel can arrive), then reports
        ``demo.cancelled``. Call it every so often in long async actions::

            while searching:
                planner.run(max_steps=500)
                demo.update(progress=planner.states_explored)
                if await demo.checkpoint():
                    return {"status": "Stopped"}
        """
        await asyncio.sleep(0.001)  # a real timer turn, so the worker can receive messages
        return self.cancelled

    @property
    def params(self) -> dict[str, Any]:
        """The demo's own settings: the ``params`` object in demo.config.js (the template never reads it)"""
        return self.config.get("params") or {}

    @property
    def model(self) -> Any:
        """A Pydantic AI ``Model`` that talks to whichever LLM the page is using"""
        if self._model is None:
            self._model = _build_model(self)
        return self._model

    # --- internals (called by the template) --------------------------------

    async def _llm_complete(
        self,
        chat: list[dict[str, str]],
        schema: dict[str, Any] | None,
        *,
        name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        kinds: list[str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        self._llm_calls += 1
        call_id = self._llm_calls
        request = {
            "messages": chat,
            "schema": schema,
            "schemaName": name,
            "temperature": temperature,
            "maxTokens": max_tokens,
        }
        _post({"type": "llm-log", "entry": {"id": call_id, "status": "pending", **request}})
        started = time.perf_counter()

        try:
            reply = json.loads(await _webdemo_js.llm(json.dumps(request)))

            if reply.get("useMock"):
                if self._mock is None:
                    raise RuntimeError(
                        "The LLM backend is 'mock', but no mock is registered. "
                        "Add a function decorated with @demo.mock to your demo code."
                    )
                value = self._mock(LLMRequest(chat, schema, kinds or []))
                if inspect.isawaitable(value):
                    value = await value
                reply = {"text": _encode_mock_reply(value, schema, kinds or []), "model": "mock", "backend": "mock"}
        except BaseException as e:
            _post(
                {
                    "type": "llm-log",
                    "entry": {"id": call_id, "status": "error", "error": str(e), "ms": _ms(started)},
                }
            )
            raise

        _post(
            {
                "type": "llm-log",
                "entry": {
                    "id": call_id,
                    "status": "done",
                    "response": reply["text"],
                    "model": reply.get("model"),
                    "backend": reply.get("backend"),
                    "host": reply.get("host"),
                    "usage": reply.get("usage"),
                    "sent": reply.get("sent"),
                    "received": reply.get("received"),
                    "ms": _ms(started),
                },
            }
        )
        return reply["text"], reply

    def _setup(self, config_json: str) -> None:
        self.config = json.loads(config_json)
        setting = (self.config.get("python") or {}).get("logLevel")
        if not setting:
            return
        if isinstance(setting, str):
            setting = {"": setting}
        known = logging.getLevelNamesMapping()
        levels: dict[str, int] = {}
        for name, lvl in setting.items():
            if str(lvl).upper() not in known:
                _post({
                    "type": "log", "level": "WARNING", "name": "webdemo",
                    "text": f"webdemo: ignoring unknown log level {lvl!r} for logger {name or '(root)'!r} "
                    "(use DEBUG, INFO, WARNING or ERROR)",
                })
                continue
            levels[name] = known[str(lvl).upper()]
        if not levels:
            return

        handler = _ForwardToPage(levels)
        handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
        root = logging.getLogger()
        root.addHandler(handler)
        # let everything the handler might want through; the handler applies the per-logger thresholds
        root.setLevel(min(levels.values()))

    def _describe(self) -> str:
        return json.dumps(
            [{"name": n, "async": inspect.iscoroutinefunction(f)} for n, f in self._actions.items()]
        )

    def _prepare(self, name: str, args_json: str) -> tuple[Callable[..., Any], dict[str, Any]]:
        if name not in self._actions:
            raise KeyError(f"No action named {name!r} (registered: {', '.join(self._actions) or 'none'})")
        fn = self._actions[name]
        args = json.loads(args_json)
        params = inspect.signature(fn).parameters
        if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
            args = {k: v for k, v in args.items() if k in params}
        return fn, args

    def _finish(self, name: str, result: Any) -> str:
        if result is None:
            patch = None
        elif isinstance(result, dict):
            patch = result
        else:
            patch = {name: result}
        return json.dumps({"ok": True, "patch": _jsonable(patch) if patch else None}, default=str)

    @staticmethod
    def _failure(e: BaseException) -> str:
        tb = traceback.format_exc()
        hint = None
        if "run_until_complete" in tb or "run_sync" in tb:
            hint = (
                "This action calls a synchronous LLM API (e.g. run_sync, or cognition's ModelPopulator), which needs JSPI support in the browser. "
                "Make the action `async def` and use `await agent.run(...)` (or cognition's Async* helpers) to support every browser."
            )
        return json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": tb, "hint": hint})

    async def _call_async(self, name: str, args_json: str) -> str:
        _current_action.set(name)
        try:
            fn, args = self._prepare(name, args_json)
            return self._finish(name, await fn(**args))
        except Exception as e:  # pylint: disable=broad-exception-caught
            return self._failure(e)

    def _call_sync(self, name: str, args_json: str) -> str:
        token = _current_action.set(name)
        try:
            fn, args = self._prepare(name, args_json)
            return self._finish(name, fn(**args))
        except Exception as e:  # pylint: disable=broad-exception-caught
            return self._failure(e)
        finally:
            _current_action.reset(token)


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


demo = Demo()
"""The single bridge between your demo code and the page"""
