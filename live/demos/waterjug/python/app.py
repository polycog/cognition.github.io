"""
Water jugs: language at the edges, deterministic planning in the browser.

  read_puzzle  puzzle text -> JugProblem fields   (the LLM via cognition's AsyncEnumClassifier, then
                                                   AsyncModelPopulator; you can edit the result)
  check        the fields -> live contract preview (validation only, as you type)
  plan         the fields -> shortest plan         (cognition's SearchPlanner, in this tab)

index.html binds to the state keys these actions return; ui.js draws the jugs.
"""

import json
import logging
import re

from pydantic import ValidationError

from jugllm import looks_like_puzzle, mock_llm, parse_language
from jugs import MAX_JUGS, JugProblem, impossible_reason, plan as search
from webdemo import Tone, demo

_logger = logging.getLogger(__name__)

MAX_PLANNER_STEPS: int = int(demo.params.get("maxPlannerSteps", 250_000))

demo.mock(mock_llm)

# the last planned problem, to notice when the contract changes
_planned: dict = {}


# ===========================================================================
# Actions
# ===========================================================================


@demo.action
def example(text: str) -> dict:
    """Puts an example puzzle in the description box"""
    return {"description": text, "read_msg": "", "read_tone": Tone.NEUTRAL}


@demo.action
async def read_puzzle(description: str) -> dict:
    """Asks the LLM to fill in the contract from the description"""

    if not description.strip():
        return {"read_msg": "Type a puzzle first, or pick an example.", "read_tone": Tone.ERROR}

    demo.update(read_msg="Checking that this is a water-jug puzzle…", read_tone=Tone.NEUTRAL)
    if not await looks_like_puzzle(demo.model, description):
        _logger.info("Not a puzzle: %r", description[:80])
        return {
            "read_msg": "That doesn't look like a water-jug puzzle, so the contract is unchanged.",
            "read_tone": Tone.WARNING,
        }

    demo.update(read_msg="Reading the puzzle…")
    try:
        problem = await parse_language(demo.model, description)
    except Exception as e:  # pylint: disable=broad-exception-caught
        _logger.warning("Couldn't read the puzzle %r: %s", description[:80], e)
        return {"read_msg": f"Couldn't read that as a water-jug puzzle ({_short_error(e)}).", "read_tone": Tone.ERROR}

    _logger.info("Read the puzzle into %s", problem.model_dump())
    demo.note("Checked the model's output against the JugProblem contract.")
    fields = {
        "caps": ", ".join(str(c) for c in problem.capacities),
        "target": problem.target,
        "target_jug": "" if problem.target_jug is None else str(problem.target_jug),
    }
    return {
        **fields,
        **_check(**fields),
        "read_msg": "Contract filled in. Check it, then plan.",
        "read_tone": Tone.SUCCESS,
    }


@demo.action
def check(caps: str = "", target: int | None = None, target_jug: str = "") -> dict:
    """Validates the fields as they're edited (no planning)"""
    return _check(caps, target, target_jug)


@demo.action
async def plan(caps: str = "", target: int | None = None, target_jug: str = "") -> dict:
    """Plans from the fields, whatever filled them in"""

    problem, error = _problem(caps, target, target_jug)
    if problem is None:
        return {"plan_msg": f"The contract is invalid: {error}.", "plan_tone": Tone.ERROR}

    demo.update(plan_msg="", search_stat="Searching…", plan_frames=None)
    _logger.info("Planning %s (budget %s planner steps)", problem.model_dump(), f"{MAX_PLANNER_STEPS:,}")

    async def progress(explored: int) -> bool:
        demo.update(search_stat=f"Searching: {explored:,} states explored so far")
        return await demo.checkpoint()

    result = await search(problem, max_steps=MAX_PLANNER_STEPS, checkpoint=progress)
    space = f"{result['states_bound']:,} possible states"
    _planned.clear()

    if not result["found"]:
        why = "Search stopped." if result.get("cancelled") else result["reason"]
        if result.get("cancelled"):
            _logger.info("Search stopped by the visitor after %s states (%s ms)", f"{result['steps']:,}", result["ms"])
        else:
            _logger.info("No plan after %s states (%s ms): %s", f"{result['steps']:,}", result["ms"], result["reason"])
        demo.note(f"Search explored {result['steps']:,} of up to {space} without finding a plan. {why}", result["ms"])
        return {"search_stat": why, "plan_frames": None, "plan_problem": problem}

    n = len(result["moves"])
    _planned.update(problem=problem)
    _logger.info(
        "Found a %d-move plan after %s states (%s ms): %s",
        n, f"{result['steps']:,}", result["ms"], " → ".join(m["label"] for m in result["moves"]) or "(no moves)",
    )
    demo.note(f"Breadth-first search explored {result['steps']:,} of up to {space} and found a {n}-move plan.", result["ms"])

    frames = [{"label": "Start: every jug empty", "volumes": result["states"][0]}]
    for move, volumes in zip(result["moves"], result["states"][1:]):
        frames.append({**move, "volumes": volumes})

    return {
        "plan_problem": problem,
        "plan_frames": frames,
        "search_stat": (
            "Already solved: the start state meets the target." if n == 0
            else f"{n} {'move' if n == 1 else 'moves'}, the shortest possible, found in {result['ms']:,} ms"
        ),
    }


# ===========================================================================
# Helpers
# ===========================================================================


def _problem(caps: str, target: int | None, target_jug: str) -> tuple[JugProblem | None, str]:
    """Builds the contract from the form fields: (problem, "") or (None, why not)"""

    try:
        return JugProblem.model_validate({"capacities": caps, "target": target, "target_jug": target_jug}), ""
    except ValidationError as e:
        return None, "; ".join(_readable(err) for err in e.errors())


def _readable(err: dict) -> str:
    """One Pydantic error, in words that fit the form"""

    loc, kind, ctx = err["loc"], err["type"], err.get("ctx", {})
    if loc == ("capacities",):
        if kind == "too_short":
            return "list at least one jug capacity"
        if kind == "too_long":
            return f"at most {ctx.get('max_length', MAX_JUGS)} jugs"
    if len(loc) == 2 and loc[0] == "capacities":
        jug = f"jug {loc[1] + 1}"
        if kind.startswith("int_"):
            return f"{jug} must be a whole number"
        if kind == "greater_than_equal":
            return f"{jug} must hold at least {ctx['ge']}"
        if kind == "less_than_equal":
            return f"{jug} can hold at most {ctx['le']}"
    if loc == ("target",):
        if kind in ("missing", "int_type") or err.get("input") is None:
            return "enter a target amount"
        if kind == "greater_than_equal":
            return f"the target must be at least {ctx['ge']}"
        if kind == "less_than_equal":
            return f"the target can be at most {ctx['le']}"
    msg = err["msg"].removeprefix("Value error, ")
    return f"{loc[-1]}: {msg}" if loc else msg  # anything else, in Pydantic's own words


def _check(caps: str, target: int | None, target_jug: str) -> dict:
    problem, error = _problem(caps, target, target_jug)
    sizes = [int(p) for p in re.split(r"[,\s]+", caps or "") if p.isdigit()][:MAX_JUGS]
    options = [{"value": "", "label": "Any jug"}] + [
        {"value": str(i), "label": f"Jug {i + 1} ({c})"} for i, c in enumerate(sizes)
    ]
    out = {
        "jug_options": options,
        "contract_json": _pretty(problem.model_dump()) if problem else "",
        "contract_error": error,
        # a well-formed but impossible puzzle: say so early, but let the planner have the final word
        "contract_hint": f"Heads-up: {why}" if problem and (why := impossible_reason(problem)) else "",
        "plan_disabled": problem is None,
        # the stage previews the jugs you're describing (until a plan for them exists)
        "stage": problem.model_dump() if problem else ({"capacities": sizes, "target": 0, "target_jug": None} if sizes else None),
    }
    if _planned and problem != _planned.get("problem"):
        # the contract changed since the last plan: that plan no longer applies
        _planned.clear()
        out |= {"plan_frames": None, "search_stat": ""}
    return out


def _pretty(data: dict) -> str:
    """JSON with one field per line (lists stay on one line)"""
    return "{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in data.items()) + "\n}"


def _short_error(e: Exception) -> str:
    text = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    return text[:160]


# initial state: the default contract in index.html
demo.update(**_check("3, 5", 4, ""))
