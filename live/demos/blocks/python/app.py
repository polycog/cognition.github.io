"""
Blocks World: language at the edges, deterministic planning in the browser.

  read_puzzle  start and goal text -> contract fields   (the LLM via cognition's AsyncEnumClassifier,
                                                          then AsyncModelPopulator, writing either the
                                                          stacks or "X is on Y" facts that code turns
                                                          into stacks; you can edit the result)
  check        the fields -> live contract preview      (validation only, as you type)
  plan         the fields -> shortest plan              (cognition's SearchPlanner, BFS or A*, in this tab)

index.html binds to the state keys these actions return; ui.js draws the blocks.
"""

import json
import logging
import re
import time

from pydantic import ValidationError

from blocks import MAX_BLOCKS, MAX_STACKS, BlocksProblem, Search, impossible_reason, states_bound
from blocks import plan as search_plan
from blocksllm import Reading, ReadingError, greedy, looks_like_blocks, mock_llm, read_arrangement
from webdemo import Tone, demo

_logger = logging.getLogger(__name__)

demo.mock(mock_llm)
MODEL = greedy(demo.model)  # the page's LLM at temperature 0, so a description always reads the same way

SEARCH_NAMES = {Search.BFS: "Breadth-first", Search.ASTAR: "A*"}

# the problem the last plans were made for, and each search's result for it (for the comparison)
_planned: dict = {}


# ===========================================================================
# Actions
# ===========================================================================


@demo.action
def example(start: str, goal: str) -> dict:
    """Puts an example puzzle in the two description boxes"""
    return {"start_text": start, "goal_text": goal, "read_msg": "", "read_tone": Tone.NEUTRAL}


@demo.action
async def read_puzzle(start_text: str = "", goal_text: str = "", reading: str = Reading.RELATIONS) -> dict:
    """Asks the LLM to read each description, then fills in the contract"""

    how = Reading(reading)
    texts = {"start": start_text.strip(), "goal": goal_text.strip()}
    if missing := [k for k, t in texts.items() if not t]:
        return {"read_msg": f"Describe the {' and the '.join(missing)} first, or pick an example.", "read_tone": Tone.ERROR}

    for which, text in texts.items():
        demo.update(read_msg=f"Checking that the {which} describes blocks…", read_tone=Tone.NEUTRAL)
        if not await looks_like_blocks(MODEL, text):
            _logger.info("The %s isn't about blocks: %r", which, text[:80])
            return {
                "read_msg": f"The {which} doesn't look like an arrangement of blocks, so the contract is unchanged.",
                "read_tone": Tone.WARNING,
            }

    found: dict[str, list[list[str]]] = {}
    warnings: list[str] = []
    for which, text in texts.items():
        demo.update(read_msg=f"Reading the {which}…")
        try:
            found[which], problem = await read_arrangement(MODEL, text, how)
        except ReadingError as e:
            # the model's facts were well formed, but code found they can't all be true
            _logger.info("The %s's facts don't fit together: %s", which, e)
            demo.note(f"Checked the {which}'s facts in code: {e}.")
            return {"read_msg": f"The model's reading of the {which} can't be right: {e}.", "read_tone": Tone.ERROR}
        except Exception as e:  # pylint: disable=broad-exception-caught
            _logger.warning("Couldn't read the %s %r: %s", which, text[:80], e)
            return {"read_msg": f"Couldn't read the {which} ({_short_error(e)}).", "read_tone": Tone.ERROR}
        if problem:
            warnings.append(f"the {which} reading {problem}")
            demo.note(f"Checked the {which} reading against the letters in the text: it {problem}.")
        _logger.info("Read the %s (%s) into %s", which, how.value, found[which])
        if how is Reading.RELATIONS:
            demo.note(f"Built the {which}'s stacks from the model's facts, in code.")

    demo.note("Checked the readings against the BlocksProblem contract.")
    stacks = max(len(found["start"]), len(found["goal"]), 1)
    fields = {"stacks": stacks, "start_lines": _lines(found["start"], stacks), "goal_lines": _lines(found["goal"], stacks)}
    return {
        **fields,
        **_check(**fields),
        "read_msg": (
            f"Contract filled in, but {' and '.join(warnings)}: fix it below." if warnings
            else "Contract filled in. Check it, then plan."
        ),
        "read_tone": Tone.WARNING if warnings else Tone.SUCCESS,
    }


@demo.action
def check(stacks: int | None = None, start_lines: str = "", goal_lines: str = "") -> dict:
    """Validates the fields as they're edited (no planning)"""
    return _check(stacks, start_lines, goal_lines)


@demo.action
async def plan(stacks: int | None = None, start_lines: str = "", goal_lines: str = "", search: str = Search.ASTAR) -> dict:
    """Plans from the fields, whatever filled them in"""

    how = Search(search)
    problem, error = _problem(stacks, start_lines, goal_lines)
    if problem is None:
        return {"plan_msg": f"The contract is invalid: {error}.", "plan_tone": Tone.ERROR}

    name = SEARCH_NAMES[how]
    demo.update(plan_msg="", search_stat=f"{name} search…", plan_frames=None)
    _logger.info("Planning %s with %s", problem.model_dump(), name)

    shown = [0.0]

    async def progress(explored: int) -> bool:
        if (now := time.perf_counter()) - shown[0] > 0.25:  # a few updates a second keep the page responsive
            shown[0] = now
            demo.update(search_stat=f"{name} search: {explored:,} arrangements explored so far")
        return await demo.checkpoint()

    result = await search_plan(problem, search=how, checkpoint=progress)
    space = f"{result['states_bound']:,} possible arrangements"
    if _planned.get("problem") != problem:
        _planned.clear()
        _planned["problem"] = problem

    if not result["found"]:
        why = "Search stopped." if result.get("cancelled") else result["reason"]
        _logger.info("No plan after %s arrangements (%s ms): %s", f"{result['steps']:,}", result["ms"], why)
        if result["steps"]:
            demo.note(f"{name} search explored {result['steps']:,} of {space} without finding a plan. {why}", result["ms"])
        else:
            demo.note(f"Ruled the goal out without searching: {why}")
        return {"search_stat": why, "plan_frames": None, "plan_problem": problem, **_comparison()}

    n = len(result["moves"])
    _planned[how] = result
    _logger.info(
        "Found a %d-move plan with %s after %s arrangements (%s ms): %s",
        n, name, f"{result['steps']:,}", result["ms"], " → ".join(m["label"] for m in result["moves"]) or "(no moves)",
    )
    demo.note(f"{name} search explored {result['steps']:,} of {space} and found a {n}-move plan.", result["ms"])

    frames = [{"label": "Start", "stacks": result["states"][0]}]
    for move, state in zip(result["moves"], result["states"][1:]):
        frames.append({**move, "stacks": state})

    return {
        "plan_problem": problem,
        "plan_frames": frames,
        "search_stat": (
            "Already solved: the start is the goal." if n == 0
            else f"{n} {'move' if n == 1 else 'moves'}, the fewest possible, found by {name} in {result['ms']:,} ms"
        ),
        **_comparison(),
    }


# ===========================================================================
# Helpers
# ===========================================================================


def _lines(stacks: list[list[str]], count: int) -> str:
    """Stacks as the contract's text: one line per stack, "1: A B C" (bottom to top)"""
    padded = [*stacks, *([] for _ in range(count - len(stacks)))]
    return "\n".join(f"{i}: {' '.join(s)}".rstrip() for i, s in enumerate(padded, 1))


def _parse_lines(text: str) -> list[str]:
    """The contract's text, one string of letters per stack (a leading "1:" is just a label)"""
    return [re.sub(r"^\s*\d+\s*[:.)]?", "", line) for line in (text or "").splitlines()]


def _problem(stacks: int | None, start_lines: str, goal_lines: str) -> tuple[BlocksProblem | None, str]:
    """Builds the contract from the form fields: (problem, "") or (None, why not)"""

    if stacks is None or not 1 <= stacks <= MAX_STACKS:
        return None, f"choose between 1 and {MAX_STACKS} stacks"
    arrangement = {}
    for which, text in (("start", start_lines), ("goal", goal_lines)):
        rows = _parse_lines(text)
        if extra := [i + 1 for i, r in enumerate(rows[stacks:], stacks) if r.strip()]:
            return None, f"the {which} has blocks on stack {extra[0]}, but there are only {stacks} stacks"
        arrangement[which] = (rows + [""] * stacks)[:stacks]
    try:
        return BlocksProblem.model_validate(arrangement), ""
    except ValidationError as e:
        return None, "; ".join(_readable(err) for err in e.errors())


def _readable(err: dict) -> str:
    """One Pydantic error, in words that fit the form"""

    loc, kind, ctx = err["loc"], err["type"], err.get("ctx", {})
    if len(loc) >= 2 and loc[0] in ("start", "goal"):
        where = f"stack {loc[1] + 1} of the {loc[0]}"
        if kind == "too_long":
            return f"{where} holds more than {MAX_BLOCKS} blocks"
        if kind == "string_pattern_mismatch":
            return f"{where}: blocks are single letters"
    msg = err["msg"].removeprefix("Value error, ")
    return f"{loc[-1]}: {msg}" if loc else msg  # anything else, in Pydantic's own words


def _check(stacks: int | None, start_lines: str, goal_lines: str) -> dict:
    problem, error = _problem(stacks, start_lines, goal_lines)
    out = {
        "contract_json": _pretty(problem.model_dump()) if problem else "",
        "contract_error": error,
        # a well-formed goal that can't be reached: say so early, but let the planner have the final word
        "contract_hint": f"Heads-up: {why}" if problem and (why := impossible_reason(problem)) else "",
        "contract_size": (
            f"{_count(len(problem.blocks), 'block')} in {_count(len(problem.start), 'stack')}: "
            f"{_count(states_bound(problem), 'possible arrangement')}"
            if problem else ""
        ),
        "plan_disabled": problem is None,
        # the stage previews the arrangement being described (until a plan for it exists)
        "stage": problem.model_dump() if problem else None,
    }
    if _planned and problem != _planned.get("problem"):
        # the contract changed since the last plan: that plan (and the comparison) no longer apply
        _planned.clear()
        out |= {"plan_frames": None, "search_stat": "", **_comparison()}
    return out


def _comparison() -> dict:
    """Each search's result for the current problem, side by side, once both have run"""
    done = [(s, _planned[s]) for s in Search if s in _planned]
    if len(done) < 2:
        return {"compare": None}
    return {"compare": {
        "columns": ["Search", "Arrangements explored", "Time", "Moves"],
        "rows": [[SEARCH_NAMES[s], f"{r['steps']:,}", f"{r['ms']:,} ms", len(r["moves"])] for s, r in done],
    }}


def _pretty(data: dict) -> str:
    """JSON with one stack per line"""
    return "{\n" + ",\n".join(
        f"  {json.dumps(k)}: [\n" + ",\n".join(f"    {json.dumps(s)}" for s in v) + "\n  ]" for k, v in data.items()
    ) + "\n}"


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def _short_error(e: Exception) -> str:
    text = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    return text[:160]


# initial state: the default contract in index.html (the Sussman anomaly)
demo.update(**_check(3, "1: A C\n2: B\n3:", "1: C B A\n2:\n3:"))
