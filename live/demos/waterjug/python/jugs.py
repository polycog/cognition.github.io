"""
Water jugs: the typed contract and the planner (no LLM, no browser specifics).

JugProblem is the only thing language produces. The moves (Fill, Empty, Pour) are
cognition static planner options, as in cognition's web-wj example; plan() searches with
SearchPlanner (breadth-first, so plans are shortest), in slices so the page can show
progress and stop the search.
"""

from __future__ import annotations

import math
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Annotated

from pydantic import BaseModel, Field, field_validator, model_validator

from cognition import Queue, SearchPlanner, SearchPlannerStaticOption, static_opts_succession

MAX_JUGS = 4
MAX_CAPACITY = 1000  # per jug; a guardrail on the model's output, not a search limit


# --- the typed contract (the only thing language produces) -----------------------


# The contract only checks that a description is well formed. Whether the puzzle can be
# solved is the planner's question (see impossible_reason): Pydantic AI feeds validation
# errors back to the language model as "try again", and a faithful reading of an
# impossible puzzle shouldn't be "corrected" into a different, solvable one.
#
# The docstring and field descriptions below are written into the language model's prompt
# (by cognition's ModelPopulator), so they're phrased for the model.


class JugProblem(BaseModel):
    """A water-jug puzzle: jugs of fixed capacity, an unlimited tap and drain, and a target amount"""

    capacities: list[Annotated[int, Field(ge=1, le=MAX_CAPACITY)]] = Field(
        min_length=1,
        max_length=MAX_JUGS,
        description="Capacity of each jug in whole units, in the order the user mentioned them",
    )
    target: int = Field(ge=1, le=MAX_CAPACITY, description="Exact amount that must end up in one jug")
    target_jug: int | None = Field(
        default=None,
        description="0-based index of the jug that must hold the target; null if any jug will do",
    )

    # The form sends strings ("3, 5" and "" for "any jug"); these accept them, and Pydantic does
    # the rest. "before" validators don't change the JSON schema, so the language model is
    # still asked for a plain list of integers.

    @field_validator("capacities", mode="before")
    @classmethod
    def _split_text(cls, v: object) -> object:
        return [p for p in re.split(r"[,\s]+", v) if p] if isinstance(v, str) else v

    @field_validator("target_jug", mode="before")
    @classmethod
    def _blank_means_any(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v

    @model_validator(mode="after")
    def _consistent(self) -> "JugProblem":
        if self.target_jug is not None and not 0 <= self.target_jug < len(self.capacities):
            raise ValueError("target_jug must point at one of the jugs")
        return self


def impossible_reason(problem: JugProblem) -> str | None:
    """Why no plan can exist (found without searching), or None if it might be solvable"""

    if problem.target_jug is not None:
        cap = problem.capacities[problem.target_jug]
        if problem.target > cap:
            return f"Jug {problem.target_jug + 1} only holds {cap}, so it can never hold {problem.target}."
    elif problem.target > max(problem.capacities):
        return f"No jug holds {problem.target} (the largest holds {max(problem.capacities)})."

    divisor = math.gcd(*problem.capacities)
    if problem.target % divisor:
        return f"Every reachable amount is a multiple of {divisor}, so {problem.target} is impossible."
    return None


# --- moves: each one is a cognition planner option -----------------------------------

type Volumes = tuple[int, ...]


class JugMove(SearchPlannerStaticOption[Volumes, "JugMove"], ABC):
    """
    A move on the jugs. It is its own planner action: the planner asks every move whether
    it's available in a state (is_available) and what state it leads to (then).
    """

    def __init__(self, caps: Volumes) -> None:
        super().__init__(self)
        self.caps = caps

    def name(self, i: int) -> str:
        return f"the {self.caps[i]}-unit jug"

    @abstractmethod
    def label(self) -> str:
        """How the move reads to a person"""

    @abstractmethod
    def describe(self) -> dict:
        """What the page needs to animate the move ({"kind", "src", "dst"?})"""


class Fill(JugMove):
    """Fill a jug to the brim from the tap"""

    def __init__(self, caps: Volumes, jug: int) -> None:
        super().__init__(caps)
        self.jug = jug

    def is_available(self, state: Volumes) -> bool:
        return state[self.jug] < self.caps[self.jug]

    def then(self, state: Volumes) -> tuple[Volumes, int]:
        s = list(state)
        s[self.jug] = self.caps[self.jug]
        return tuple(s), 1

    def label(self) -> str:
        return f"Fill {self.name(self.jug)}"

    def describe(self) -> dict:
        return {"kind": "fill", "src": self.jug}


class Empty(JugMove):
    """Pour a jug out down the drain"""

    def __init__(self, caps: Volumes, jug: int) -> None:
        super().__init__(caps)
        self.jug = jug

    def is_available(self, state: Volumes) -> bool:
        return state[self.jug] > 0

    def then(self, state: Volumes) -> tuple[Volumes, int]:
        s = list(state)
        s[self.jug] = 0
        return tuple(s), 1

    def label(self) -> str:
        return f"Empty {self.name(self.jug)}"

    def describe(self) -> dict:
        return {"kind": "empty", "src": self.jug}


class Pour(JugMove):
    """Pour one jug into another until the first is empty or the second is full"""

    def __init__(self, caps: Volumes, src: int, dst: int) -> None:
        super().__init__(caps)
        self.src = src
        self.dst = dst

    def is_available(self, state: Volumes) -> bool:
        return state[self.src] > 0 and state[self.dst] < self.caps[self.dst]

    def then(self, state: Volumes) -> tuple[Volumes, int]:
        s = list(state)
        amount = min(s[self.src], self.caps[self.dst] - s[self.dst])
        s[self.src] -= amount
        s[self.dst] += amount
        return tuple(s), 1

    def label(self) -> str:
        return f"Pour {self.name(self.src)} into {self.name(self.dst)}"

    def describe(self) -> dict:
        return {"kind": "pour", "src": self.src, "dst": self.dst}


def all_moves(caps: Volumes) -> list[JugMove]:
    """Every move for these jugs: fill or empty each one, and pour each into each other"""
    jugs = range(len(caps))
    return [
        *(Fill(caps, i) for i in jugs),
        *(Empty(caps, i) for i in jugs),
        *(Pour(caps, i, j) for i in jugs for j in jugs if i != j),
    ]


# --- planning: cognition's SearchPlanner, unmodified ---------------------------------


async def plan(
    problem: JugProblem,
    *,
    max_steps: int,
    chunk: int = 500,
    checkpoint: Callable[[int], Awaitable[bool]] | None = None,
) -> dict:
    """
    Searches for the shortest plan. After each slice of ``chunk`` planner steps it awaits
    ``checkpoint(states_explored)``; a True result stops the search (cancelled).
    """

    caps = tuple(problem.capacities)
    start = tuple(0 for _ in caps)
    if problem.target_jug is None:
        goal = lambda s: problem.target in s  # noqa: E731
    else:
        goal = lambda s: s[problem.target_jug] == problem.target  # noqa: E731

    states_bound = math.prod(c + 1 for c in caps)
    if (reason := impossible_reason(problem)) is not None:
        return {"found": False, "steps": 0, "ms": 0, "states_bound": states_bound, "reason": reason}

    # Queue = breadth-first, so the first plan found is a shortest one
    planner = SearchPlanner(start, goal, static_opts_succession(*all_moves(caps)), Queue)
    t0, budget_used = time.perf_counter(), 0

    def elapsed() -> int:
        return round((time.perf_counter() - t0) * 1000)

    while True:
        planner.run(max_steps=chunk)  # a bounded slice of search, then hand control back
        budget_used += chunk
        if not planner.still_searching:
            break
        if checkpoint and await checkpoint(planner.states_explored):
            return {"found": False, "steps": planner.states_explored, "cancelled": True,
                    "ms": elapsed(), "states_bound": states_bound}
        if budget_used >= max_steps:
            return {"found": False, "steps": planner.states_explored, "ms": elapsed(),
                    "states_bound": states_bound, "reason": f"Stopped after {max_steps:,} search steps."}

    ms, steps = elapsed(), planner.states_explored
    if not planner.plan_found:
        return {"found": False, "steps": steps, "ms": ms, "states_bound": states_bound,
                "reason": "The search explored every reachable state without finding the target."}

    states, moves = [start], []
    for move in planner.plan:
        states.append(move.then(states[-1])[0])
        moves.append({**move.describe(), "label": move.label()})
    return {"found": True, "steps": steps, "ms": ms, "states_bound": states_bound,
            "moves": moves, "states": [list(s) for s in states]}
