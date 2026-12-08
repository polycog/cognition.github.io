"""
Blocks World: the typed contract and the planner (no LLM, no browser specifics).

BlocksProblem is the only thing language produces: a start and a goal arrangement over the
same numbered stack positions. Each move takes the top block of one stack and puts it on
another (on its top block, or on the table if that stack is empty). The moves are cognition
static planner options, and plan() searches with SearchPlanner, breadth-first or A*, in
slices so the page can show progress and stop the search.
"""

from __future__ import annotations

import gc
import heapq
import itertools
import math
import re
import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, Field, field_validator, model_validator

from cognition import FrontierNode, PriorityQueue, Queue, SearchPlanner, SearchPlannerStaticOption, static_opts_succession

MAX_STACKS = 4
MAX_BLOCKS = 7  # a guardrail on the model's output and the page's layout, not a search limit

type Block = Annotated[str, Field(pattern=r"^[A-Z]$")]
type Stack = Annotated[list[Block], Field(max_length=MAX_BLOCKS)]


# --- the typed contract (the only thing language produces) -----------------------
#
# As in Water jugs, the contract only checks that the description is well formed. Whether
# the goal can be reached is the planner's question (see impossible_reason).
#
# The docstring and field descriptions are written into the language model's prompt (by
# cognition's ModelPopulator), so they're phrased for the model.


def _blocks(stack: object) -> object:
    """One stack from the form ("A B C", "a, b, c" or "ABC") or the model (["a", "B"]), as uppercase letters"""
    if isinstance(stack, str):
        stack = [part for t in re.findall(r"[^\s,]+", stack) for part in (list(t) if t.isalpha() else [t])]
    if isinstance(stack, list):
        return [b.strip().upper() if isinstance(b, str) else b for b in stack]
    return stack


class BlocksProblem(BaseModel):
    """A blocks-world puzzle: lettered blocks in numbered stacks, rearranged one top block at a time"""

    start: list[Stack] = Field(
        min_length=1,
        max_length=MAX_STACKS,
        description="The starting stacks in order (stack 1 first); each lists its blocks from bottom to top; [] is an empty stack",
    )
    goal: list[Stack] = Field(
        min_length=1,
        max_length=MAX_STACKS,
        description="The goal stacks, in the same positions as start, each from bottom to top",
    )

    # The form sends a line of text per stack ("A B C", "a, b, c", "ABC" or ""); this accepts
    # it, and lowercase letters from the model. Anything that isn't letters is kept, so it fails
    # the pattern and gets reported. A "before" validator doesn't change the JSON schema, so the
    # language model is still asked for plain lists of letters.

    @field_validator("start", "goal", mode="before")
    @classmethod
    def _letters(cls, v: object) -> object:
        return [_blocks(stack) for stack in v] if isinstance(v, list) else v

    @model_validator(mode="after")
    def _consistent(self) -> "BlocksProblem":
        blocks = [b for s in self.start for b in s]
        if not blocks:
            raise ValueError("the start needs at least one block")
        if len(blocks) > MAX_BLOCKS:
            raise ValueError(f"at most {MAX_BLOCKS} blocks")
        if dupes := sorted({b for b in blocks if blocks.count(b) > 1}):
            raise ValueError(f"block {', '.join(dupes)} appears more than once in the start")
        goal_blocks = [b for s in self.goal for b in s]
        if dupes := sorted({b for b in goal_blocks if goal_blocks.count(b) > 1}):
            raise ValueError(f"block {', '.join(dupes)} appears more than once in the goal")
        if len(self.goal) != len(self.start):
            raise ValueError(f"the goal has {len(self.goal)} stacks but the start has {len(self.start)}")
        if missing := sorted(set(blocks) - set(goal_blocks)):
            raise ValueError(f"the goal doesn't place {', '.join(missing)}")
        if extra := sorted(set(goal_blocks) - set(blocks)):
            raise ValueError(f"the goal has {', '.join(extra)}, which isn't in the start")
        return self

    @property
    def blocks(self) -> list[str]:
        return sorted(b for s in self.start for b in s)


def impossible_reason(problem: BlocksProblem) -> str | None:
    """Why no plan can exist (found without searching), or None if the goal can be reached"""

    start, goal = problem.start, problem.goal
    if len(start) == 1 and start != goal:
        return "With one stack nothing can move anywhere, and the goal differs from the start."
    if len(start) == 2:
        # Read stack 1 bottom to top, then stack 2 top to bottom: a move only shifts where
        # that sequence splits between the stacks, so the sequence itself never changes.
        def seq(s: list[list[str]]) -> str:
            return "".join(s[0]) + "".join(reversed(s[1]))
        if seq(start) != seq(goal):
            return (
                "With two stacks, reading stack 1 upward and then stack 2 downward always gives the "
                f"same sequence ({' '.join(seq(start))} here), and the goal reads {' '.join(seq(goal))}."
            )
    return None  # with three or more stacks, every arrangement can be reached


def states_bound(problem: BlocksProblem) -> int:
    """How many arrangements exist: n! orders of the blocks times C(n+k-1, k-1) ways to split them into k stacks"""
    n, k = len(problem.blocks), len(problem.start)
    return math.factorial(n) * math.comb(n + k - 1, k - 1)


# --- moves: each one is a cognition planner option -----------------------------------

type Stacks = tuple[tuple[str, ...], ...]


class Move(SearchPlannerStaticOption[Stacks, "Move"]):
    """Take the top block of one stack and put it on top of another (or on the table, if it's empty)"""

    def __init__(self, src: int, dst: int) -> None:
        super().__init__(self)
        self.src = src
        self.dst = dst

    def is_available(self, state: Stacks) -> bool:
        return bool(state[self.src])

    def then(self, state: Stacks) -> tuple[Stacks, int]:
        s = list(state)
        *rest, block = s[self.src]
        s[self.src] = tuple(rest)
        s[self.dst] = s[self.dst] + (block,)
        return tuple(s), 1

    def label(self, state: Stacks) -> str:
        """How the move reads to a person, given the state it's made from"""
        block, under = state[self.src][-1], state[self.dst]
        onto = f"onto {under[-1]}" if under else "to the table"
        return f"Move {block} from stack {self.src + 1} to stack {self.dst + 1} ({onto})"

    def describe(self, state: Stacks) -> dict:
        """What the page needs to animate the move"""
        return {"block": state[self.src][-1], "src": self.src, "dst": self.dst}


def all_moves(k: int) -> list[Move]:
    """Every move between k stacks: from each stack onto each other one"""
    return [Move(i, j) for i in range(k) for j in range(k) if i != j]


# --- the heuristic ---------------------------------------------------------------------


def in_place(state: Stacks, goal: Stacks) -> int:
    """
    How many blocks are in their final position: where the goal puts them, with every block
    beneath them in its final position too. Those never need to move again.
    """
    count = 0
    for have, want in zip(state, goal):
        for a, b in zip(have, want):
            if a != b:
                break
            count += 1
    return count


def misplaced_heuristic(goal: Stacks) -> Callable[[Stacks], int]:
    """
    A*'s estimate of the moves left: the blocks not yet in their final position. Each must
    move at least once, so this never overestimates (and the plans stay shortest). A move
    changes it by at most one, so it's also consistent.
    """
    n = sum(len(s) for s in goal)
    return lambda state: n - in_place(state, goal)


# --- planning: cognition's SearchPlanner, unmodified ---------------------------------


class Search(StrEnum):
    """Which frontier the planner uses"""

    BFS = "bfs"  # cognition's Queue: breadth-first, shortest plans since every move costs 1
    ASTAR = "astar"  # cognition's PriorityQueue (with deeper-first ties) and the misplaced-blocks heuristic


class DeeperFirst(PriorityQueue[Stacks, Move]):
    """
    cognition's A* frontier, breaking ties on g + h toward the deeper node (cognition's own
    PriorityQueue prefers the shallower one). Among equally promising arrangements, the one
    closer to done is tried first. Plans stay shortest; on random 7-block, 4-stack puzzles
    this explored about 6x fewer states.
    """

    def __init__(self, heuristic: Callable[[Stacks], int]) -> None:
        super().__init__(heuristic)
        self._order = itertools.count()  # a last tiebreak, so nodes themselves are never compared

    def add(self, node: FrontierNode[Stacks, Move]) -> None:
        f = node.path_cost + self._heuristic(node.state)
        heapq.heappush(self._items, (f, -node.path_cost, next(self._order), node))

    def remove(self) -> FrontierNode[Stacks, Move]:
        return heapq.heappop(self._items)[-1]


def frontier(search: Search, goal: Stacks) -> Callable[[], object]:
    if search is Search.ASTAR:
        h = misplaced_heuristic(goal)
        return lambda: DeeperFirst(h)
    return Queue


async def plan(
    problem: BlocksProblem,
    *,
    search: Search = Search.BFS,
    max_steps: int | None = None,
    chunk: int = 500,
    checkpoint: Callable[[int], Awaitable[bool]] | None = None,
) -> dict:
    """
    Searches for a shortest plan. After each slice of ``chunk`` planner steps it awaits
    ``checkpoint(states_explored)``; a True result stops the search (cancelled).

    No step budget by default: within MAX_BLOCKS and MAX_STACKS there are at most 604,800
    arrangements, the planner never expands one twice, and impossible_reason catches every
    unsolvable goal first, so a search that starts always finishes with a plan (in Pyodide,
    the worst case measured, BFS reversing a 7-block tower over 4 stacks, took about 68 s).
    Visitors can stop it sooner; ``max_steps`` is there if the caps are ever raised.
    """

    start = tuple(tuple(s) for s in problem.start)
    goal = tuple(tuple(s) for s in problem.goal)
    bound = states_bound(problem)
    if (reason := impossible_reason(problem)) is not None:
        return {"found": False, "steps": 0, "ms": 0, "states_bound": bound, "reason": reason}

    planner = SearchPlanner(start, goal.__eq__, static_opts_succession(*all_moves(len(start))), frontier(search, goal))

    # The search makes millions of small objects and no reference cycles, so the cyclic garbage
    # collector only costs time here: its full passes paused BFS for up to 130 ms at a time
    # (17% of the total in CPython), which also delays a Stop.
    collecting = gc.isenabled()
    gc.disable()
    try:
        return await _search(planner, start, bound, max_steps, chunk, checkpoint)
    finally:
        if collecting:
            gc.enable()


async def _search(
    planner: SearchPlanner[Stacks, Move],
    start: Stacks,
    bound: int,
    max_steps: int | None,
    chunk: int,
    checkpoint: Callable[[int], Awaitable[bool]] | None,
) -> dict:
    """plan()'s search loop: slices of planner steps, with a checkpoint after each"""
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
                    "ms": elapsed(), "states_bound": bound}
        if max_steps is not None and budget_used >= max_steps:
            return {"found": False, "steps": planner.states_explored, "ms": elapsed(),
                    "states_bound": bound, "reason": f"Stopped after {max_steps:,} search steps."}

    ms, steps = elapsed(), planner.states_explored
    if not planner.plan_found:  # shouldn't happen once impossible_reason has passed
        return {"found": False, "steps": steps, "ms": ms, "states_bound": bound,
                "reason": "The search explored every reachable arrangement without finding the goal."}

    states, moves = [start], []
    for move in planner.plan:
        moves.append({**move.describe(states[-1]), "label": move.label(states[-1])})
        states.append(move.then(states[-1])[0])
    return {"found": True, "steps": steps, "ms": ms, "states_bound": bound,
            "moves": moves, "states": [[list(s) for s in st] for st in states]}
