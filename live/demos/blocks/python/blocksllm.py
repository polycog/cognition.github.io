"""
Blocks World: language at the edges.

  looks_like_blocks  text -> does it describe blocks and stacks?  (cognition's AsyncEnumClassifier)
  read_direct        text -> stacks, written by the model         (cognition's AsyncModelPopulator)
  read_relations     text -> facts in a tiny language ("C on A", "B on table in stack 2"), written
                     by the model, then turned into stacks by code (to_stacks), which also
                     catches readings that can't be true

Start and goal are read separately, so each call describes a single arrangement.

Both readings write their prompts from Python types (the docstrings and field descriptions
below), so documenting those types well is how you steer the model.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_ai.models import Model
from pydantic_ai.models.function import FunctionModel

from blocks import MAX_BLOCKS, MAX_STACKS
from cognition import AsyncEnumClassifier, AsyncModelPopulator, DocEnum
from webdemo import LLMRequest

MAX_INPUT_CHARS = 400

type Letter = Annotated[str, Field(pattern=r"^[A-Z]$")]


class Reading(StrEnum):
    """How the language model's reading becomes stacks"""

    DIRECT = "direct"  # the model writes the stacks itself
    RELATIONS = "relations"  # the model writes "X is on Y" facts; code builds the stacks


def greedy(model: Model) -> Model:
    """
    The page's model, decoding greedily (temperature 0). Cognition's helpers don't set a
    temperature, so WebLLM samples at the model's default (0.7 for Qwen2.5): the same
    description could read differently on every click, and wrong more often.
    """
    if isinstance(model, FunctionModel):  # demo.model
        return FunctionModel(model.function, model_name=model.model_name, profile=model.profile,
                             settings={**(model.settings or {}), "temperature": 0.0})
    return model


class ReadingError(ValueError):
    """A reading that can't describe a real arrangement (found by code, not the model)"""


def _upper(v: object) -> object:
    return v.strip().upper() if isinstance(v, str) else v


# --- screening ---------------------------------------------------------------------------


class MessageKind(DocEnum):
    """What a person's message is"""

    # Small models weigh a value's name more than its description: with "blocks"/"other",
    # Qwen2.5-3B (greedy) called "Stack 1 has A, B, C, D, E from bottom to top" other.
    ARRANGEMENT = "arrangement_of_blocks", (
        "says where lettered blocks are: in numbered stacks, on the table, or on top of other blocks"
    )
    OTHER = "other", "anything else: a question, a greeting, an unrelated request"


_classifier = AsyncEnumClassifier(MessageKind, "Screening messages before reading them as arrangements of lettered blocks")


async def looks_like_blocks(model: Model, text: str) -> bool:
    """
    Is the text an arrangement of blocks? Code answers first: with no block letters in it,
    it can't be (and the model isn't asked). Otherwise the model decides, which keeps
    unrelated text with a capital letter in it from becoming an invented arrangement. A
    failed call counts as "no" (the classifier returns None).
    """
    if not mentioned_blocks(text):
        return False
    kind, _agreement = await _classifier(text[:MAX_INPUT_CHARS], model, num_trials=1)
    return kind is MessageKind.ARRANGEMENT


# --- direct: the model writes the stacks --------------------------------------------------


class StacksReading(BaseModel):
    """Lettered blocks in numbered stacks"""

    stacks: list[list[Letter]] = Field(
        description=(
            "Every stack in order, stack 1 first. Each stack lists its blocks from the bottom "
            "(on the table) to the top; use [] for an empty stack"
        ),
    )

    @field_validator("stacks", mode="before")
    @classmethod
    def _upper_letters(cls, v: object) -> object:
        return [[_upper(b) for b in s] if isinstance(s, list) else s for s in v] if isinstance(v, list) else v


DIRECT_TASK = (
    "Reading an arrangement of lettered blocks that a person described in their own words. "
    "\"X is on Y\" means X sits directly on top of Y, so Y comes first in the stack. "
    "Include every block they mention, and never invent blocks they did not mention.\n"
    "Examples:\n"
    "'C is on A; A and B are on the table' -> "
    '{"stacks": [["A", "C"], ["B"]]}\n'
    "'The first stack is empty; the second has A on top of B' -> "
    '{"stacks": [[], ["B", "A"]]}'
)

_direct = AsyncModelPopulator(StacksReading, DIRECT_TASK)


async def read_direct(model: Model, text: str) -> list[list[str]]:
    """The model writes the stacks itself"""
    return (await _direct(text[:MAX_INPUT_CHARS], model)).stacks


# --- relations: the model writes facts, code builds the stacks -----------------------------


class Placement(BaseModel):
    """One block and what it sits directly on (code's form of the model's answer)"""

    block: Letter
    on_top_of: Letter | Literal["table"]
    stack: int | None = None


# The model writes facts in a tiny language, "C on A" or "B on table in stack 2", which reads
# like the sentences it comes from. The pattern below is part of the JSON schema, so WebLLM
# can only decode well-formed facts; code parses each into a Placement.
#
# On 15 test descriptions in varied phrasings, Qwen2.5-3B (greedy) read 7 correctly this way
# and 4 with the direct reading. Tried and dropped: a JSON object per block ({"block", "on",
# "stack"}), 4-8/15 sampled; a schema built in code with one field per block the text names,
# which stopped omissions but scored 7/15 sampled ("table in stack 1" got picked for every
# block in stack 1), and 2/15 with a field per stack as well. Facts were also the fastest.
_FACT = r"([A-Z]) on (table|[A-Z])(?: in stack ([1-9]))?"
type Fact = Annotated[str, Field(pattern=rf"^{_FACT}$")]


class FactsReading(BaseModel):
    """Lettered blocks, described as one short fact per block"""

    facts: list[Fact] = Field(
        description=(
            'One fact for every block the person mentioned: "X on Y" when block X sits directly on '
            'block Y, or "X on table" when nothing is beneath X. Add "in stack N" when the person '
            "says which stack (1 = the first or leftmost)"
        ),
    )
    stack_count: int | None = Field(
        default=None,
        description="How many stacks there are in all, counting empty ones, if the person said; otherwise null",
    )

    @field_validator("facts", mode="before")
    @classmethod
    def _tidy(cls, v: object) -> object:
        # "c on A", "C on the table", "C on table in stack 2." -> the pattern's form
        def tidy(f: object) -> object:
            if not isinstance(f, str):
                return f
            f = re.sub(r"\bthe table\b", "table", f.strip().rstrip("."), flags=re.I)
            return re.sub(r"^([a-z])\b", lambda m: m.group(1).upper(), f)
        return [tidy(f) for f in v] if isinstance(v, list) else v

    def placements(self) -> list[Placement]:
        out = []
        for fact in self.facts:
            block, under, stack = re.fullmatch(_FACT, fact).groups()  # type: ignore[union-attr]
            out.append(Placement(block=block, on_top_of=under, stack=int(stack) if stack else None))
        return out


RELATIONS_TASK = (
    "Reading an arrangement of lettered blocks that a person described in their own words. "
    "Never invent blocks they did not mention.\n"
    "Examples:\n"
    "'C is on A; A and B are on the table' -> "
    '{"facts": ["C on A", "A on table", "B on table"], "stack_count": null}\n'
    "'Stack 2 has B with A on top' -> "
    '{"facts": ["A on B", "B on table in stack 2"], "stack_count": null}'
)

_relations = AsyncModelPopulator(FactsReading, RELATIONS_TASK)


async def read_relations(model: Model, text: str) -> tuple[list[Placement], int | None]:
    """The model writes one "X on Y" fact per block (to_stacks builds the stacks)"""
    found = await _relations(text[:MAX_INPUT_CHARS], model)
    return found.placements(), found.stack_count


def to_stacks(placements: list[Placement], max_stacks: int = MAX_STACKS) -> list[list[str]]:
    """
    Builds the stacks from "X is on Y" facts, or raises ReadingError if they can't all be
    true. A block mentioned only as the one underneath ("A is on B, B is on C") is taken to
    be on the table. A tower goes in the stack any of its blocks names; the rest fill the
    free positions from the left, in the order they were mentioned. Trailing empty stacks
    are left off (the caller decides how many stacks there are).
    """

    on: dict[str, str] = {}
    for p in placements:
        if p.block in on:
            raise ReadingError(f"{p.block} is placed twice")
        if p.block == p.on_top_of:
            raise ReadingError(f"{p.block} is on itself")
        on[p.block] = p.on_top_of
    if not on:
        raise ReadingError("no blocks were found")
    supports = [p.on_top_of for p in placements if p.on_top_of != "table" and p.on_top_of not in on]
    placements = [*placements, *(Placement(block=b, on_top_of="table") for b in dict.fromkeys(supports))]
    on |= dict.fromkeys(supports, "table")
    if len(on) > MAX_BLOCKS:
        raise ReadingError(f"at most {MAX_BLOCKS} blocks")

    above: dict[str, str] = {}
    for block, under in on.items():
        if under == "table":
            continue
        if under in above:
            raise ReadingError(f"{above[under]} and {block} are both directly on {under}")
        above[under] = block

    named = {p.block: p.stack for p in placements if p.stack is not None}
    towers: list[tuple[int | None, list[str]]] = []
    placed: set[str] = set()
    for p in placements:
        if on[p.block] != "table":
            continue
        tower = [p.block]
        while tower[-1] in above:
            tower.append(above[tower[-1]])
        placed.update(tower)
        numbers = {named[b] for b in tower if b in named}
        if len(numbers) > 1:
            raise ReadingError(f"the tower {' '.join(tower)} is put in stacks {' and '.join(map(str, sorted(numbers)))}")
        towers.append((numbers.pop() if numbers else None, tower))
    if stranded := sorted(set(on) - placed):  # they only rest on each other, in a loop
        raise ReadingError(f"{', '.join(stranded)} never reach the table (they rest on each other in a loop)")

    stacks: dict[int, list[str]] = {}
    for number, tower in towers:
        if number is None:
            continue
        if not 1 <= number <= max_stacks:
            raise ReadingError(f"there is no stack {number} (at most {max_stacks})")
        if number in stacks:
            raise ReadingError(f"{stacks[number][0]} and {tower[0]} are both at the bottom of stack {number}")
        stacks[number] = tower
    free = (n for n in range(1, max_stacks + 1) if n not in stacks)
    for number, tower in towers:
        if number is None:
            if (spot := next(free, None)) is None:
                raise ReadingError(f"{len(towers)} towers don't fit in {max_stacks} stacks")
            stacks[spot] = tower

    return [stacks.get(n, []) for n in range(1, max(stacks) + 1)]


_LONE_LETTER = re.compile(r"\b([A-Z])\b(?!['’])")
_LETTER_VERBS = r"is|sits|rests|stands|on|and|with|at|has|goes|under|below|above|beneath|in|then|to"


def mentioned_blocks(text: str) -> set[str]:
    """
    The capital letters a description names as blocks. "A" and "I" are left out when they
    start a sentence or clause as a word ("A tower of three", "I have"): followed by a
    lowercase word that isn't one that comes after a block ("A is on B", "A and B").
    """
    found = set()
    for m in _LONE_LETTER.finditer(text):
        letter, before, rest = m.group(1), text[: m.start()], text[m.end():]
        starts_clause = re.search(r"(?:^|[.!?;:]\s*)$", before)
        if (letter in "AI" and starts_clause and re.match(r"\s+[a-z]", rest)
                and not re.match(rf"\s+(?:{_LETTER_VERBS})\b", rest)):
            continue
        found.add(letter)
    return found


def _coverage(text: str, stacks: list[list[str]]) -> str | None:
    """What a reading got wrong about which blocks the text names (checked in code), or None"""
    mentioned, placed = mentioned_blocks(text), {b for s in stacks for b in s}
    problems = []
    if missing := sorted(mentioned - placed):
        problems.append(f"left out {', '.join(missing)}")
    if extra := sorted(placed - mentioned):
        problems.append(f"included {', '.join(extra)}, which the person never mentioned")
    return " and ".join(problems) or None


async def read_arrangement(model: Model, text: str, reading: Reading) -> tuple[list[list[str]], str | None]:
    """
    One description -> its stacks, by either reading, and a warning if the stacks leave out
    a block the text names, or add one it doesn't (checked in code). May raise ReadingError
    or a model error.

    (Asking again with the problem spelled out didn't help: WebLLM decodes greedily, and
    Qwen2.5-3B gave the same answer every time. So the visitor gets the warning instead,
    and can fix the contract.)
    """
    if reading is Reading.RELATIONS:
        placements, count = await read_relations(model, text)
        stacks = to_stacks(placements)
        stacks += [[] for _ in range((count or 0) - len(stacks))]
    else:
        stacks = await read_direct(model, text)
    while len(stacks) > MAX_STACKS and not stacks[-1]:  # empty positions past the cap change nothing
        stacks.pop()
    return stacks, _coverage(text, stacks)


# --- mock LLM: used when the page's backend is "mock" (tests, or no WebGPU) ----------
#
# It understands a few phrasings with regexes: "stack 2 has B, A" / "stack 2: B A" (bottom to
# top), "A is on B", "A is on top of B", "B is on the table (in stack 2)", "A and B are on the
# table", chains like "A is on B, which is on C", and "three stacks" / "stacks 2 and 3 are
# empty" for the count. Blocks are capital letters; words are matched in any case.

_LETTER = r"\b[A-Z]\b"
_STACK = re.compile(rf"(?i:\bstack\s+)(\d)(?i:\s*(?::|has|holds|is|contains))([^.;\n]*)")
_ON = re.compile(rf"({_LETTER})(?i:,?\s+which)?(?i:\s+(?:is|sits|rests))?(?i:\s+on(?:\s+top\s+of)?\s+(?:the\s+)?)(?:((?i:table))\b|({_LETTER}))")
_IN_STACK = re.compile(r"(?i:\btable\s+(?:in|at)\s+(?:stack\s+)?)(\d)")
_TABLE_LIST = re.compile(rf"((?:{_LETTER}(?:,\s*|\s+and\s+|\s+))+)(?i:(?:are|is)\s+(?:both\s+|all\s+)?on\s+the\s+table)")
_NUMBER = {w: i for i, w in enumerate("zero one two three four five six seven".split())}
_COUNT = re.compile(r"(?i:\b(\d|one|two|three|four|five|six|seven)\s+stacks\b)")
_EMPTY = re.compile(r"(?i:\bstacks?\s+((?:\d(?:,\s*|\s+and\s+)?)+)\s+(?:is|are)\s+empty)")


def _utterance(prompt: str) -> str:
    """The visitor's own text, from the "== Utterance ==" section of cognition's prompt"""
    found = re.search(r"== Utterance ==\n(.*?)\n\n", prompt, re.S)
    return found.group(1) if found else prompt


def mock_reading(text: str) -> dict:
    """The facts in a description, as placements and a stack count"""

    found: dict[str, tuple[int, dict]] = {}  # block -> (where it was first described, placement)

    def put(pos: int, block: str, on: str, stack: int | None = None) -> None:
        found.setdefault(block, (pos, {"block": block, "on_top_of": on, "stack": stack}))

    # most specific phrasings first: the first description of a block wins
    for m in _STACK.finditer(text):
        tower = re.findall(_LETTER, m.group(2))
        for i, b in enumerate(tower):
            put(m.start(), b, "table" if i == 0 else tower[i - 1], int(m.group(1)) if i == 0 else None)
    for m in _ON.finditer(text):
        if m.group(2):
            where = _IN_STACK.match(text, m.start(2))
            put(m.start(), m.group(1), "table", int(where.group(1)) if where else None)
        else:
            put(m.start(), m.group(1), m.group(3))
    for m in _TABLE_LIST.finditer(text):
        for b in re.findall(_LETTER, m.group(1)):
            put(m.start(), b, "table")

    counts = [int(c) if c.isdigit() else _NUMBER[c.lower()] for c in _COUNT.findall(text)]
    counts += [max(int(d) for d in re.findall(r"\d", m)) for m in _EMPTY.findall(text)]
    placements = [p for _, p in sorted(found.values(), key=lambda item: item[0])]
    return {"placements": placements, "stack_count": max(counts) if counts else None}


def _fact(p: dict) -> str:
    return f"{p['block']} on {p['on_top_of']}" + (f" in stack {p['stack']}" if p["stack"] else "")


def _looks_like_blocks(text: str) -> bool:
    return bool(re.search(r"(?i:\b(?:on|stacks?|table|tower)\b)", text) and re.search(_LETTER, text))


def mock_llm(request: LLMRequest) -> object:
    """Answers all three helpers with regexes (a dict, so a bad reading fails validation like a real reply)"""

    text = _utterance(request.prompt)
    props = (request.schema or {}).get("properties", {})
    if "value" in props:  # EnumClassifier: {"value": <kind> | null}
        return {"value": (MessageKind.ARRANGEMENT if _looks_like_blocks(text) else MessageKind.OTHER).value}
    reading = mock_reading(text)
    if "facts" in props:
        return {"facts": [_fact(p) for p in reading["placements"]], "stack_count": reading["stack_count"]}
    try:  # direct: the mock reads facts too, but hands back stacks
        stacks = to_stacks([Placement(**p) for p in reading["placements"]])
    except ReadingError:
        return {"stacks": []}
    return {"stacks": stacks + [[] for _ in range((reading["stack_count"] or 0) - len(stacks))]}
