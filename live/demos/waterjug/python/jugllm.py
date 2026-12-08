"""
Water jugs: language at the edges.

  looks_like_puzzle  text -> is it a water-jug puzzle?       (cognition's AsyncEnumClassifier)
  parse_language     puzzle text -> JugProblem, the contract  (cognition's AsyncModelPopulator)

Both helpers write their prompts from Python types (MessageKind's member docs, JugProblem's
docstring and field descriptions), so documenting those types well is how you steer the
model. They use cognition's async twins (`await` instead of run_sync), so the action that
calls them is an `async def` and works in every browser, with or without JSPI.

It uses the page's LLM through demo.model (in-browser WebLLM, an OpenAI-compatible API,
or the mock below).
"""

from __future__ import annotations

import re

from pydantic_ai.models import Model

from cognition import AsyncEnumClassifier, AsyncModelPopulator, DocEnum
from jugs import JugProblem
from webdemo import LLMRequest

MAX_INPUT_CHARS = 500

TASK = (
    "Reading a water-jug puzzle that a person described in their own words. Use whole units. "
    "Only fill in target_jug if they say which jug must hold the target. "
    "Never invent jugs they did not mention.\n"
    "Examples:\n"
    "'I have a 3 litre and a 5 litre jug and need exactly 4 litres' -> "
    '{"capacities": [3, 5], "target": 4, "target_jug": null}\n'
    "'Jugs of 4 and 9 cups; I need 6 cups in the 9-cup jug' -> "
    '{"capacities": [4, 9], "target": 6, "target_jug": 1}'
)

_populator = AsyncModelPopulator(JugProblem, TASK)


class MessageKind(DocEnum):
    """What a person's message is"""

    PUZZLE = "puzzle", "describes a water-jug puzzle: jugs of certain sizes and an amount of water to measure"
    OTHER = "other", "anything else: a question, a greeting, an unrelated request"


_classifier = AsyncEnumClassifier(MessageKind, "Screening messages before reading them as water-jug puzzles")


async def looks_like_puzzle(model: Model, text: str) -> bool:
    """
    Asks the model whether the text describes a water-jug puzzle. The populator always
    produces a JugProblem, so this keeps unrelated text from becoming an invented puzzle.
    One trial is one model call; more trials take a majority vote and report how strongly
    they agreed. A failed call counts as "no" (the classifier returns None).
    """
    kind, _agreement = await _classifier(text[:MAX_INPUT_CHARS], model, num_trials=1)
    return kind is MessageKind.PUZZLE


async def parse_language(model: Model, text: str) -> JugProblem:
    """Fills in the contract from the visitor's description"""
    return await _populator(text[:MAX_INPUT_CHARS], model)


# --- archived: the earlier, plain Pydantic AI version ------------------------------------
# Kept for comparison. It gave the model hand-written instructions; the populator above
# writes its prompt from the contract itself.
#
# from pydantic_ai import Agent
#
# PARSE_INSTRUCTIONS = (
#     "Turn the user's description of a water-jug puzzle into the JugProblem schema. "
#     "Use whole units. Only fill in target_jug if the user says which jug must hold the "
#     "target. Never invent jugs the user did not mention.\n\n"
#     "Example: 'I have a 3 litre and a 5 litre jug and need exactly 4 litres' -> "
#     '{"capacities": [3, 5], "target": 4, "target_jug": null}'
# )
#
# async def parse_language(model: Model, text: str) -> JugProblem:
#     agent = Agent(model, output_type=JugProblem, instructions=PARSE_INSTRUCTIONS)
#     return (await agent.run(text[:MAX_INPUT_CHARS])).output


# --- mock LLM: used when the page's backend is "mock" (tests, or no WebGPU) ----------

_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
_GOAL_WORDS = r"\b(?:exactly|need|needs|want|wants|get|measure|make|end up with|target|leave)\b"


def _utterance(prompt: str) -> str:
    """The visitor's own text, from the "== Utterance ==" section of ModelPopulator's prompt"""
    found = re.search(r"== Utterance ==\n(.*?)\n\n(?:== Extra Information ==|\n*Please choose)", prompt, re.S)
    return found.group(1) if found else prompt


def _numbers(text: str) -> list[int]:
    text = re.sub(r"\b(?:two|2|three|3|both|one of the|either of the|either|the)\s+(?:jugs|buckets)\b", "", text)
    return [int(t) if t.isdigit() else _WORDS[t] for t in re.findall(r"\d+|[a-z]+", text) if t.isdigit() or t in _WORDS]


def mock_llm(request: LLMRequest) -> object:
    """Answers both helpers with regexes: is it a puzzle (two or more numbers), and what are its numbers"""

    text = _utterance(request.prompt).lower()
    if "value" in (request.schema or {}).get("properties", {}):  # EnumClassifier: {"value": <kind> | null}
        return {"value": MessageKind.PUZZLE.value if len(_numbers(text)) >= 2 else MessageKind.OTHER.value}

    goal = re.search(_GOAL_WORDS, text)
    head, tail = (text[: goal.start()], text[goal.end():]) if goal else (text, "")
    caps, after = _numbers(head), _numbers(tail)
    if not after and len(caps) >= 2:
        caps, after = caps[:-1], caps[-1:]
    target = after[0] if after else 0

    target_jug = None
    where = re.search(r"in the (\d+)", tail)
    if where and int(where.group(1)) in caps:
        target_jug = caps.index(int(where.group(1)))

    # a dict (not a JugProblem) so an unreadable description fails validation like a bad LLM reply would
    return {"capacities": caps[:4], "target": target, "target_jug": target_jug}
