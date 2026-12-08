"""
Hello: the smallest useful demo. The language model only *classifies* the message
into one of a fixed set of intents; plain code decides the reply.

  ask(message) -> intent (the LLM, via cognition's AsyncEnumClassifier) -> reply (code)

The classifier writes its prompt from Intent: the enum's docstring and each member's
description are what the model reads, so that's where you steer it.

index.html binds to the state keys ask() returns. To start a new demo, copy this
folder and change the intents, the replies and the page.
"""

import random
import re

from js import Date  # the browser's clock (Python's clock in Pyodide runs on UTC)

from cognition import AsyncEnumClassifier, DocEnum
from webdemo import LLMRequest, Where, demo


class Intent(DocEnum):
    """What the visitor wants"""

    # Small models weigh a value's name more than its description: with "time", Qwen2.5-1.5B
    # called "what's today's date?" other; "time_or_date" fixed it. Name values for what they cover.

    JOKE = "joke", "wants a joke or something funny"
    TIME = "time_or_date", "asks what time it is, or what day or date it is today"
    GREETING = "greeting", "says hello or asks how you are"
    OTHER = "other", "anything else"


JOKES = [
    "I told my planner a joke about breadth-first search. It took a while, but it found the shortest punchline.",
    "Why did the language model go to therapy? It had too many unresolved references.",
    "There are 10 kinds of people: those who understand binary and those who don't.",
    "I'd tell you a UDP joke, but you might not get it.",
]

classifier = AsyncEnumClassifier(Intent, "Sorting messages sent to a tiny assistant that tells jokes and the time")


@demo.action
def example(text: str) -> dict:
    """Puts an example message in the box (the chips pass text with data-arg-text)"""
    return {"message": text}


@demo.action
async def ask(message: str) -> dict:
    """Classifies the message with the LLM, then answers it in code"""

    if not message.strip():
        return {"reply": "Type a message first, or pick an example."}

    # one model call; more trials take a majority vote. None means no intent fit (or the call
    # failed), which gets the same reply as "other".
    found, _agreement = await classifier(message, demo.model, num_trials=1)
    intent = found or Intent.OTHER
    demo.note(f"Chose the reply for “{intent.value}” in code.", where=Where.CPU)  # CPU is the default
    return {
        "intent": intent.value,
        # one flag per intent, so each label on the page can highlight itself
        "chosen": {i.value: i is intent for i in Intent},
        "reply": reply_for(intent),
    }


def reply_for(intent: Intent) -> str:
    """The deterministic half: no LLM involved"""

    match intent:
        case Intent.JOKE:
            return random.choice(JOKES)
        case Intent.TIME:
            return f"It's {Date.new().toLocaleTimeString()} on {Date.new().toLocaleDateString()}."
        case Intent.GREETING:
            return "Hello! Ask me for a joke or the time."
        case _:
            return "Sorry, I can only tell jokes and the time."


@demo.mock
def mock_llm(request: LLMRequest) -> dict:
    """Keyword matching, for ?llm=mock and browsers without WebGPU"""

    # the visitor's text is the "== Utterance ==" section of the classifier's prompt
    found = re.search(r"== Utterance ==\n(.*?)\n\n", request.prompt, re.S)
    text = (found.group(1) if found else request.prompt).lower()
    words = set(re.findall(r"[a-z']+", text))
    if words & {"joke", "jokes", "funny", "laugh"}:
        intent = Intent.JOKE
    elif words & {"time", "date", "clock", "o'clock"}:
        intent = Intent.TIME
    elif words & {"hello", "hi", "hey", "morning"} or "how are you" in text:
        intent = Intent.GREETING
    else:
        intent = Intent.OTHER
    return {"value": intent.value}  # the classifier's reply format
