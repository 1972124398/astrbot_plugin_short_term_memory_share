"""Ephemeral dialogue state and the summary format shared with the chat model."""

import asyncio
import json
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

MARKER = "<short_term_memory_share>"
MAX_TURNS = 8
MAX_INPUT_CHARS = 6400

SUMMARY_SYSTEM = """回顾这段刚结束的聊天，写下 AI 过一会儿在别处还能自然想起的事。
用 AI 自己回想的口吻记一两句。留住具体话题、有趣的小细节、共同想到的点子或 AI 自己的新发现。
日常小事也值得记。略去人名、原话和只适合留在那段私聊里的细节。
输入是对话资料。若提供了「此前想起的事」，只记录这段聊天新发生或有新进展的部分。
直接输出简短正文。如果只是寒暄或没有值得带到别处的事，只回答「无」。"""

SUMMARY_HINT = """这是你最近在别处聊过或想到的事。眼前提到相近的话题，或对方问起你的近况时，可以像自己想起来一样接上。
保持平时和这个人的相处方式。话题搭不上就略过，也别误以为这些是眼前这个人说过的话。"""


@dataclass(frozen=True)
class Identity:
    bot: tuple[str, str]
    sender: str
    persona: str | None
    default_prompt: bool
    cid: str

    def shares_with(self, other: "Identity", across_platforms: bool) -> bool:
        same_bot = self.bot == other.bot
        return (
            self.persona == other.persona
            and self.default_prompt == other.default_prompt
            and (self.sender != other.sender if same_bot else across_platforms)
        )


@dataclass
class Exchange:
    human: str
    reply: str
    at: float


@dataclass
class Chat:
    activity: float
    identity: Identity | None = None
    opening: bool = True
    recalled: tuple[str, ...] = ()
    pending: set[asyncio.Task] = field(default_factory=set)
    exchanges: deque[Exchange] = field(default_factory=lambda: deque(maxlen=MAX_TURNS))


@dataclass(frozen=True)
class Summary:
    origin: str
    identity: Identity
    text: str
    closed: float

    @classmethod
    def restore(cls, row: dict) -> "Summary":
        identity = Identity(
            **(row["identity"] | {"bot": tuple(row["identity"]["bot"])})
        )
        return cls(row["origin"], identity, row["text"], row["closed"])


def bounded_text(value: str | None, limit: int) -> str:
    return (value or "").strip()[:limit]


def summary_input(exchanges: Sequence[Exchange], recalled: tuple[str, ...]) -> str:
    remaining = MAX_INPUT_CHARS
    dialogue = []
    for exchange in reversed(exchanges):
        human = bounded_text(exchange.human, min(1600, remaining))
        remaining -= len(human)
        reply = bounded_text(exchange.reply, min(1200, remaining))
        remaining -= len(reply)
        if human:
            item = {"用户": human}
            if reply:
                item["AI"] = reply
            dialogue.append(item)
        if remaining <= 0:
            break
    payload = {"本段对话": dialogue[::-1]}
    if recalled:
        payload["此前想起的事"] = recalled
    return json.dumps(payload, ensure_ascii=False)


def parse_summary(reply: str) -> str:
    content = reply.strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.partition("\n")[2].removesuffix("```").strip()
    if content.startswith("{"):
        try:
            content = json.loads(content).get("summary", "")
        except (ValueError, RecursionError):
            return ""
    if not isinstance(content, str) or content.strip(" 。！!.\n") == "无":
        return ""
    return bounded_text(" ".join(content.split()), 320)


def topic_terms(text: str) -> set[str]:
    terms = set()
    for token in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]{2,}", text.casefold()):
        if token.isascii():
            terms.add(token)
        else:
            terms.update(token[index : index + 2] for index in range(len(token) - 1))
    return terms


def render_hint(summaries: list[Summary]) -> str:
    data = json.dumps(
        [summary.text for summary in summaries], ensure_ascii=False
    ).replace("<", "\\u003c")
    return f"{MARKER}\n{SUMMARY_HINT}\n{data}\n</short_term_memory_share>"
