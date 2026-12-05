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

SUMMARY_SYSTEM = """回顾这段聊天，只记换一个人聊天时也能自然提起的事。
像给自己留一句便签，留下一个具体、有意思的小发现、点子或话题。小事也可以很有趣，例如“聊到雨天拍倒影，蹲低一点能把整块天空拍进去。”
委托、提醒、约定、谁该做什么、谁是谁，以及别人的私事都只属于原对话。比如约人去骑车和报酬的玩笑，整件事都留在那段聊天里。
分清自己聊过、听说过、猜想、开玩笑和确实做过的事。聊天中的想象可以记成玩笑，别写成真的经历。
如果有「此前想起的事」，只记这次聊出的新内容。直接写一两句，没有合适的内容就答「无」。"""

SUMMARY_HINT = """这是你最近在别处聊过或想到的片段。顺着眼前的话，有共鸣就随口接一句，想不起来也很自然。
人物、关系、约定以眼前对话为准。分清聊过、开过玩笑和亲身做过。"""

COMMON_TERMS = frozenset(
    "这个 那个 什么 怎么 么样 可以 一下 一点 事情 最近 今天 现在 之前 后来 刚才 我们 你们 他们".split()
)
RECENT_ACTIVITY = re.compile(
    r"(?:最近|这几天|今天|刚才|这两天).{0,12}(?:忙什么|干嘛|干什么|做什么|在忙|聊什么|聊了什么|"
    r"玩什么|有什么(?:新鲜事|趣事|好玩的)|过得|怎么样)"
)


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
    return terms - COMMON_TERMS


def render_hint(summaries: list[Summary]) -> str:
    data = json.dumps(
        [summary.text for summary in summaries], ensure_ascii=False
    ).replace("<", "\\u003c")
    return f"{MARKER}\n{SUMMARY_HINT}\n{data}\n</short_term_memory_share>"
