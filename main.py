"""Share recent experiences between AstrBot private chats."""

import asyncio
import time
from dataclasses import asdict, dataclass

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, ResultContentType, filter
from astrbot.api.message_components import Record
from astrbot.api.platform import MessageType
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star
from astrbot.core.agent.message import TextPart
try:
    from astrbot.core.star.session_plugin_manager import SessionPluginManager
except ModuleNotFoundError:
    SessionPluginManager = None

from .memory import (
    RECENT_ACTIVITY,
    SUMMARY_SYSTEM,
    Chat,
    Exchange,
    Identity,
    Summary,
    bounded_text,
    parse_summary,
    render_hint,
    summary_input,
    topic_terms,
)

NAME = "astrbot_plugin_short_term_memory_share"
NORMAL = NAME + ".normal"
TURN = NAME + ".turn"
STORE_KEY = "recent_summaries"
SUMMARY_FORMAT = 2


@dataclass
class Turn:
    chat: Chat
    identity: Identity
    human: str
    finished: bool = False
    exchange: Exchange | None = None


@dataclass(frozen=True)
class SummaryJob:
    origin: str
    identity: Identity
    dialogue: str
    closed: float
    recalled: tuple[str, ...]


def is_private_dialogue(event: AstrMessageEvent) -> bool:
    envelope = event.get_extra("w1_event")
    return (
        event.get_message_type() == MessageType.FRIEND_MESSAGE
        and bool(event.get_sender_id())
        and event.get_sender_id() != event.get_self_id()
        and not event.is_button_interaction()
        and not str(event.message_obj.message_id).startswith(
            ("proactive:", "codex-job:", "codex-report:")
        )
        and not any(
            event.get_extra(key)
            for key in (
                "codex_bridge",
                "daily_routine",
                "play_together",
                "self_amusement",
            )
        )
        and not (
            isinstance(envelope, dict) and envelope.get("is_user_message") is False
        )
    )


def is_private_origin(origin: str) -> bool:
    parts = origin.split(":", 2)
    return (
        len(parts) == 3
        and parts[1] == MessageType.FRIEND_MESSAGE.value
        and bool(parts[2])
    )


def human_text(event: AstrMessageEvent) -> str:
    merged_dialogue = event.get_extra("san_si_er_xing.merged_dialogue.v1") or {}
    if merged_dialogue.get("text"):
        return merged_dialogue["text"][-1600:]
    window = event.get_extra("_reply_merge_from_window")
    merged = getattr(window, "all_messages", None)
    if callable(merged):
        texts = [
            line.removeprefix("- ").strip()
            for message in merged()
            for line in message.lines
        ]
        combined = "\n".join(text for text in texts if text)
        if combined:
            return combined[-1600:]
    return bounded_text(event.get_message_str() or event.get_message_outline(), 1600)


class ShortTermMemoryShare(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self.chats: dict[str, Chat] = {}
        self.summaries: list[Summary] = []
        self.follow_ups: dict[asyncio.Task, Turn] = {}
        self.jobs: asyncio.Queue[SummaryJob | None] = asyncio.Queue(maxsize=32)
        self.timer: asyncio.TimerHandle | None = None
        self.worker: asyncio.Task | None = None
        self.closing = False

    async def initialize(self):
        expired = False
        try:
            saved = await self.get_kv_data(STORE_KEY, []) or []
            cutoff = time.time() - self.ttl
            self.summaries = [
                Summary.restore(row)
                for row in saved
                if row.get("format") == SUMMARY_FORMAT and row["closed"] > cutoff
            ]
            expired = len(self.summaries) != len(saved)
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "短期记忆共享暂时无法读取历史摘要（%s）", type(error).__name__
            )
        self.worker = asyncio.create_task(self.summarize())
        if expired:
            self.enqueue(None)
        self.rearm()

    @property
    def idle(self) -> int:
        return self.config.get("idle_seconds", 300)

    @property
    def ttl(self) -> int:
        return max(12, self.config.get("retention_hours", 24)) * 3600

    def allowed(self, origin: str) -> bool:
        selected = self.config.get("private_chats", [])
        if (
            self.closing
            or not self.config.get("enabled", True)
            or not is_private_origin(origin)
            or (selected and origin not in selected)
            or origin in self.config.get("excluded_chats", [])
        ):
            return False
        config = self.context.get_config(umo=origin)
        plugins = config.get("plugin_set", ["*"])
        return ("*" in plugins or NAME in plugins) and NAME not in config.get("disabled_plugins", [])

    async def session_allowed(self, origin: str) -> bool:
        if not self.allowed(origin):
            return False
        return SessionPluginManager is None or await SessionPluginManager.is_plugin_enabled_for_session(origin, NAME)

    @filter.on_waiting_llm_request(priority=13000)
    async def notice_dialogue(self, event: AstrMessageEvent):
        origin = event.unified_msg_origin
        if (
            event.get_extra("provider_request") is not None
            or not is_private_dialogue(event)
            or not await self.session_allowed(origin)
        ):
            return
        event.set_extra(NORMAL, True)
        now = asyncio.get_running_loop().time()
        chat = self.chats.get(origin)
        if chat is not None and not chat.pending and now >= chat.activity + self.idle:
            self.retire(origin, now)
            chat = None
        if chat is None:
            chat = self.chats[origin] = Chat(now)
        chat.activity = now
        self.hold(chat, asyncio.current_task())
        self.rearm()

    @filter.on_llm_request(priority=-1300)
    async def prepare(self, event: AstrMessageEvent, request: ProviderRequest):
        origin = event.unified_msg_origin
        if (
            not event.get_extra(NORMAL)
            or event.get_extra(TURN) is not None
            or not request.conversation
            or not request.conversation.cid
            or event.is_stopped()
            or not self.allowed(origin)
        ):
            return

        persona = event.get_extra("_trace_persona_id")
        identity = Identity(
            (event.get_platform_id(), event.get_self_id()),
            event.get_sender_id(),
            persona,
            persona is None
            and event.get_extra("enable_default_system_prompt") is not False,
            request.conversation.cid,
        )
        now = asyncio.get_running_loop().time()
        chat = self.chats.get(origin)
        if chat is None:
            chat = self.chats[origin] = Chat(now)
        if chat.identity is None:
            chat.identity = identity
        elif chat.identity != identity:
            self.queue_summary(origin, chat, now)
            chat.identity = identity
            chat.recalled = ()
            chat.exchanges.clear()
        chat.activity = now
        self.hold(chat, asyncio.current_task())
        turn = Turn(chat, identity, human_text(event))
        event.set_extra(TURN, turn)
        self.rearm()

        summaries = await self.recall(origin, identity, turn.human, chat.recalled)
        if (
            event.is_stopped() or not self.allowed(origin)
            or chat is not self.chats.get(origin) or chat.identity != identity
        ):
            return
        summaries = [summary for summary in summaries if summary.text not in chat.recalled]
        if not summaries:
            return
        if request.extra_user_content_parts is None:
            request.extra_user_content_parts = []
        request.extra_user_content_parts.append(
            TextPart(text=render_hint(summaries)).mark_as_temp()
        )
        chat.recalled += tuple(summary.text for summary in summaries)

    @filter.on_agent_done(priority=-1300)
    async def agent_done(
        self, event: AstrMessageEvent, run_context, response: LLMResponse | None
    ):
        turn = event.get_extra(TURN)
        if (
            turn
            and response
            and response.role == "assistant"
            and not response.tools_call_name
            and not event.get_extra("agent_stop_requested")
            and not event.get_extra("agent_user_aborted")
            and not event.is_stopped()
        ):
            turn.finished = True

    @filter.after_message_sent(priority=13000)
    async def reply_sent(self, event: AstrMessageEvent):
        self.record(event, ResultContentType.LLM_RESULT)

    @filter.on_decorating_result(priority=12100)
    async def stream_sent(self, event: AstrMessageEvent):
        self.record(event, ResultContentType.STREAMING_FINISH)

    def record(self, event: AstrMessageEvent, result_type: ResultContentType):
        origin = event.unified_msg_origin
        turn = event.get_extra(TURN)
        result = event.get_result()
        if (
            not turn
            or not turn.finished
            or event.get_extra("san_si_er_xing.superseded")
            or turn.exchange is not None
            or turn.chat is not self.chats.get(origin)
            or turn.chat.identity != turn.identity
            or not self.allowed(origin)
            or event.is_stopped()
            or event.get_extra("agent_user_aborted")
            or not result
            or result.result_content_type != result_type
            or not event._has_send_oper
        ):
            return
        reply = result.get_plain_text().strip()
        if not reply:
            reply = " ".join(
                part.text
                for part in result.chain
                if isinstance(part, Record) and part.text
            )
        reply = bounded_text(reply, 1200)
        if not reply:
            return
        now = asyncio.get_running_loop().time()
        turn.exchange = Exchange(turn.human, reply, now)
        turn.chat.activity = now
        if turn.human:
            turn.chat.exchanges.append(turn.exchange)

    def companion_follow_up_started(self, event: AstrMessageEvent, task: asyncio.Task):
        """Track the optional proactive continuation of this exact human turn."""
        turn = event.get_extra(TURN)
        if (
            turn
            and turn.finished
            and turn.chat is self.chats.get(event.unified_msg_origin)
            and turn.chat.identity == turn.identity
        ):
            self.follow_ups[task] = turn
            self.hold(turn.chat, task)
            self.rearm()

    def companion_follow_up_sent(self, origin: str, task: asyncio.Task, text: str):
        turn = self.follow_ups.get(task)
        if (
            turn is None
            or turn.chat is not self.chats.get(origin)
            or turn.chat.identity != turn.identity
            or not self.allowed(origin)
        ):
            return
        turn.chat.activity = asyncio.get_running_loop().time()
        if turn.exchange is not None:
            turn.exchange.at = turn.chat.activity
            turn.exchange.reply = (turn.exchange.reply + "\n" + text)[-1200:].strip()

    def hold(self, chat: Chat, task: asyncio.Task | None):
        if task is None or task in chat.pending:
            return
        chat.pending.add(task)

        def done(finished: asyncio.Task):
            chat.pending.discard(finished)
            self.follow_ups.pop(finished, None)
            self.rearm()

        task.add_done_callback(done)

    def rearm(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        if self.closing:
            return
        deadlines = [
            chat.activity + self.idle
            for chat in self.chats.values()
            if not chat.pending
        ]
        if self.summaries:
            soonest = min(summary.closed for summary in self.summaries) + self.ttl
            deadlines.append(asyncio.get_running_loop().time() + soonest - time.time())
        if deadlines:
            self.timer = asyncio.get_running_loop().call_at(min(deadlines), self.expire)

    def expire(self):
        now = asyncio.get_running_loop().time()
        for origin, chat in list(self.chats.items()):
            if not chat.pending and now >= chat.activity + self.idle:
                self.retire(origin, now)
        cutoff = time.time() - self.ttl
        retained = [summary for summary in self.summaries if summary.closed > cutoff]
        if len(retained) != len(self.summaries):
            self.summaries = retained
            self.enqueue(None)
        self.rearm()

    def retire(self, origin: str, now: float):
        self.queue_summary(origin, self.chats.pop(origin), now)

    def queue_summary(self, origin: str, chat: Chat, now: float):
        if not chat.identity or not chat.exchanges or not self.allowed(origin):
            return
        exchanges = [
            item for item in chat.exchanges if item.at + self.ttl + self.idle > now
        ]
        if not exchanges:
            return
        self.enqueue(
            SummaryJob(
                origin,
                chat.identity,
                summary_input(exchanges, chat.recalled),
                time.time(),
                chat.recalled,
            )
        )

    def enqueue(self, job: SummaryJob | None):
        if self.jobs.full():
            if job is None:
                return
            self.jobs.get_nowait()
            self.jobs.task_done()
        self.jobs.put_nowait(job)

    async def recall(
        self, origin: str, identity: Identity, human: str, recalled: tuple[str, ...]
    ) -> list[Summary]:
        across_platforms = self.config.get("across_platforms", True)
        cutoff = time.time() - self.ttl
        terms = topic_terms(human)
        asks_about_recent_activity = bool(RECENT_ACTIVITY.search(human))
        choices = [
            (len(terms & topic_terms(summary.text)), summary)
            for summary in self.summaries
            if summary.origin != origin
            and summary.text not in recalled
            and summary.closed > cutoff
            and identity.shares_with(summary.identity, across_platforms)
        ]
        choices.sort(key=lambda item: (item[0], item[1].closed), reverse=True)
        result = []
        checked = {}
        for score, summary in choices:
            if not score and (result or not asks_about_recent_activity):
                break
            source = summary.origin
            if source not in checked:
                checked[source] = await self.session_allowed(source)
            if checked[source] and all(item.text != summary.text for item in result):
                result.append(summary)
                if len(result) == 2:
                    break
        return result

    async def save_summaries(self):
        await self.put_kv_data(
            STORE_KEY, [asdict(summary) | {"format": SUMMARY_FORMAT} for summary in self.summaries]
        )

    async def summarize(self):
        while True:
            job = await self.jobs.get()
            try:
                if job is None:
                    await self.save_summaries()
                    continue
                if (
                    time.time() - job.closed >= self.ttl
                    or not await self.session_allowed(job.origin)
                ):
                    continue
                async with asyncio.timeout(45):
                    provider = (self.config.get("summary_provider_id") or "").strip()
                    if not provider:
                        provider = await self.context.get_current_chat_provider_id(
                            job.origin
                        )
                    response = await self.context.llm_generate(
                        chat_provider_id=provider,
                        system_prompt=SUMMARY_SYSTEM,
                        prompt=job.dialogue,
                    )
                text = (
                    parse_summary(response.completion_text)
                    if response.role == "assistant"
                    else ""
                )
                if (
                    text
                    and text not in job.recalled
                    and time.time() - job.closed < self.ttl
                    and await self.session_allowed(job.origin)
                ):
                    self.summaries = [
                        item
                        for item in self.summaries
                        if (item.origin, item.identity.persona, item.text)
                        != (job.origin, job.identity.persona, text)
                    ]
                    self.summaries.append(
                        Summary(job.origin, job.identity, text, job.closed)
                    )
                    self.rearm()
                    await self.save_summaries()
            except Exception as error:  # noqa: BLE001
                logger.warning("短期记忆共享的后台处理失败（%s）", type(error).__name__)
            finally:
                self.jobs.task_done()

    async def terminate(self):
        self.closing = True
        self.rearm()
        if self.worker is not None:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
        self.chats.clear()
        self.summaries.clear()
        self.follow_ups.clear()
        while not self.jobs.empty():
            self.jobs.get_nowait()
            self.jobs.task_done()
