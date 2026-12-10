import asyncio
import json
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from astrbot.api.event import AstrMessageEvent, MessageEventResult, ResultContentType
from astrbot.api.message_components import Record
from astrbot.api.platform import MessageType
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.core.agent import message as agent_message
from astrbot.core.agent.message import TextPart
from astrbot.core.platform.astrbot_message import AstrBotMessage, MessageMember
from astrbot.core.platform.platform_metadata import PlatformMetadata
from astrbot_plugin_short_term_memory_share.main import SessionPluginManager, ShortTermMemoryShare
from astrbot_plugin_short_term_memory_share.memory import MARKER, Summary, parse_summary

ALICE = "test:FriendMessage:alice"
BOB = "test:FriendMessage:bob"
SUMMARY = "聊过夏季流星雨的观测时间。"


def incoming(sender, text="晚上能看到流星吗？", **options):
    msg = AstrBotMessage()
    msg.type = options.get("message_type", MessageType.FRIEND_MESSAGE)
    msg.sender = MessageMember(sender)
    msg.self_id = options.get("bot", "robot")
    msg.message_id = options.get("message_id", "real-message")
    msg.message = []
    platform = options.get("platform", "test")
    event = AstrMessageEvent(
        text, msg, PlatformMetadata(platform, "", platform), sender
    )
    event.set_extra("_trace_persona_id", options.get("persona", "friend"))
    return event


async def chat(
    plugin,
    event,
    *,
    cid="cid",
    streaming=False,
    send=True,
    updated_at=0,
    history="[]",
    voice=False,
):
    async def dispatch():
        request = ProviderRequest(
            prompt=event.get_message_str(),
            conversation=SimpleNamespace(
                cid=cid, updated_at=updated_at, history=history
            ),
            system_prompt="原人格",
            contexts=[{"role": "assistant", "content": "已经聊过的历史"}],
            extra_user_content_parts=[
                TextPart(text="现有插件的临时内容").mark_as_temp()
            ],
        )
        await plugin.notice_dialogue(event)
        await plugin.prepare(event, request)
        await plugin.prepare(event, request)
        response = LLMResponse("assistant", "明晚可以留意。")
        await plugin.agent_done(event, None, response)
        event._has_send_oper = send
        kind = (
            ResultContentType.STREAMING_FINISH
            if streaming
            else ResultContentType.LLM_RESULT
        )
        result = MessageEventResult(result_content_type=kind)
        if voice:
            result.chain = [Record(file="mock.wav", text=response.completion_text)]
        else:
            result.message(response.completion_text)
        event.set_result(result)
        hook = plugin.stream_sent if streaming else plugin.reply_sent
        await hook(event)
        await hook(event)
        return request

    request = await asyncio.create_task(dispatch())
    await asyncio.sleep(0)
    return request


def finish_idle(plugin, origin):
    plugin.chats[origin].activity = asyncio.get_running_loop().time() - plugin.idle - 1
    plugin.expire()


@pytest_asyncio.fixture
async def plugin(monkeypatch):
    if SessionPluginManager is not None:
        monkeypatch.setattr(
            SessionPluginManager,
            "is_plugin_enabled_for_session",
            AsyncMock(return_value=True),
        )
    context = SimpleNamespace(
        get_config=lambda **_: {"plugin_set": ["*"]},
        get_current_chat_provider_id=AsyncMock(return_value="source-chat"),
        llm_generate=AsyncMock(
            return_value=LLMResponse("assistant", json.dumps({"summary": SUMMARY}))
        ),
    )
    instance = ShortTermMemoryShare(context, {})
    instance.get_kv_data = AsyncMock(return_value=[])
    instance.put_kv_data = AsyncMock()
    try:
        yield instance
    finally:
        await instance.terminate()


@pytest.mark.asyncio
async def test_remember_when_topic_comes_up_and_only_once_per_segment(plugin):
    await plugin.initialize()
    await chat(plugin, incoming("bob"))
    await chat(plugin, incoming("alice"), streaming=True)
    assert not plugin.summaries
    plugin.context.llm_generate.assert_not_awaited()
    finish_idle(plugin, ALICE)
    await asyncio.wait_for(plugin.jobs.join(), 1)
    assert plugin.summaries[0].origin == ALICE
    assert plugin.summaries[0].text == SUMMARY
    prompt = plugin.context.llm_generate.await_args.kwargs["prompt"]
    assert json.loads(prompt)["本段对话"] == [
        {"用户": "晚上能看到流星吗？", "AI": "明晚可以留意。"}
    ]

    still_chatting = await chat(plugin, incoming("bob", "晚饭吃了吗？"))
    assert len(still_chatting.extra_user_content_parts) == 1
    new_turn = await chat(plugin, incoming("bob"))
    assert new_turn.system_prompt == still_chatting.system_prompt
    assert new_turn.contexts == still_chatting.contexts
    assert new_turn.func_tool is still_chatting.func_tool
    assert new_turn.prompt == "晚上能看到流星吗？"
    assert new_turn.extra_user_content_parts[-1].text.startswith(MARKER)
    assert SUMMARY in new_turn.extra_user_content_parts[-1].text

    next_turn = await chat(plugin, incoming("bob"))
    assert len(next_turn.extra_user_content_parts) == 1
    previous = await next_turn.assemble_context()
    assembled = await new_turn.assemble_context()
    assert assembled["content"][:-1] == previous["content"]
    assert assembled["content"][-1]["_no_save"]
    if hasattr(agent_message, "bind_checkpoint_messages"):
        persisted = agent_message.dump_messages_with_checkpoints(agent_message.bind_checkpoint_messages([assembled]))
    else:
        persisted = agent_message.dump_messages(agent_message.load_messages([assembled]))
    assert persisted[0]["content"] == [{"type": "text", "text": new_turn.prompt}]

    finish_idle(plugin, BOB)
    await asyncio.wait_for(plugin.jobs.join(), 1)
    prompt = plugin.context.llm_generate.await_args.kwargs["prompt"]
    payload = json.loads(prompt)
    assert payload["此前想起的事"] == [SUMMARY]
    assert all("AI" in row for row in payload["本段对话"])


@pytest.mark.asyncio
async def test_continuation_keeps_source_open_and_uses_confirmed_follow_up(plugin):
    event = incoming("alice")
    await chat(plugin, event)
    stop = asyncio.Event()
    task = asyncio.create_task(stop.wait())
    plugin.companion_follow_up_started(event, task)
    finish_idle(plugin, ALICE)
    assert plugin.jobs.empty()
    plugin.companion_follow_up_sent(ALICE, task, "还可以带一张星图。")
    stop.set()
    await task
    plugin.expire()
    assert plugin.jobs.empty()
    finish_idle(plugin, ALICE)
    job = plugin.jobs.get_nowait()
    assert "还可以带一张星图。" in job.dialogue


@pytest.mark.asyncio
async def test_merge_uses_real_messages_and_ignores_unsent_reply(plugin):
    event = incoming("alice", "第三句")
    event.set_extra(
        "_reply_merge_from_window",
        SimpleNamespace(
            all_messages=lambda: [
                SimpleNamespace(lines=["- 第一句", "- 第二句", "- 第三句"])
            ]
        ),
    )
    await chat(plugin, event)
    await chat(plugin, incoming("alice", "没有送达"), send=False)
    finish_idle(plugin, ALICE)
    assert json.loads(plugin.jobs.get_nowait().dialogue)["本段对话"] == [
        {"用户": "第一句\n第二句\n第三句", "AI": "明晚可以留意。"},
    ]


@pytest.mark.asyncio
async def test_voice_reply_keeps_its_text_in_the_summary_input(plugin):
    await chat(plugin, incoming("alice"), voice=True)
    finish_idle(plugin, ALICE)
    assert "明晚可以留意。" in plugin.jobs.get_nowait().dialogue


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"persona": "another"},
        {"message_type": MessageType.GROUP_MESSAGE},
        {"message_id": "proactive:test"},
    ],
)
async def test_isolated_chat_never_receives_summary(plugin, options):
    await plugin.initialize()
    await chat(plugin, incoming("alice"))
    finish_idle(plugin, ALICE)
    await asyncio.wait_for(plugin.jobs.join(), 1)
    request = await chat(plugin, incoming("bob", **options))
    assert len(request.extra_user_content_parts) == 1


@pytest.mark.asyncio
async def test_revocation_and_expiry(plugin, monkeypatch):
    await plugin.initialize()
    await chat(plugin, incoming("alice"))
    finish_idle(plugin, ALICE)
    await asyncio.wait_for(plugin.jobs.join(), 1)
    if SessionPluginManager is not None:
        monkeypatch.setattr(
            SessionPluginManager,
            "is_plugin_enabled_for_session",
            AsyncMock(side_effect=lambda origin, _: origin != ALICE),
        )
    else:
        plugin.context.get_config = lambda *, umo: {
            "disabled_plugins": ["astrbot_plugin_short_term_memory_share"] if umo == ALICE else [],
        }
    request = await chat(plugin, incoming("bob"))
    assert len(request.extra_user_content_parts) == 1
    plugin.summaries[0] = replace(plugin.summaries[0], closed=0)
    plugin.expire()
    assert not plugin.summaries
    await asyncio.wait_for(plugin.jobs.join(), 1)
    assert plugin.put_kv_data.await_args.args[1] == []


@pytest.mark.asyncio
async def test_scope_selection_and_exclusion(plugin):
    plugin.config["private_chats"] = [ALICE]
    await chat(plugin, incoming("bob"))
    assert not plugin.chats
    plugin.config["excluded_chats"] = [ALICE]
    await chat(plugin, incoming("alice"))
    assert not plugin.chats
    assert plugin.jobs.empty()


def test_summary_accepts_natural_language_without_requiring_json():
    assert parse_summary(SUMMARY) == SUMMARY
    assert parse_summary(json.dumps({"summary": SUMMARY})) == SUMMARY
    assert parse_summary(f"```text\n{SUMMARY}\n```") == SUMMARY
    assert not parse_summary("无。")


@pytest.mark.asyncio
async def test_cross_platform_default_and_account_only_mode(plugin):
    await plugin.initialize()
    await chat(plugin, incoming("alice"))
    finish_idle(plugin, ALICE)
    await asyncio.wait_for(plugin.jobs.join(), 1)

    plugin.config["across_platforms"] = False
    request = await chat(plugin, incoming("bob", platform="another"))
    assert len(request.extra_user_content_parts) == 1
    plugin.config["across_platforms"] = True
    request = await chat(plugin, incoming("carol", platform="another"))
    assert SUMMARY in request.extra_user_content_parts[-1].text


@pytest.mark.asyncio
async def test_reload_retains_current_format_and_skips_legacy_private_summaries(plugin):
    await plugin.initialize()
    await chat(plugin, incoming("alice"))
    finish_idle(plugin, ALICE)
    await asyncio.wait_for(plugin.jobs.join(), 1)
    rows = plugin.put_kv_data.await_args.args[1]
    same_day = time.time() - 13 * 3600
    rows[0]["closed"] = same_day
    rows.append(rows[0] | {"closed": time.time() - 25 * 3600})
    rows.append({key: value for key, value in rows[0].items() if key != "format"})

    restored = ShortTermMemoryShare(plugin.context, {})
    restored.get_kv_data = AsyncMock(return_value=rows)
    restored.put_kv_data = AsyncMock()
    await restored.initialize()
    try:
        assert [summary.closed for summary in restored.summaries] == [same_day]
        request = await chat(
            plugin=restored,
            event=incoming("bob"),
            updated_at=time.time(),
            history='[{"role":"user"}]',
        )
        assert SUMMARY in request.extra_user_content_parts[-1].text
        request = await chat(plugin=restored, event=incoming("carol"))
        assert SUMMARY in request.extra_user_content_parts[-1].text
    finally:
        await restored.terminate()


@pytest.mark.asyncio
async def test_old_relevant_summary_survives_new_chat_from_the_same_contact(plugin):
    await plugin.initialize()
    for text in (SUMMARY, "我发现冷泡茶也能用乌龙。", "我试了周末去散步。"):
        plugin.context.llm_generate.return_value = LLMResponse("assistant", text)
        await chat(plugin, incoming("alice"))
        finish_idle(plugin, ALICE)
        await asyncio.wait_for(plugin.jobs.join(), 1)

    assert len(plugin.summaries) == 3
    assert all(isinstance(item, Summary) for item in plugin.summaries)
    request = await chat(plugin, incoming("bob", "哪里能看到流星雨？"))
    assert SUMMARY in request.extra_user_content_parts[-1].text
    assert "冷泡茶" not in request.extra_user_content_parts[-1].text


@pytest.mark.asyncio
async def test_new_conversation_closes_previous_segment(plugin):
    await chat(plugin, incoming("alice", "上轮在聊摄影。"), cid="old")
    assert plugin.jobs.empty()
    await chat(plugin, incoming("alice", "现在换个话题。"), cid="new")
    job = plugin.jobs.get_nowait()
    assert "上轮在聊摄影" in job.dialogue
    assert "现在换个话题" not in job.dialogue


@pytest.mark.asyncio
async def test_small_talk_leaves_memory_unused_until_asked_about_recent_activity(plugin):
    await plugin.initialize()
    await chat(plugin, incoming("alice"))
    finish_idle(plugin, ALICE)
    await asyncio.wait_for(plugin.jobs.join(), 1)
    greeting = await chat(plugin, incoming("bob", "你好，吃饭了吗？"))
    assert len(greeting.extra_user_content_parts) == 1
    update = await chat(plugin, incoming("bob", "你这几天在忙什么？"))
    assert SUMMARY in update.extra_user_content_parts[-1].text
