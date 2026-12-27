"""Offline integration tests. No real rooms, microphone, provider keys or bookings."""

import asyncio
import time
from unittest.mock import AsyncMock

import jwt
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from resturant.voice import rooms, server
from resurant_api import main as api
from resurant_api import rag
from resurant_api.booking_access import current_session


@pytest.fixture
def livekit(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DATABASE", tmp_path / "calls.db")
    monkeypatch.setenv("LIVEKIT_URL", "wss://test.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "test-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "test-secret-" * 4)
    client = AsyncMock()
    client.__aenter__.return_value = client
    monkeypatch.setattr(rooms.api, "LiveKitAPI", lambda: client)
    return client.room


HEADERS = {"Origin": "https://testserver", "X-Voice-Call": "1"}


def test_private_call(monkeypatch, livekit):
    seen = []

    async def fake_call(url, name, bot, guest, session, credentials):
        seen.append((session, bot))
        credentials.set_result({"url": url, "token": guest, "botId": rooms.BOT})
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "run_call", fake_call)
    with TestClient(server.app, base_url="https://testserver") as browser:
        assert browser.post("/api/call").status_code == 403
        result = browser.post("/api/call", headers=HEADERS)
        assert result.status_code == 200
        session, bot = seen[0]
        assert session == browser.cookies["__Host-booking_session"]
        assert bot not in result.text and "test-secret" not in result.text
        assert "no-store" in result.headers["cache-control"]
        assert browser.post("/api/call", headers=HEADERS).status_code == 409
    room = livekit.create_room.await_args.args[0]
    assert room.max_participants == 2
    assert room.empty_timeout == 60
    for token, identity in [(result.json()["token"], rooms.GUEST), (bot, rooms.BOT)]:
        claims = jwt.decode(token, "test-secret-" * 4, algorithms=["HS256"])
        assert claims["sub"] == identity
        assert time.time() < claims["exp"] <= time.time() + 91
        grants = claims["video"]
        assert grants["room"] == room.name and grants["roomJoin"]
        assert not grants.get("roomAdmin") and not grants.get("agent")
        assert grants["canPublishSources"] == ["microphone"]
        assert grants["canPublishData"] == (identity == rooms.BOT)
    assert livekit.delete_room.await_args.args[0].room == room.name
    assert not server.calls


def test_join_failure_cleans_up(livekit, monkeypatch):
    monkeypatch.setattr(
        server, "run_call", AsyncMock(side_effect=RuntimeError("failed"))
    )
    with TestClient(server.app, base_url="https://testserver") as browser:
        assert browser.post("/api/call", headers=HEADERS).status_code == 502
    livekit.delete_room.assert_awaited_once()
    assert not server.calls


def test_missing_credentials(monkeypatch, livekit):
    monkeypatch.delenv("LIVEKIT_API_SECRET")
    with TestClient(server.app, base_url="https://testserver") as browser:
        assert browser.post("/api/call", headers=HEADERS).status_code == 503
    livekit.create_room.assert_not_awaited()


def test_voice_session_and_interruption():
    async def exercise():
        call = server.VoiceCall("private-session")

        async def answer(*args, **kwargs):
            assert current_session.get() == "private-session"
            return {"messages": [AIMessage(content="Hello")]}

        call.agent.ainvoke = answer

        async def synthesize(text, play):
            await play(bytes(970), 24000)

        call.speech.speak = AsyncMock(side_effect=synthesize)
        call.speech.warm_up = lambda: None
        call.broadcast_interruption = AsyncMock()
        call.push_frame = AsyncMock()
        await call.respond("Hi")
        assert current_session.get() is None
        call.speech.speak.assert_awaited_once_with("Hello", call.play)
        assert [type(item.args[0]) for item in call.push_frame.await_args_list] == [
            server.TTSStartedFrame,
            server.TTSAudioRawFrame,
            server.TTSStoppedFrame,
        ]
        assert call.messages.get_nowait() == {"type": "token", "text": "Hello"}
        call.reply = task = asyncio.create_task(asyncio.sleep(60))
        await call.on_event("turn.start")
        await call.on_event("turn.end")
        assert not task.done()
        call.broadcast_interruption.assert_not_awaited()
        await call.on_event("turn.start")
        await call.on_event("turn.update", "wait")
        await call.on_event("turn.update", "wait please")
        assert task.cancelled()
        call.broadcast_interruption.assert_awaited_once()
        await call.speech.close()

    asyncio.run(exercise())


def test_render_menu(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setattr(rag, "models", lambda: pytest.fail("Heavy models loaded"))
    name = rag.search_menu("")[0]["name"]
    assert rag.search_menu(name)[0]["name"] == name
