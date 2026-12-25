"""Run with uvicorn resturant.voice.server:app from the project root."""

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pipecat.frames.frames import (
    InputAudioRawFrame,
    OutputTransportMessageUrgentFrame,
    TTSAudioRawFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.workers.runner import WorkerRunner

project_root = str(Path(__file__).resolve().parents[2])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from resturant.fallback import SpeechFallback
from resturant.main import new_agent
from resturant.voice.rooms import CALL_SECONDS, private_room
from resurant_api.booking_access import browser_session, current_session
from resurant_api.main import app

log = logging.getLogger(__name__)
calls = set()


@asynccontextmanager
async def lifespan(application):
    try:
        yield
    finally:
        pending = list(calls)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


router = APIRouter(lifespan=lifespan)


class VoiceCall(FrameProcessor):
    def __init__(self, session):
        super().__init__()
        self.session = session
        self.receiving = False
        self.messages = asyncio.Queue()
        self.agent = new_agent()
        self.config = {"configurable": {"thread_id": uuid4().hex, "voice": True}}
        self.reply = None
        self.speech = SpeechFallback(self.send)

    def send(self, event, text=""):
        self.messages.put_nowait({"type": event, "text": text})

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, InputAudioRawFrame):
            await self.push_frame(frame, direction)
            return
        if not self.receiving:
            self.receiving = True
            self.send("ready")
            log.info("Voice pipeline received its first microphone frame")
        await self.speech.receive(frame.audio, self.on_event)

    async def on_event(self, kind, text="", audio=None):
        if kind == "turn.start":
            self.speech.warm_up()
            await self.stop_reply()
            await self.broadcast_interruption()
            await self.push_frame(UserStartedSpeakingFrame())
            self.send("listening")
        elif kind == "turn.update" and text:
            self.send("partial", text)
        elif kind == "turn.end":
            await self.push_frame(UserStoppedSpeakingFrame())
            if audio is not None:
                self.reply = asyncio.create_task(self.transcribe_and_reply(audio))
            elif text:
                self.send("user", text)
                self.reply = asyncio.create_task(self.respond(text))
            else:
                self.send("retry", "Listening...")

    async def transcribe_and_reply(self, audio):
        try:
            text = await self.speech.transcribe(audio)
        except (OSError, RuntimeError, ValueError, KeyError, ImportError):
            self.send(
                "retry", "Speech recognition is unavailable. Please try again later."
            )
            return
        if text:
            self.send("user", text)
            await self.respond(text)
        else:
            self.send("retry", "Please repeat that.")

    async def respond(self, text):
        # A speech retry must never run the graph again.
        token = current_session.set(self.session)
        try:
            result = await self.agent.ainvoke(
                {"messages": [("user", text)]}, config=self.config
            )
        except (RuntimeError, ValueError, KeyError, OSError) as error:
            log.warning("Agent turn failed: %s", type(error).__name__)
            self.send(
                "retry", "Reply unavailable. Check any reservation before retrying."
            )
            return
        finally:
            current_session.reset(token)
        reply = result["messages"][-1].text
        self.send("token", reply)
        await self.speech.speak(reply, self.play)

    async def play(self, audio, rate):
        await self.push_frame(TTSAudioRawFrame(audio, rate, 1))

    async def stop_reply(self):
        if self.reply:
            self.reply.cancel()
            await asyncio.gather(self.reply, return_exceptions=True)
            self.reply = None

    async def cleanup(self):
        await self.stop_reply()
        await self.speech.close()
        await super().cleanup()


async def run_call(url, bot_token, guest_token, session, credentials):
    transport = DailyTransport(
        url,
        bot_token,
        "Reception",
        DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_user_tracks=True,
            video_in_enabled=False,
            video_out_enabled=False,
        ),
    )
    call = VoiceCall(session)
    output = transport.output()
    worker = PipelineWorker(
        Pipeline([transport.input(), call, output]),
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
        enable_rtvi=False,
        enable_turn_tracking=False,
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    guest_present = asyncio.Event()

    @transport.event_handler("on_joined")
    async def joined(transport, data):
        if not credentials.done():
            credentials.set_result(
                {
                    "url": url,
                    "token": guest_token,
                    "botId": data["participants"]["local"]["id"],
                }
            )

    @transport.event_handler("on_participant_joined")
    async def connected(transport, participant):
        guest_present.set()

    @transport.event_handler("on_participant_left")
    async def disconnected(transport, participant, reason):
        await worker.cancel()

    @transport.event_handler("on_error")
    async def failed(transport, error):
        if "account-missing-payment-method" in str(error):
            log.error(
                "Daily refused the bot connection. Check the Daily account payment method."
            )
        if not credentials.done():
            credentials.set_exception(
                HTTPException(
                    502, "Reception could not join Daily. Please contact staff."
                )
            )
        await worker.cancel()

    async def forward():
        while True:
            event = await call.messages.get()
            await output.send_message(OutputTransportMessageUrgentFrame(message=event))

    sender = asyncio.create_task(forward())
    running = asyncio.create_task(runner.run())
    arrival = asyncio.create_task(guest_present.wait())
    try:
        await asyncio.wait(
            [arrival, running], timeout=60, return_when=asyncio.FIRST_COMPLETED
        )
        if guest_present.is_set() or running.done():
            await asyncio.shield(running)
    finally:
        sender.cancel()
        arrival.cancel()
        if not running.done():
            await runner.cancel()
        await asyncio.gather(sender, arrival, running, return_exceptions=True)


async def host_call(session, credentials):
    try:
        async with private_room() as (url, bot, guest):
            async with asyncio.timeout(CALL_SECONDS):
                await run_call(url, bot, guest, session, credentials)
    except httpx.HTTPStatusError as error:
        log.warning("Daily API returned HTTP %s", error.response.status_code)
    except (httpx.HTTPError, KeyError, ValueError, RuntimeError, TimeoutError) as error:
        log.error("Daily call failed (%s)", type(error).__name__)
    finally:
        if not credentials.done():
            credentials.set_exception(
                HTTPException(
                    502, "Could not start the Daily call. Check server configuration."
                )
            )


@router.get("/", include_in_schema=False)
async def phone():
    return FileResponse(
        Path(__file__).with_name("index.html"), headers={"Cache-Control": "no-cache"}
    )


@router.post("/api/call")
async def start_call(request: Request, session: str = Depends(browser_session)):
    origin = request.headers.get("origin")
    host = request.headers.get("host")
    if (
        origin not in (f"https://{host}", f"http://{host}")
        or request.headers.get("x-voice-call") != "1"
    ):
        raise HTTPException(403, "Start the call from the reception page.")
    if not os.getenv("DAILY_API_KEY", "").strip():
        raise HTTPException(503, "Daily is not configured.")
    if calls:
        raise HTTPException(
            409, "Reception is on another call. Please try again shortly."
        )
    credentials = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(host_call(session, credentials))
    calls.add(task)
    task.add_done_callback(calls.discard)
    try:
        return await asyncio.wait_for(credentials, timeout=40)
    except TimeoutError:
        task.cancel()
        raise HTTPException(504, "Daily took too long to connect.") from None
    except asyncio.CancelledError:
        task.cancel()
        raise


app.include_router(router)
