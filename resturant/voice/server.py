"""Run the combined app on 8000, or use --port 8001 when the API already runs on 8000.

From the project root, watch the agent, its tools and the API with:
python -m uvicorn resturant.voice.server:app --reload --reload-dir resturant --reload-dir resurant_api
"""

import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pipecat.frames.frames import (
    InputAudioRawFrame,
    TTSAudioRawFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.workers.runner import WorkerRunner

# Uvicorn can import this as server:app from inside resturant/voice.
project_root = str(Path(__file__).resolve().parents[2])
if project_root not in sys.path:
    sys.path.insert(0, project_root)


from resturant.fallback import SpeechFallback
from resturant.main import new_agent
from resurant_api.booking_access import browser_session, current_session
from resurant_api.main import app
from resurant_api.rag import search_menu

log = logging.getLogger(__name__)
peers = SmallWebRTCRequestHandler(ice_servers=[])
calls = set()


@asynccontextmanager
async def lifespan(application):
    # Accept calls while the menu index warms. RAG serializes concurrent index builds.
    warmup = asyncio.create_task(asyncio.to_thread(search_menu, "menu", 1))
    try:
        yield
    finally:
        warmup.cancel()
        await asyncio.gather(warmup, return_exceptions=True)
        await peers.close()
        for call in calls:
            call.cancel()
        await asyncio.gather(*calls, return_exceptions=True)


router = APIRouter(lifespan=lifespan)


class VoiceCall(FrameProcessor):
    def __init__(self, peer, session):
        super().__init__()
        self.session = session
        self.peer = peer
        self.agent = new_agent()
        self.config = {"configurable": {"thread_id": peer.pc_id, "voice": True}}
        self.reply = None
        self.speech = SpeechFallback(self.send)

    def send(self, event, text=""):
        self.peer.send_app_message({"type": event, "text": text})

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, InputAudioRawFrame):
            await self.push_frame(frame, direction)
            return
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


async def run_call(peer, session):
    transport = SmallWebRTCTransport(
        peer, TransportParams(audio_in_enabled=True, audio_out_enabled=True)
    )
    call = VoiceCall(peer, session)
    pipeline = Pipeline([transport.input(), call, transport.output()])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
        enable_rtvi=False,
        enable_turn_tracking=False,
    )

    @transport.event_handler("on_client_disconnected")
    async def disconnected(transport, client):
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()


@router.get("/", include_in_schema=False)
async def phone():
    return FileResponse(Path(__file__).with_name("index.html"))


@router.post("/api/offer", include_in_schema=False)
async def offer(request: SmallWebRTCRequest, session: str = Depends(browser_session)):
    if request.type != "offer" or request.pc_id:
        raise HTTPException(400, "Expected a new WebRTC offer.")

    async def start(peer):
        task = asyncio.create_task(run_call(peer, session))
        calls.add(task)
        task.add_done_callback(calls.discard)

    return await peers.handle_web_request(request, start)


app.include_router(router)
