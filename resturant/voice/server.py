"""Run the combined app on 8000, or use --port 8001 when the API already runs on 8000.

From the project root,watch the agent, its tools and the API with:
python -m uvicorn resturant.voice.server:app --reload --reload-dir resturant --reload-dir resurant_api
"""

from resurant_api.rag import search_menu
from resurant_api.main import app
from resturant.voice.models import STT_URL, Speaker, open_stream
from resturant.main import new_agent
import asyncio
import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessageChunk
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
from websockets.exceptions import WebSocketException

# Uvicorn can import this as server:app from inside resturant/voice.
project_root = str(Path(__file__).resolve().parents[2])
if project_root not in sys.path:
    sys.path.insert(0, project_root)


log = logging.getLogger(__name__)
peers = SmallWebRTCRequestHandler(ice_servers=[])
calls = set()


@asynccontextmanager
async def lifespan(application):
    key = os.getenv("CARTESIA_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "Set CARTESIA_API_KEY in .env to enable voice calls.")
    # Pay the model loading and menu indexing cost before the first call.
    await asyncio.to_thread(search_menu, "menu", 1)
    try:
        yield
    finally:
        await peers.close()
        for call in calls:
            call.cancel()
        await asyncio.gather(*calls, return_exceptions=True)


router = APIRouter(lifespan=lifespan)


class VoiceCall(FrameProcessor):
    def __init__(self, peer):
        super().__init__()
        self.peer = peer
        self.agent = new_agent()
        self.config = {"configurable": {
            "thread_id": peer.pc_id, "voice": True}}
        self.speaker = Speaker()
        self.listener = None
        self.reply = None
        self.recognizer = None
        self.retry_after = 0

    def send(self, event, text=""):
        self.peer.send_app_message({"type": event, "text": text})

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, InputAudioRawFrame):
            await self.push_frame(frame, direction)
            return
        if asyncio.get_running_loop().time() < self.retry_after:
            return
        try:
            if self.listener is None or self.listener.done():
                self.recognizer = await open_stream(STT_URL)
                self.listener = asyncio.create_task(
                    self.listen(self.recognizer))
            await self.recognizer.send(frame.audio)
        except (OSError, WebSocketException) as error:
            self.recognition_error(error)

    def recognition_error(self, error):
        log.warning("Speech connection lost: %s", type(error).__name__)
        self.send(
            "retry", "Reconnecting speech recognition. Please repeat your last request."
        )
        self.retry_after = asyncio.get_running_loop().time() + 1

    async def listen(self, socket):
        try:
            while True:
                event = json.loads(await socket.recv())
                kind = event["type"]
                text = event.get("transcript", "").strip()
                if kind == "turn.start":
                    self.speaker.warm_up()
                    await self.stop_reply()
                    await self.broadcast_interruption()
                    await self.push_frame(UserStartedSpeakingFrame())
                    self.send("listening")
                elif kind == "turn.update" and text:
                    self.send("partial", text)
                elif kind == "turn.end":
                    await self.push_frame(UserStoppedSpeakingFrame())
                    if text:
                        self.send("user", text)
                        self.reply = asyncio.create_task(self.respond(text))
                    else:
                        self.send("retry", "Listening…")
                elif kind == "error":
                    raise WebSocketException("Cartesia transcription failed")
        except (OSError, WebSocketException) as error:
            self.recognition_error(error)
        finally:
            await socket.close()

    async def words(self, text):
        pending = ""
        async for chunk, metadata in self.agent.astream(
            {"messages": [("user", text)]}, config=self.config, stream_mode="messages"
        ):
            if metadata["langgraph_node"] != "agent" or not isinstance(
                chunk, AIMessageChunk
            ):
                continue
            token = chunk.text
            if not token:
                continue
            self.send("token", token)
            pending += token
            # Preserve word boundaries and spacing across tokens in one speech context.
            split = pending.rfind(" ") + 1
            if split and pending[:split].strip():
                yield pending[:split]
                pending = pending[split:]
        if pending.strip():
            yield pending

    async def play(self, audio):
        await self.push_frame(TTSAudioRawFrame(audio, 24000, 1))

    async def respond(self, text):
        try:
            await self.speaker.stream(self.words(text), self.play)
        except (ExceptionGroup, OSError, WebSocketException) as error:
            log.warning("Voice response failed: %s", type(error).__name__)
            self.send(
                "retry", "Reply failed. Check any reservation before retrying.")

    async def stop_reply(self):
        if self.reply:
            self.reply.cancel()
            await asyncio.gather(self.reply, return_exceptions=True)
            self.reply = None

    async def cleanup(self):
        if self.listener:
            self.listener.cancel()
            await asyncio.gather(self.listener, return_exceptions=True)
        await self.stop_reply()
        await self.speaker.close()
        await super().cleanup()


async def run_call(peer):
    transport = SmallWebRTCTransport(
        peer, TransportParams(audio_in_enabled=True, audio_out_enabled=True)
    )
    call = VoiceCall(peer)
    pipeline = Pipeline([transport.input(), call, transport.output()])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000,
                              audio_out_sample_rate=24000),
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
async def offer(request: SmallWebRTCRequest):
    if request.type != "offer" or request.pc_id:
        raise HTTPException(400, "Expected a new WebRTC offer.")

    async def start(peer):
        task = asyncio.create_task(run_call(peer))
        calls.add(task)
        task.add_done_callback(calls.discard)

    return await peers.handle_web_request(request, start)


app.include_router(router)
