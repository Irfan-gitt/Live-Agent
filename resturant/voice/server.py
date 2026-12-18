"""Run with python -m uvicorn resturant.voice.server:app --port 8000."""

import asyncio
import logging
import os
import re
import sys
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessageChunk
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    InputAudioRawFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.audio.vad_processor import VADProcessor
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

from resturant.main import new_agent
from resturant.voice.models import load_recognizer
from resurant_api.main import app
from resurant_api.rag import search_menu

log = logging.getLogger(__name__)
peers = SmallWebRTCRequestHandler(ice_servers=[])
calls = set()
phrase_end = re.compile(r"(?<=[.!?])\s+|(?<=,)\s+")


@asynccontextmanager
async def lifespan(application):
    key = os.getenv("CARTESIA_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "Set CARTESIA_API_KEY in .env to enable voice calls.")
    application.state.recognizer = await asyncio.to_thread(load_recognizer)
    # Pay the model loading and menu indexing cost before the first call.
    await asyncio.to_thread(search_menu, "menu", 1)
    application.state.speaker = httpx.AsyncClient(
        headers={"Authorization": f"Bearer {key}",
                 "Cartesia-Version": "2026-08-14"},
        timeout=20,
    )
    try:
        yield
    finally:
        await peers.close()
        for call in calls:
            call.cancel()
        await asyncio.gather(*calls, return_exceptions=True)
        await application.state.speaker.aclose()


router = APIRouter(lifespan=lifespan)


class VoiceCall(FrameProcessor):
    def __init__(self, peer, recognizer, speaker):
        super().__init__()
        self.peer = peer
        self.recognizer = recognizer
        self.speaker = speaker
        self.agent = new_agent()
        self.config = {"configurable": {
            "thread_id": peer.pc_id, "voice": True}}
        # Retain quiet opening words while Silero confirms speech (20 ms per frame).
        self.preroll = deque(maxlen=60)
        self.stream = None
        self.partial = ""
        self.reply = None

    def send(self, event, text=""):
        self.peer.send_app_message({"type": event, "text": text})

    def decode(self, audio, final=False):
        samples = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768
        self.stream.accept_waveform(16000, samples)
        if final:
            self.stream.input_finished()
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        return self.recognizer.get_result(self.stream).strip()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            await self.stop_reply()
            await self.broadcast_interruption()
            self.send("listening")
            self.stream = self.recognizer.create_stream()
            self.partial = ""
            await asyncio.to_thread(self.decode, b"".join(self.preroll))
            self.preroll.clear()
        elif isinstance(frame, InputAudioRawFrame):
            if self.stream is None:
                self.preroll.append(frame.audio)
            else:
                text = await asyncio.to_thread(self.decode, frame.audio)
                if text and text != self.partial:
                    self.partial = text
                    self.send("partial", text)
            return
        elif isinstance(frame, VADUserStoppedSpeakingFrame) and self.stream is not None:
            # Flush the final Zipformer chunk, including its right context.
            text = await asyncio.to_thread(self.decode, bytes(32000), True)
            self.stream = None
            if text:
                self.send("user", text)
                self.reply = asyncio.create_task(self.respond(text))
            else:
                self.send("retry", "I missed that. Please say it again.")
        await self.push_frame(frame, direction)

    async def speak(self, phrases):
        while (phrase := await phrases.get()) is not None:
            text = re.sub(r"(?:₹|INR)\s*(\d+(?:\.\d+)?)", r"\1 rupees", phrase)
            payload = {
                "model_id": "sonic-3.6",
                "voice": os.getenv("CARTESIA_VOICE_ID", "db6b0ed5-d5d3-463d-ae85-518a07d3c2b4"),
                "transcript": text.replace("\u202f", " ").replace("**", ""),
                "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 24000},
            }
            async with self.speaker.stream("POST", "https://api.cartesia.ai/tts/bytes", json=payload) as response:
                response.raise_for_status()
                async for audio in response.aiter_bytes(chunk_size=1920):
                    await self.push_frame(TTSAudioRawFrame(audio, 24000, 1))

    async def respond(self, text):
        phrases = asyncio.Queue()
        pending = ""
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(self.speak(phrases))
                async for chunk, metadata in self.agent.astream(
                    {"messages": [("user", text)]},
                    config=self.config,
                    stream_mode="messages",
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
                    # Wait for whitespace so decimal prices and times stay intact.
                    for boundary in phrase_end.finditer(pending):
                        if (
                            boundary.start() < 25
                            and pending[boundary.start() - 1] == ","
                        ):
                            continue
                        phrases.put_nowait(pending[: boundary.start()].strip())
                        pending = pending[boundary.end():]
                        break
                    if len(pending) > 85 and " " in pending:
                        phrase, pending = pending.rsplit(" ", 1)
                        phrases.put_nowait(phrase.strip())
                if pending.strip():
                    phrases.put_nowait(pending.strip())
                phrases.put_nowait(None)
        except ExceptionGroup as errors:
            log.warning(
                "Voice response failed: %s", type(
                    errors.exceptions[0]).__name__
            )
            self.send(
                "retry", "Reply failed. Check any reservation before retrying.")

    async def stop_reply(self):
        if self.reply:
            self.reply.cancel()
            await asyncio.gather(self.reply, return_exceptions=True)
            self.reply = None

    async def cleanup(self):
        await self.stop_reply()
        await super().cleanup()


async def run_call(peer):
    transport = SmallWebRTCTransport(
        peer, TransportParams(audio_in_enabled=True, audio_out_enabled=True)
    )
    vad = SileroVADAnalyzer(
        params=VADParams(start_secs=0.12, stop_secs=0.55, min_volume=0.35)
    )
    call = VoiceCall(peer, app.state.recognizer, app.state.speaker)
    pipeline = Pipeline(
        [transport.input(), VADProcessor(vad_analyzer=vad), call, transport.output()]
    )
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
