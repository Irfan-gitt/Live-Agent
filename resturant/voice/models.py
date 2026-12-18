"""Per-call Cartesia audio streams. The API key stays on the server."""

import asyncio
import base64
import json
import os
import re
from contextlib import suppress
from uuid import uuid4

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

STT_URL = (
    "wss://api.cartesia.ai/stt/turns/websocket"
    "?model=ink-2&encoding=pcm_s16le&sample_rate=16000"
)
TTS_URL = "wss://api.cartesia.ai/tts/websocket"


async def open_stream(url):
    return await connect(
        url,
        additional_headers={
            "Authorization": "Bearer " + os.environ["CARTESIA_API_KEY"].strip(),
            "Cartesia-Version": "2026-08-14",
        },
        open_timeout=8,
        close_timeout=2,
        compression=None,
    )


class Speaker:
    def __init__(self):
        self.socket = None
        self.connecting = None

    def warm_up(self):
        if self.socket is not None and self.socket.close_code is None:
            return
        if self.connecting is None:
            self.connecting = asyncio.create_task(open_stream(TTS_URL))

    async def close(self):
        if self.connecting:
            self.connecting.cancel()
            (result,) = await asyncio.gather(self.connecting, return_exceptions=True)
            if not isinstance(result, BaseException):
                await result.close()
        if self.socket:
            await self.socket.close()

    async def stream(self, words, play):
        self.warm_up()
        if self.connecting:
            try:
                self.socket = await self.connecting
            finally:
                self.connecting = None
        socket = self.socket
        context = uuid4().hex
        config = {
            "context_id": context,
            "model_id": "sonic-3.6",
            "voice": os.getenv(
                "CARTESIA_VOICE_ID", "db6b0ed5-d5d3-463d-ae85-518a07d3c2b4"
            ),
            "output_format": {
                "container": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": 24000,
            },
        }

        async def receive():
            while True:
                async with asyncio.timeout(20):
                    event = json.loads(await socket.recv())
                if event.get("context_id", context) != context:
                    continue  # Late audio from an interrupted reply.
                if event["type"] == "chunk":
                    await play(base64.b64decode(event["data"]))
                elif event["type"] == "done":
                    return
                elif event["type"] == "error":
                    raise RuntimeError("Cartesia synthesis failed")

        sent = False
        finished = False
        try:
            async with asyncio.TaskGroup() as group:
                async for text in words:
                    text = re.sub(r"(?:₹|INR)\s*(\d+(?:\.\d+)?)", r"\1 rupees", text)
                    text = text.replace("\u202f", " ").replace("**", "")
                    if not text.strip():
                        continue
                    if not sent:
                        group.create_task(receive())
                    await socket.send(
                        json.dumps({**config, "transcript": text, "continue": True})
                    )
                    sent = True
                if sent:
                    await socket.send(
                        json.dumps({**config, "transcript": "", "continue": False})
                    )
            finished = True
        finally:
            if sent and not finished:
                with suppress(ConnectionClosed):
                    await socket.send(
                        json.dumps({"context_id": context, "cancel": True})
                    )
