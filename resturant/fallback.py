"""Chat, transcription and speech synthesis provider selection and fallbacks."""

import asyncio
import io
import json
import logging
import os
import wave
from collections import deque
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import monotonic

import groq
import httpx
import openai
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

log = logging.getLogger(__name__)


def providers():
    options = {"temperature": 0, "timeout": 7, "max_retries": 0, "streaming": True}
    groq_key = os.getenv("GROQ_API_KEY_1") or os.getenv("GROQ_API_KEY")
    if groq_key:
        yield (
            "groq",
            ChatGroq(
                model="openai/gpt-oss-120b",
                api_key=groq_key,
                reasoning_effort="low",
                **options,
            ),
        )
    if os.getenv("OPENROUTER_API_KEY1"):
        yield (
            "openrouter",
            ChatOpenAI(
                model="openai/gpt-oss-120b",
                base_url="https://openrouter.ai/api/v1",
                api_key=os.environ["OPENROUTER_API_KEY1"],
                **options,
            ),
        )
    if os.getenv("OLLAMA_MODEL"):
        yield (
            "ollama",
            ChatOpenAI(
                model=os.environ["OLLAMA_MODEL"],
                base_url="http://127.0.0.1:11434/v1",
                api_key="ollama",
                **options,
            ),
        )


class Gateway:
    def __init__(self, tools):
        self.models = [(name, model.bind_tools(tools)) for name, model in providers()]
        self.retry_at = {}

    def invoke(self, messages):
        for name, model in self.models:
            if monotonic() < self.retry_at.get(name, 0):
                continue
            try:
                answer = model.invoke(messages, config={"run_name": f"chat-{name}"})
                if not answer.invalid_tool_calls and (
                    answer.tool_calls or answer.text.strip()
                ):
                    return answer
            except (
                groq.APIError,
                openai.APIError,
                httpx.HTTPError,
                TimeoutError,
                ValueError,
            ) as exc:
                log.warning("Chat provider %s failed (%s)", name, type(exc).__name__)
                self.retry_at[name] = monotonic() + 30
        return None


ROOT = Path(__file__).resolve().parents[1] / "data" / "voice"
voice_lock = Lock()


@lru_cache(maxsize=1)
def recognizer():
    import sherpa_onnx

    folder = ROOT / "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"
    if not (folder / "encoder.onnx").exists():
        raise FileNotFoundError("Local speech recognition model unavailable")
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(folder / "tokens.txt"),
        encoder=str(folder / "encoder.onnx"),
        decoder=str(folder / "decoder.onnx"),
        joiner=str(folder / "joiner.onnx"),
        num_threads=2,
    )


def local_transcript(audio):
    import numpy as np

    model = recognizer()
    stream = model.create_stream()
    samples = np.frombuffer(audio + bytes(32000), dtype="<i2").astype(np.float32)
    stream.accept_waveform(16000, samples / 32768)
    stream.input_finished()
    while model.is_ready(stream):
        model.decode_stream(stream)
    return model.get_result(stream).strip()


@lru_cache(maxsize=1)
def piper():
    import sherpa_onnx as sherpa

    folder = ROOT / "vits-piper-en_US-lessac-medium"
    model = folder / "en_US-lessac-medium.onnx"
    if not model.exists():
        raise FileNotFoundError("Local speaker unavailable")
    voice = sherpa.OfflineTtsVitsModelConfig(
        model=str(model),
        tokens=str(folder / "tokens.txt"),
        data_dir=str(folder / "espeak-ng-data"),
    )
    return sherpa.OfflineTts(
        sherpa.OfflineTtsConfig(
            model=sherpa.OfflineTtsModelConfig(vits=voice, num_threads=2)
        )
    )


def local_speech(text):
    import numpy as np

    with voice_lock:
        audio = piper().generate(text)
    pcm = np.clip(np.asarray(audio.samples) * 32767, -32768, 32767)
    return pcm.astype("<i2").tobytes(), audio.sample_rate


class SpeechFallback:
    def __init__(self, send):
        from resturant.voice.models import Speaker

        self.send = send
        self.speaker = Speaker()
        self.listener = None
        self.recognizer = None
        self.local_turns = not os.getenv("CARTESIA_API_KEY")
        self.backup_voice = self.local_turns
        self.vad = None
        self.frames = deque(maxlen=25)
        self.speaking = False
        self.key = os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY_1")
        self.failed = set()

    async def feed(self, frame):
        from pipecat.audio.vad.silero import SileroVADAnalyzer
        from pipecat.audio.vad.vad_analyzer import VADParams, VADState

        if self.vad is None:
            self.vad = SileroVADAnalyzer(
                params=VADParams(stop_secs=0.5, min_volume=0.35)
            )
            self.vad.set_sample_rate(16000)
        state = await self.vad.analyze_audio(frame)
        self.frames.append(frame)
        if not self.speaking and state == VADState.SPEAKING:
            self.speaking = True
            self.frames = deque(self.frames)
            return "start", None
        if self.speaking and (state == VADState.QUIET or len(self.frames) >= 1500):
            audio = b"".join(self.frames)
            self.frames = deque(maxlen=25)
            self.speaking = False
            return "end", audio
        return None, None

    async def request(self, route, **kwargs):
        if self.key and route not in self.failed:
            try:
                async with httpx.AsyncClient(timeout=4) as client:
                    result = await client.post(
                        f"https://api.groq.com/openai/v1/audio/{route}",
                        headers={"Authorization": f"Bearer {self.key}"},
                        **kwargs,
                    )
                    result.raise_for_status()
                    return result
            except httpx.HTTPError as exc:
                log.warning("Groq %s unavailable (%s)", route, type(exc).__name__)
                self.failed.add(route)
        return None

    async def transcribe(self, audio):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(audio)
        result = await self.request(
            "transcriptions",
            data={"model": "whisper-large-v3-turbo", "language": "en"},
            files={"file": ("speech.wav", buffer.getvalue(), "audio/wav")},
        )
        if result:
            try:
                text = result.json().get("text")
                if isinstance(text, str) and text.strip():
                    return text.strip()
            except ValueError:
                log.warning("Invalid transcription response.")
        if os.getenv("RENDER"):
            raise RuntimeError("Cloud recognition unavailable")
        return await asyncio.to_thread(local_transcript, audio)

    async def synthesize(self, text):
        result = await self.request(
            "speech",
            json={
                "model": "canopylabs/orpheus-v1-english",
                "voice": "troy",
                "input": text,
                "response_format": "wav",
            },
        )
        if result:
            try:
                with wave.open(io.BytesIO(result.content)) as audio:
                    if audio.getnchannels() == 1 and audio.getsampwidth() == 2:
                        return audio.readframes(
                            audio.getnframes()
                        ), audio.getframerate()
            except (wave.Error, EOFError):
                pass
        if os.getenv("RENDER"):
            raise RuntimeError("Cloud synthesis unavailable")
        return await asyncio.to_thread(local_speech, text)

    def warm_up(self):
        if not self.backup_voice:
            self.speaker.warm_up()

    async def receive(self, audio, on_event):
        from websockets.exceptions import WebSocketException

        from resturant.voice.models import STT_URL, open_stream

        if not self.local_turns:
            try:
                if self.listener is None or self.listener.done():
                    self.recognizer = await open_stream(STT_URL)
                    self.listener = asyncio.create_task(
                        self.listen(self.recognizer, on_event)
                    )
                await self.recognizer.send(audio)
                return
            except (OSError, WebSocketException) as error:
                self.recognition_error(error)
        event, samples = await self.feed(audio)
        if event == "start":
            await on_event("turn.start")
        elif event == "end":
            await on_event("turn.end", audio=samples)

    async def listen(self, socket, on_event):
        from websockets.exceptions import WebSocketException

        try:
            while True:
                event = json.loads(await socket.recv())
                if event["type"] == "error":
                    raise WebSocketException("Cartesia transcription failed")
                await on_event(event["type"], event.get("transcript", "").strip())
        except (OSError, WebSocketException) as error:
            self.recognition_error(error)
        finally:
            await socket.close()

    def recognition_error(self, error):
        if self.local_turns:
            return
        self.local_turns = True
        log.warning("Switching speech recognition: %s", type(error).__name__)
        self.send(
            "retry", "Speech service switched. Please repeat any unfinished request."
        )

    async def speak(self, reply, output):
        from websockets.exceptions import WebSocketException

        started = False

        async def play(audio, rate=24000):
            nonlocal started
            await output(audio, rate)
            started = True

        if not self.backup_voice:
            try:
                await self.speaker.stream(reply, play)
                return
            except (
                OSError,
                WebSocketException,
                RuntimeError,
                ValueError,
                TimeoutError,
            ) as error:
                log.warning("Switching speech synthesis: %s", type(error).__name__)
                self.backup_voice = True
                if started:
                    self.send(
                        "retry",
                        "Audio interrupted. The full response is in the transcript.",
                    )
                    return
        try:
            await play(*await self.synthesize(reply))
        except (OSError, RuntimeError, ImportError, ValueError):
            self.send("retry", "Audio unavailable. See the response in the transcript.")

    async def close(self):
        if self.listener:
            self.listener.cancel()
            await asyncio.gather(self.listener, return_exceptions=True)
        await self.speaker.close()
        if self.vad:
            await self.vad.cleanup()
