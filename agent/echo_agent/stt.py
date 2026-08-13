"""faster-whisper as a LiveKit Agents STT adapter.

Non-streaming: AgentSession wraps it in a VAD-based StreamAdapter, so Whisper
runs once per detected utterance. The audio buffer is packed into an in-memory
WAV and handed to faster-whisper, which does its own decode/resample — no
manual resampling code to get wrong.
"""

import asyncio
import io
import wave

from livekit import rtc
from livekit.agents import stt
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import AudioBuffer

from . import config


def _buffer_to_wav_bytes(buffer: AudioBuffer) -> bytes:
    frames = [buffer] if isinstance(buffer, rtc.AudioFrame) else list(buffer)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(frames[0].num_channels)
        w.setsampwidth(2)  # 16-bit PCM
        w.setframerate(frames[0].sample_rate)
        for f in frames:
            w.writeframes(f.data.tobytes())
    return out.getvalue()


class FasterWhisperSTT(stt.STT):
    def __init__(self, model) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=False, interim_results=False)
        )
        self._model = model

    def _transcribe_sync(self, wav_bytes: bytes, language: str | None) -> str:
        segments, _info = self._model.transcribe(
            io.BytesIO(wav_bytes),
            language=language,
            beam_size=1,  # greedy: latency is the product
            vad_filter=False,  # endpointing already done by Silero upstream
        )
        # segments is a generator — consume it here, inside the worker thread
        return "".join(seg.text for seg in segments).strip()

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        lang = language if isinstance(language, str) else config.WHISPER_LANGUAGE
        wav_bytes = _buffer_to_wav_bytes(buffer)
        text = await asyncio.to_thread(self._transcribe_sync, wav_bytes, lang)
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language=lang or "en", text=text)],
        )
