"""Kokoro as a LiveKit Agents TTS adapter.

Kokoro's pipeline is a blocking generator that yields audio segment by
segment; each segment is pushed to the emitter as soon as it exists, so
playback (and the tts_first_chunk timing) doesn't wait for full synthesis.
"""

import asyncio

import numpy as np

from livekit.agents import tts, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

from . import config

_SENTINEL = object()


def segment_to_pcm16(audio) -> bytes:
    """Kokoro yields float32 torch tensors (24kHz mono) — convert to s16le."""
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32)
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


class KokoroTTS(tts.TTS):
    def __init__(self, pipeline) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=config.KOKORO_SAMPLE_RATE,
            num_channels=1,
        )
        self._pipeline = pipeline

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> "tts.ChunkedStream":
        return _KokoroChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class _KokoroChunkedStream(tts.ChunkedStream):
    _tts: KokoroTTS

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._tts.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )
        gen = self._tts._pipeline(
            self.input_text,
            voice=config.KOKORO_VOICE,
            speed=config.KOKORO_SPEED,
        )
        # Blocking generator -> pull one segment at a time in a thread so the
        # event loop stays free and chunks stream out as they're synthesized.
        while True:
            result = await asyncio.to_thread(next, gen, _SENTINEL)
            if result is _SENTINEL:
                break
            if result.audio is None:
                continue
            output_emitter.push(segment_to_pcm16(result.audio))
        output_emitter.flush()
