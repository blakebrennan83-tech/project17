"""CLI harness: pipe a local .wav through the same VAD -> STT -> TTS pipeline
the worker uses, without a browser or LiveKit server, and print stage timings.

Usage: python -m echo_agent.harness input.wav [output.wav]
The echoed speech is written to output.wav (default: <input>.echo.wav).
"""

import asyncio
import logging
import sys
import time
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

from livekit import rtc
from livekit.agents import vad as agents_vad
from livekit.plugins import silero

from . import config, models
from .stt import FasterWhisperSTT
from .tts import segment_to_pcm16

VAD_SAMPLE_RATE = 16_000
FRAME_MS = 20

logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")


def _load_wav_as_frames(path: Path) -> tuple[list[rtc.AudioFrame], float]:
    """Read any wav, downmix to mono, resample to 16kHz, split into 20ms frames."""
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    duration_s = len(audio) / sr
    if sr != VAD_SAMPLE_RATE:
        n_out = int(len(audio) * VAD_SAMPLE_RATE / sr)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio
        )
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)

    samples_per_frame = VAD_SAMPLE_RATE * FRAME_MS // 1000
    frames = []
    for i in range(0, len(pcm) - samples_per_frame + 1, samples_per_frame):
        chunk = pcm[i : i + samples_per_frame]
        frames.append(
            rtc.AudioFrame(
                data=chunk.tobytes(),
                sample_rate=VAD_SAMPLE_RATE,
                num_channels=1,
                samples_per_channel=samples_per_frame,
            )
        )
    return frames, duration_s


async def _detect_endpoint(
    vad: silero.VAD, frames: list[rtc.AudioFrame]
) -> tuple[list[rtc.AudioFrame], float]:
    """Push the whole file through Silero and wait for the end-of-speech event.
    Returns the detected speech frames and the wall time until the endpoint.
    Falls back to the full file if no complete utterance is detected."""
    stream = vad.stream()
    t0 = time.perf_counter()
    for f in frames:
        stream.push_frame(f)
    stream.end_input()

    speech_frames: list[rtc.AudioFrame] = []
    endpoint_wall: float | None = None
    async for ev in stream:
        if ev.type == agents_vad.VADEventType.END_OF_SPEECH:
            endpoint_wall = time.perf_counter() - t0
            speech_frames = list(ev.frames)
            break
    await stream.aclose()

    if endpoint_wall is None:
        print("  (no end-of-speech detected — using the whole file)")
        return frames, time.perf_counter() - t0
    return speech_frames, endpoint_wall


async def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    in_path = Path(sys.argv[1])
    out_path = (
        Path(sys.argv[2]) if len(sys.argv) > 2 else in_path.with_suffix(".echo.wav")
    )
    if not in_path.exists():
        print(f"error: {in_path} not found")
        return 2

    print("loading models (this is the cold start the worker pays once)...")
    t0 = time.perf_counter()
    vad = silero.VAD.load()
    whisper = models.load_whisper()
    kokoro = models.load_kokoro()
    print(f"  models ready in {time.perf_counter() - t0:.1f}s\n")

    frames, duration_s = _load_wav_as_frames(in_path)
    print(f"input: {in_path} ({duration_s:.2f}s audio)")

    # --- VAD endpointing ---
    speech_frames, vad_wall = await _detect_endpoint(vad, frames)

    # --- STT ---
    stt = FasterWhisperSTT(whisper)
    t_stt = time.perf_counter()
    event = await stt.recognize(speech_frames)
    stt_ms = (time.perf_counter() - t_stt) * 1000
    text = event.alternatives[0].text
    print(f'transcript: "{text}"')
    if not text:
        print("nothing transcribed — no echo to synthesize")
        return 1

    # --- TTS ---
    t_tts = time.perf_counter()
    ttfb_ms: float | None = None
    pcm_chunks: list[bytes] = []
    gen = kokoro(text, voice=config.KOKORO_VOICE, speed=config.KOKORO_SPEED)
    sentinel = object()
    while True:
        result = await asyncio.to_thread(next, gen, sentinel)
        if result is sentinel:
            break
        if result.audio is None:
            continue
        pcm_chunks.append(segment_to_pcm16(result.audio))
        if ttfb_ms is None:
            ttfb_ms = (time.perf_counter() - t_tts) * 1000
    tts_total_ms = (time.perf_counter() - t_tts) * 1000

    pcm = b"".join(pcm_chunks)
    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(config.KOKORO_SAMPLE_RATE)
        w.writeframes(pcm)
    echo_s = len(pcm) / 2 / config.KOKORO_SAMPLE_RATE

    print("\nstage timings:")
    print(f"  vad_endpoint    : {vad_wall * 1000:7.0f} ms  (compute, faster than realtime)")
    print(f"  stt_final       : {stt_ms:7.0f} ms")
    print(f"  tts_first_chunk : {ttfb_ms:7.0f} ms")
    print(f"  tts_total       : {tts_total_ms:7.0f} ms  ({echo_s:.1f}s of speech)")
    print(f"\necho written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
