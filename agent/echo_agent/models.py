"""Model loading, shared by the worker and the CLI harness.

Both models are loaded (and warmed with a tiny inference) up front so the
first real turn doesn't pay cold-start cost — see "Cold starts" in the spec.
"""

import logging
import time

import numpy as np

from . import config

logger = logging.getLogger("echo-agent")


def load_whisper():
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    model = WhisperModel(
        config.WHISPER_MODEL,
        device=config.WHISPER_DEVICE,
        compute_type=config.WHISPER_COMPUTE,
    )
    # Warm up on 0.5s of silence so the first real request doesn't hit
    # lazy kernel/model initialization.
    warm = np.zeros(8000, dtype=np.float32)
    segments, _ = model.transcribe(warm, language=config.WHISPER_LANGUAGE or "en")
    for _ in segments:
        pass
    logger.info(
        "whisper '%s' loaded+warmed in %.1fs (device=%s, compute=%s)",
        config.WHISPER_MODEL,
        time.perf_counter() - t0,
        config.WHISPER_DEVICE,
        config.WHISPER_COMPUTE,
    )
    return model


def load_kokoro():
    from kokoro import KPipeline

    t0 = time.perf_counter()
    pipeline = KPipeline(lang_code=config.KOKORO_LANG, repo_id="hexgrad/Kokoro-82M")
    # Warm up: forces the voice pack download and first-inference setup now.
    for _ in pipeline("Ready.", voice=config.KOKORO_VOICE, speed=config.KOKORO_SPEED):
        pass
    logger.info(
        "kokoro loaded+warmed in %.1fs (voice=%s)",
        time.perf_counter() - t0,
        config.KOKORO_VOICE,
    )
    return pipeline
