"""All tunables come from env vars (see CLAUDE.md). Defaults favor CPU-only
hardware; set WHISPER_MODEL=large-v3-turbo and WHISPER_COMPUTE=float16 on a GPU."""

import os

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "auto")
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "int8")
# Empty string = autodetect language (slower first pass).
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "en") or None

KOKORO_LANG = os.environ.get("KOKORO_LANG", "a")  # 'a' = American English
KOKORO_VOICE = os.environ.get("KOKORO_VOICE", "af_heart")
KOKORO_SPEED = float(os.environ.get("KOKORO_SPEED", "1.0"))
KOKORO_SAMPLE_RATE = 24_000  # fixed by the Kokoro model
