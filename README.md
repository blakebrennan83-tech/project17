# Local voice agent

Self-hosted browser voice assistant: LiveKit for transport, faster-whisper
for STT, Ollama for the LLM, Kokoro for TTS, Qdrant for document retrieval.
Everything runs locally — no cloud APIs.

**Current state: step 2 of the build plan** — infrastructure (step 1) plus an
echo agent that proves the audio path: Silero VAD endpointing →
faster-whisper STT → the transcript spoken straight back through Kokoro.
No LLM, no retrieval yet.

## Quick start

```sh
make up      # generates .env (first run), starts all three services
make health  # verifies LiveKit, Qdrant, and Ollama respond
make down    # stops everything (data volumes are kept)
make logs    # tail service logs
```

## Echo agent (step 2)

```sh
make agent                        # run the worker against LiveKit (dev mode)
make agent-console                # talk to it from this terminal, no browser
make agent-test FILE=hello.wav    # pipe a wav through VAD->STT->TTS, print timings
```

Requires [uv](https://docs.astral.sh/uv/); dependencies install on first run.
Whisper and Kokoro weights download from HuggingFace on first use and are
cached (~500 MB with the default `base` Whisper model). Both models load and
warm at worker startup, so the first turn isn't a cold start.

Every turn prints stage timings to stdout:

```
[turn 1] vad_endpoint->stt_final: 210 ms (3.2s heard) | tts_first_chunk: 95 ms | tts_total: 640 ms (3.4s spoken)
```

The harness (`make agent-test`) runs the same pipeline on a local wav file —
any sample rate/channel count — and writes the echoed speech to
`<input>.echo.wav`.

Model knobs live in `.env` (`WHISPER_MODEL`, `WHISPER_COMPUTE`,
`KOKORO_VOICE`, …). Defaults suit CPU-only machines; on a GPU set
`WHISPER_MODEL=large-v3-turbo`, `WHISPER_COMPUTE=float16`, and remove the
CPU-torch pin in `agent/pyproject.toml` (see comment there).

`make up` creates `.env` from `.env.example` on first run, generating a
random LiveKit API key/secret. `.env` is gitignored — never commit it.

## Services

| Service | Port(s) | Health check |
|---|---|---|
| LiveKit server | 7880 (ws/http), 7881 (RTC/tcp), 7882 (RTC/udp) | `GET /` |
| Qdrant | 6333 (http), 6334 (grpc) | `GET /readyz` |
| Ollama | 11434 | `GET /api/version` |

All ports are configurable in `.env`. Downstream code should read
`LIVEKIT_URL`, `QDRANT_URL`, and `OLLAMA_URL` from the environment.

## Next steps (per build plan)

3. Browser client — minimal React page with push-to-talk
4. Swap echo for the Ollama LLM
5. Document ingestion pipeline (chunk → bge-m3 embed → Qdrant)
6. Wire retrieval into the agent
7. Interruption + open mic
8. Latency pass
