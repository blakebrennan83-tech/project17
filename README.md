# Local voice agent

Self-hosted browser voice assistant: LiveKit for transport, faster-whisper
for STT, Ollama for the LLM, Kokoro for TTS, Qdrant for document retrieval.
Everything runs locally — no cloud APIs.

**Current state: step 1 of the build plan** — infrastructure skeleton only
(LiveKit server, Qdrant, Ollama via Docker Compose). No agent code yet.

## Quick start

```sh
make up      # generates .env (first run), starts all three services
make health  # verifies LiveKit, Qdrant, and Ollama respond
make down    # stops everything (data volumes are kept)
make logs    # tail service logs
```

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

2. Echo agent — LiveKit Agents worker, proves the audio path
3. Browser client — minimal React page with push-to-talk
4. Swap echo for the Ollama LLM
5. Document ingestion pipeline (chunk → bge-m3 embed → Qdrant)
6. Wire retrieval into the agent
7. Interruption + open mic
8. Latency pass
