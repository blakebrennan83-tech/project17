SHELL := /bin/bash
COMPOSE ?= docker compose

.PHONY: up down health logs env agent agent-console agent-test

## Create .env with freshly generated LiveKit credentials (no-op if it exists).
env:
	@if [ -f .env ]; then \
		echo ".env already exists — leaving it alone."; \
	else \
		sed \
			-e "s/^LIVEKIT_API_KEY=.*/LIVEKIT_API_KEY=lk_$$(openssl rand -hex 8)/" \
			-e "s/^LIVEKIT_API_SECRET=.*/LIVEKIT_API_SECRET=$$(openssl rand -hex 32)/" \
			.env.example > .env; \
		echo "Generated .env with fresh LiveKit API key/secret."; \
	fi

## Start LiveKit, Qdrant, and Ollama in the background.
up: env
	$(COMPOSE) up -d

## Stop and remove the containers (named volumes are kept).
down:
	$(COMPOSE) down

## Verify all three services respond.
health:
	@set -a; source .env; set +a; \
	fail=0; \
	if curl -fsS -m 5 "http://localhost:$${LIVEKIT_PORT}" >/dev/null 2>&1; then \
		echo "livekit  OK   (http://localhost:$${LIVEKIT_PORT})"; \
	else \
		echo "livekit  FAIL (http://localhost:$${LIVEKIT_PORT})"; fail=1; \
	fi; \
	if curl -fsS -m 5 "http://localhost:$${QDRANT_HTTP_PORT}/readyz" >/dev/null 2>&1; then \
		echo "qdrant   OK   (http://localhost:$${QDRANT_HTTP_PORT}/readyz)"; \
	else \
		echo "qdrant   FAIL (http://localhost:$${QDRANT_HTTP_PORT}/readyz)"; fail=1; \
	fi; \
	if curl -fsS -m 5 "http://localhost:$${OLLAMA_PORT}/api/version" >/dev/null 2>&1; then \
		echo "ollama   OK   (http://localhost:$${OLLAMA_PORT}/api/version)"; \
	else \
		echo "ollama   FAIL (http://localhost:$${OLLAMA_PORT}/api/version)"; fail=1; \
	fi; \
	exit $$fail

## Tail logs from all services.
logs:
	$(COMPOSE) logs -f

## Run the echo agent worker (connects to LiveKit from .env).
agent: env
	@set -a; source .env; set +a; \
	cd agent && uv run python -m echo_agent.worker dev

## Talk to the echo agent from this terminal — no browser or LiveKit needed.
agent-console: env
	@set -a; source .env; set +a; \
	cd agent && uv run python -m echo_agent.worker console

## Pipe a wav through the full pipeline and print stage timings.
## Usage: make agent-test FILE=path/to/audio.wav
agent-test: env
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make agent-test FILE=path/to/audio.wav"; exit 2; \
	fi
	@set -a; source .env; set +a; \
	cd agent && uv run python -m echo_agent.harness "$(abspath $(FILE))"
