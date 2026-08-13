# Project: local voice agent

## Constraints
- No cloud API calls. Every model runs locally. If a library defaults to a
  hosted endpoint, configure it to point at our local service instead.
- Python 3.11+, uv for dependency management.
- All service URLs and ports come from env vars, never hardcoded.

## Latency is the product
Any change that adds more than ~50ms to the turn loop needs to be called out
explicitly before implementing. Prefer streaming APIs over batch ones everywhere.

## Testing
- The agent worker must be testable without a browser: provide a CLI harness
  that pipes a wav file through the full pipeline and prints stage timings.
- Never commit model weights or .env.
