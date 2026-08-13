"""Per-turn stage timings, printed to stdout.

Sources: the metrics events AgentSession already emits.
- EOUMetrics.transcription_delay = VAD endpoint -> final transcript
- TTSMetrics.ttfb               = say() -> first synthesized audio chunk
A summary line is printed when the turn's TTS metrics arrive.
"""

from livekit.agents import AgentSession, metrics


class TimingLogger:
    def __init__(self) -> None:
        self._turn = 0
        self._stt_ms: float | None = None
        self._stt_audio_s: float | None = None

    def attach(self, session: AgentSession) -> None:
        @session.on("metrics_collected")
        def _on_metrics(ev) -> None:
            m = ev.metrics
            if isinstance(m, metrics.EOUMetrics):
                self._stt_ms = m.transcription_delay * 1000
            elif isinstance(m, metrics.STTMetrics):
                self._stt_audio_s = m.audio_duration
            elif isinstance(m, metrics.TTSMetrics):
                self._turn += 1
                stt_part = (
                    f"{self._stt_ms:.0f} ms" if self._stt_ms is not None else "n/a"
                )
                audio_part = (
                    f" ({self._stt_audio_s:.1f}s heard)"
                    if self._stt_audio_s is not None
                    else ""
                )
                print(
                    f"[turn {self._turn}] "
                    f"vad_endpoint->stt_final: {stt_part}{audio_part} | "
                    f"tts_first_chunk: {m.ttfb * 1000:.0f} ms | "
                    f"tts_total: {m.duration * 1000:.0f} ms "
                    f"({m.audio_duration:.1f}s spoken)",
                    flush=True,
                )
                self._stt_ms = None
                self._stt_audio_s = None
