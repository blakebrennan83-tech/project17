"""Echo agent worker: joins a LiveKit room, transcribes what it hears with
faster-whisper, and speaks the transcript straight back through Kokoro.
No LLM, no retrieval — this proves the audio path end to end.

Run via `make agent` (dev mode) or `python -m echo_agent.worker console`
for a terminal-only audio session.
"""

import logging

from livekit import agents
from livekit.agents import Agent, AgentSession, StopResponse, WorkerOptions, cli, llm
from livekit.plugins import silero

from . import models
from .stt import FasterWhisperSTT
from .timing import TimingLogger
from .tts import KokoroTTS

logger = logging.getLogger("echo-agent")


def prewarm(proc: agents.JobProcess) -> None:
    # Everything loads at worker startup, not on first request.
    proc.userdata["vad"] = silero.VAD.load()
    proc.userdata["whisper"] = models.load_whisper()
    proc.userdata["kokoro"] = models.load_kokoro()


class EchoAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="Echo agent (no LLM).")

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        text = (new_message.text_content or "").strip()
        if text:
            logger.info('echoing: "%s"', text)
            self.session.say(text)
        # No LLM in this step — stop the pipeline after speaking the echo.
        raise StopResponse()


async def entrypoint(ctx: agents.JobContext) -> None:
    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=FasterWhisperSTT(ctx.proc.userdata["whisper"]),
        tts=KokoroTTS(ctx.proc.userdata["kokoro"]),
    )
    TimingLogger().attach(session)
    await session.start(agent=EchoAgent(), room=ctx.room)
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
