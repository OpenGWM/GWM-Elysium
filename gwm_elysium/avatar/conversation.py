"""One browser session. A new turn preempts both planning and rendering."""

import asyncio
import logging
import time
from contextlib import suppress
from dataclasses import replace
from uuid import uuid4

from gwm_elysium.harness import Dialogue

from . import expo
from .stage import Stage
from .stream import make_shot, stream_shot

logger = logging.getLogger(__name__)


def now():
    return time.monotonic_ns() // 1_000_000


class Conversation:
    def __init__(self, ws, host, renderer, chat, stage: Stage):
        self.ws, self.host, self.renderer = ws, host, renderer
        self.chat, self.stage = chat, stage
        self.dialogue = Dialogue()
        self.task = self.topics = None
        self.shots = {}
        self.slots = asyncio.Event()
        self.slots.set()
        self.last_question = 0
        self.anchor_age = 0
        self.heard = ""

    async def start(self):
        await self.ws.send_json({"type": "ready"})
        self.task = asyncio.create_task(self.run())

    async def receive(self, message):
        kind = message["type"]
        if kind == "played":
            self.played(message)
        elif kind == "interrupt":
            await self.interrupt()
            self.task = asyncio.create_task(self.listen())
        elif kind in ("say", "move", "wear", "hold"):
            await self.interrupt()
            self.task = asyncio.create_task(self.run(message))

    async def interrupt(self):
        if self.topics:
            self.topics.cancel()
        if self.task:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
            self.task = None
        for key in self.shots:
            await self.ws.send_json({"type": "drop", "id": key})
        self.shots.clear()
        self.slots.set()

    async def stop(self):
        self.shots.clear()
        await self.interrupt()

    async def listen(self):
        # A question sent immediately after a cut supersedes this idle shot.
        await asyncio.sleep(0.2)
        self.last_question = now()
        await self.run(listening=True)

    def played(self, message):
        shot = self.shots.pop(message["id"], None)
        if shot is None:
            return
        self.slots.set()
        done = message["finished"]
        elapsed = message["elapsed_ms"]
        if done or elapsed > 0:
            position = None if done else elapsed
            frame = shot.frame(position)
            if frame is not None:
                self.stage.frame = frame
                self.anchor_age = shot.age_at(position)
        if shot.turn and done:
            self.heard += shot.line
            self.dialogue.played(shot.turn, self.heard, now(), finished=shot.finished)
            if shot.finished:
                self.topics = asyncio.create_task(self.suggest())

    async def suggest(self):
        try:
            chips = await asyncio.to_thread(expo.suggest, self.stage.card, self.dialogue.history, self.chat)
            if chips:
                await self.ws.send_json({"type": "chips", "chips": chips})
        except Exception:
            logger.warning("Topic suggestions unavailable", exc_info=True)

    async def play(self, part, turn=None, first_line=False):
        await self.slots.wait()
        key = uuid4().hex
        if first_line:
            await self.ws.send_json({"type": "line", "id": key, "text": part.line})
        prompt = self.stage.prompt(part)
        if turn and first_line:
            self.dialogue.reply(turn, prompt, now())
        # Project queued playback without committing a refresh the viewer might interrupt.
        previous = next(reversed(self.shots.values()), None)
        shot = make_shot(self.host, key, prompt, part.line, turn, self.stage, self.anchor_age, previous)
        self.shots[key] = shot
        if len(self.shots) >= 2:
            self.slots.clear()
        try:
            await stream_shot(self.ws, self.host, self.renderer, shot)
        except Exception:
            self.shots.pop(key, None)
            self.slots.set()
            await self.ws.send_json({"type": "drop", "id": key})
            raise
        self.stage.advance(shot.frame() if self.stage.changing else None)
        return shot

    async def answer(self, message):
        card = self.stage.card
        kind, text = message["type"], message["text"]
        action = None
        if kind in ("wear", "hold"):
            text, action = self.stage.change(message)
        elif kind == "move":
            text = f"（访客请你：{text}。你正在做这个动作，同时自然地说一句）"
            action = expo.gesture(card, message["action"])
        turn = uuid4().hex
        self.heard = ""
        self.dialogue.begin(turn, text, now())
        lines = expo.replies(card, text, self.dialogue.history[:-1], self.chat)
        part = await asyncio.to_thread(lambda: next(lines, None))
        if action and part:
            part = replace(part, action=action)
        first_line = True
        while part:
            shot = await self.play(part, turn, first_line)
            first_line = False
            part = await asyncio.to_thread(lambda: next(lines, None))
            shot.finished = part is None
        self.last_question = now()

    async def run(self, message=None, *, listening=False):
        try:
            if message:
                await self.answer(message)
            elif not listening:
                await self.play(expo.idle(self.stage.card, 0))
                await self.answer({"type": "say", "text": expo.WELCOME})
            count = 0
            while True:
                await self.slots.wait()
                if now() - self.last_question >= 18_000 and not any(s.turn for s in self.shots.values()):
                    await self.answer({"type": "say", "text": expo.FOLLOW_UP})
                else:
                    await self.play(expo.idle(self.stage.card, count))
                    count += 1
        except Exception:
            logger.exception("Avatar turn failed")
            await self.ws.send_json({"type": "error", "message": "本轮生成失败，请重新提问。"})
