# Conversational avatars

Use `avatar` to make a talking or listening clip from a portrait. The avatar prompt
compiler keeps the voice description stable, puts spoken words first and describes room
sound separately. Dialogue and action planning are separate from the standalone conditioning planner used for editing and benchmarks.

## Script a clip

Start with a portrait you have permission to use. Preview the complete prompt locally
with the [base installation](../README.md#install).

```bash
gwm-elysium avatar --portrait portrait.png --say '你好，欢迎来参观。' --dry-run
```

For local rendering, [prepare the weights](../README.md#prepare-the-weights) and run

```bash
gwm-elysium avatar --portrait portrait.png --checkpoint "$CKPT" --model-dir "$GWM_MODEL_ROOT" \
  --say 'Welcome to the museum.' --language English --action 'The guide waves.' \
  --output welcome.mp4

gwm-elysium avatar --portrait portrait.png --checkpoint "$CKPT" --model-dir "$GWM_MODEL_ROOT" \
  --listen --output listening.mp4
```

Each command starts a fresh clip. The defaults are four seconds, 480 × 832, Chinese,
and local seed 42. Use `--duration` in whole seconds. Choose a short line that fits.
`--say` preserves the exact text inside the speech tags. Rendered words, lip sync and
voice consistency can vary. `--voice` describes the voice in text. No voice recording
is required or ingested.

The local four-step model uses `ti2va` with a single starting image. Supply
`--first-frame visible.png` to continue from a displayed frame. This replaces the
portrait as the local image input. Identity may drift across long conversations.

## Have a conversation

For a generated answer, configure an OpenAI-compatible chat endpoint. Pass the
visitor's text or transcript with `--ask`. The chat model writes one line and a
gesture. The optional direction model translates or expands an action and describes
background sounds. It receives only the setting and direction.

```bash
export AVATAR_CHAT_BASE_URL=http://127.0.0.1:8012/v1
export AVATAR_CHAT_MODEL=Qwen3.5-35B-A3B-FP8
gwm-elysium avatar --portrait portrait.png --persona 'You are a museum guide.' \
  --fact 'The gallery closes at six.' --ask '几点闭馆？' --dry-run

export AVATAR_PE_BASE_URL=http://127.0.0.1:8010/v1
export AVATAR_PE_MODEL=Qwen2.5-3B-Instruct
gwm-elysium avatar --portrait portrait.png --say '这边请。' \
  --action '微笑，伸手指向左侧。' --rewrite-action --dry-run
```

Set `AVATAR_CHAT_API_KEY` and `AVATAR_PE_API_KEY` separately if needed.
`--dry-run` skips video generation. Both `--ask` and `--rewrite-action` still call
the selected text services. For a fully local preview, use `--say` or `--listen`
without `--rewrite-action`.

## Handle interruptions

Keep one `AvatarSession` for a conversation and reuse a `LocalRenderer` across
clips. Your player supplies its clock, the cumulative transcript heard so far
and a still image of the displayed frame. The code below assumes the player has
shown the first second of the reply and saved that frame to `visible.png`.

```python
import os

from gwm_elysium.avatar import AvatarSession, LocalRenderer, Performance, Persona

session = AvatarSession("portrait.png", Persona(language="English"))
render = LocalRenderer(os.environ["CKPT"], model_dir=os.environ["GWM_MODEL_ROOT"])

session.begin("one", "When do you close?", 0, "listen.mp4")
answer = session.reply("one", Performance("At six this evening."), 300, "answer.mp4")
if answer is not None:
    render(answer)

session.played("one", "At six", 1300, visible_frame="visible.png")
listening = session.begin("two", "And tomorrow?", 1400, "listening.mp4")
render(listening)
```

For automatic replies, pass `session.plan(settings)` in place of `Performance(...)`
using a `gwm_elysium.pe.Settings` for the chat endpoint. The planner sees the
last three visitor turns and the speech acknowledged for each. Call `played`
with `finished=True` on normal completion. If a listening shot played, pass its
last shown image as `visible_frame` to `reply`.

A new `begin` invalidates stale plans and playback receipts. Stop queued playback
in the player and discard late clips from the old turn. An already running GPU
render can finish in the background.

## Use a Turbo service

A separately deployed four-step Turbo Ref2VA adapter can receive both the
opening frame and an identity portrait. It needs its own model and weights.
Use the full generation URL and set `AVATAR_TURBO_API_KEY` if required.

```bash
gwm-elysium avatar --portrait portrait.png --first-frame visible.png \
  --say '明天也一样。' --turbo-url http://127.0.0.1:8110/generate --output answer.mp4
```

The adapter accepts a JSON POST with `image_url` and `ref_image_url` as data URLs,
the compiled `prompt`, integer `duration`, `resolution`, `steps=4`, `audio=true` and
`stream=true`. It returns MP4 bytes with video and audio tracks.
It determines the aspect ratio from the frame and uses the shorter side of
`--width` and `--height` for resolution (480 or 768). The seed flag applies only
to local rendering. In Python, use `AvatarSession(..., identity_reference=True)`
with `TurboRenderer` from `gwm_elysium.avatar.turbo`. Pass an `on_chunk` callback to
`render(clip, on_chunk=...)` to feed arriving bytes to a player.
