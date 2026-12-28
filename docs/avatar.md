# Conversational avatars

Use `avatar` to animate a portrait, script a line or respond to a visitor. The avatar planner pairs speech with gestures. An `AvatarSession` tracks what the visitor heard across turns.

## Script a clip

Save your portrait as `portrait.png`. With the [base installation](../README.md#install), preview the prompt on CPU.

```bash
gwm-elysium avatar --portrait portrait.png --say '你好，欢迎来参观。' --dry-run
```

[Prepare the weights](../README.md#prepare-the-weights) to render a spoken reply and a listening shot.

```bash
gwm-elysium avatar --portrait portrait.png --checkpoint "$CKPT" --model-dir "$GWM_MODEL_ROOT" \
  --say 'Welcome to the museum.' --language English --action 'The guide waves.' \
  --output welcome.mp4

gwm-elysium avatar --portrait portrait.png --checkpoint "$CKPT" --model-dir "$GWM_MODEL_ROOT" \
  --listen --output listening.mp4
```

Each command creates a new clip. The defaults are 4 seconds, 480 × 832 pixels, Chinese and seed 42. Set `--duration` in whole seconds and choose a line that fits. The planner inserts `--say` verbatim into the speech tags. Describe the voice in text with `--voice`.

Local image-and-text-to-AV generation (`ti2va`) takes one opening image. To continue from a displayed frame, keep `--portrait` and add `--first-frame visible.png`. The renderer uses that frame as the opening image.

## Have a conversation

Connect an OpenAI-compatible chat endpoint to generate a reply and gesture from the visitor's question or transcript (`--ask`). An optional second endpoint turns stage directions into an action and ambient sounds (`--rewrite-action`). It receives only the setting and direction.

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

Set `AVATAR_CHAT_API_KEY` and `AVATAR_PE_API_KEY` if required. `--dry-run` skips rendering but still calls the services selected by `--ask` or `--rewrite-action`.

## Handle interruptions

Use one `AvatarSession` per conversation and reuse the same `LocalRenderer`. Report playback in milliseconds. Here the visitor interrupts after hearing “At six” and the player saves the last displayed frame as `visible.png`.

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

- For automatic replies, replace `Performance(...)` with `session.plan(settings)`, using `gwm_elysium.pe.Settings` for the chat endpoint. The planner receives the current question and up to three previous turns with the speech the visitor heard.
- Pass the cumulative transcript and last displayed frame to `played`. Set `finished=True` when the reply ends. If a listening shot played, pass its last displayed frame to `reply` as `visible_frame`.
- On interruption, call `begin` for the new turn and stop the old playback queue. The session ignores stale replies and receipts. Discard any old clips that finish rendering later.

## Use a Turbo service

A separately deployed Turbo Ref2VA service can use a first frame for the opening pose and a second portrait for identity. Supply the full generation URL and set `AVATAR_TURBO_API_KEY` if required.

```bash
gwm-elysium avatar --portrait portrait.png --first-frame visible.png \
  --say '明天也一样。' --turbo-url http://127.0.0.1:8110/generate --output answer.mp4
```

The service accepts a JSON POST with `image_url` and `ref_image_url` as data URLs, the compiled `prompt`, integer `duration`, `resolution`, `steps=4`, `audio=true` and `stream=true`. It streams MP4 bytes with video and audio. The first frame sets the aspect ratio. The shorter of `--width` and `--height` sets the resolution (480 or 768). `--seed` applies only to local rendering.

In Python, pair `AvatarSession(..., identity_reference=True)` with `TurboRenderer` from `gwm_elysium.avatar.turbo`. To forward each chunk to your player, pass a callback to `render(clip, on_chunk=...)`.
