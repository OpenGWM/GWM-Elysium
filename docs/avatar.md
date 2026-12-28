# Conversational avatars

Use `avatar` to animate a portrait, script a line or respond to a visitor. The avatar planner pairs speech with gestures. An `AvatarSession` tracks what the visitor heard across turns.

## Browser demo

Install the [inference dependencies and weights](../README.md#prepare-the-weights) and [download TAEH3](../README.md#live-demo). Start a Qwen4-35B-A3B-FP8 endpoint with streaming chat enabled.

```bash
export AVATAR_CHAT_BASE_URL=http://127.0.0.1:8001/v1
export AVATAR_CHAT_MODEL=Qwen/Qwen4-35B-A3B-FP8

gwm-elysium avatar serve --profile 8gpu_h200 \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" --port 8000
```

Open [the conversation page](http://127.0.0.1:8000/expo). Pick a character or [start with a café host](http://127.0.0.1:8000/expo?who=av-room). Send a question, choose a gesture, try an outfit or hand the character a prop. A new instruction interrupts playback and cancels the current render at a chunk boundary.

The [dialogue planner](../gwm_elysium/avatar/expo.py) combines the selected character’s persona with `EXPO_SYSTEM` to stream the first line and gesture. A separate `TOPICS` prompt suggests follow-up questions. A [local template](../gwm_elysium/avatar/direction.py) combines the spoken line with the character’s voice, setting, gesture and picture references. The renderer receives the actual pictures. The app records what the visitor heard and resumes from the displayed frame after an interruption.

Every 15 seconds of playback, the next clip starts from the original portrait or the saved frame from the latest outfit change. A listening clip can end early to meet this boundary. If the avatar is speaking, the current clip finishes first. Dialogue history and active props carry over.

The eight-GPU profile uses one host and seven sequence-parallel workers. The four-step renderer generates clips of up to four seconds at 768 × 1344 and 24 fps. The browser plays H.264 and AAC fragments over WebSocket as they arrive and buffers the next clip during playback.

`avatar serve` defaults to TAEH3 video decoding. It reads `weights/TAEH3/taeh3.safetensors` from the working directory. Set `TAE` or pass `--taeh3-model PATH` to use a different file. Pass `--decode exact` for native VAE decoding without TAEH3. Portraits and references always use the native encoder. Both decoders use the same audio path. Offline avatar clips use the native VAE.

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

Set `AVATAR_CHAT_API_KEY` and `AVATAR_PE_API_KEY` if required. The two services keep separate credentials. To use replicas of the same model, list their base URLs separated by commas in the corresponding environment variable. The last working replica is tried first.

The chat service streams a JSON object such as `{"a":"wave","d":["欢迎来参观。","展厅六点关门。"]}`. The planner expands the gesture ID and returns the first playable line as soon as both fields are available. A single `--ask` command renders that line and closes the stream. The planner also accepts a complete JSON response from a non-streaming server. It retries once if the model fails before the first usable line. Later failures leave the delivered line intact.

The optional action model returns two English lines, the visible action followed by ambient sounds. Dialogue uses temperature 0.7, a 110-token budget and a five-second timeout. Action rewriting uses temperature 0.2, 90 tokens and four seconds.

`--dry-run` skips rendering but still calls the services selected by `--ask` or `--rewrite-action`.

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

### Render a multi-clip reply

Use `session.plan_stream(settings)` to start the first clip while the planner finishes the next lines. For Chinese, the planner groups short phrases into roughly 14 characters per clip. It yields at most three clips. Feed the first part to `reply` once, then use `clip` for the remaining parts.

```python
from gwm_elysium.pe import Settings

settings = Settings(
    os.environ["AVATAR_CHAT_BASE_URL"], os.environ["AVATAR_CHAT_MODEL"], os.getenv("AVATAR_CHAT_API_KEY", "")
)
parts = session.plan_stream(settings)
part = next(parts, None)
clip = session.reply("two", part, 1700, "first.mp4")
heard = ""
while clip is not None:
    transcript, frame, time_ms = play(render(clip))
    heard += transcript
    part = next(parts, None)
    if not session.played("two", heard, time_ms, visible_frame=frame, finished=part is None):
        break
    clip = session.clip(part, f"reply-{time_ms}.mp4") if part else None
```

Here `play` is your player callback. It returns the words actually heard in this clip, the last displayed frame path and the playback clock in milliseconds. The next clip starts at that frame. Only the final receipt sets `finished=True`. Starting a new turn discards any remaining parts.

## Use a Turbo service

A separately deployed Turbo Ref2VA service can use a first frame for the opening pose and a second portrait for identity. Supply the full generation URL and set `AVATAR_TURBO_API_KEY` if required.

```bash
gwm-elysium avatar --portrait portrait.png --first-frame visible.png \
  --say '明天也一样。' --turbo-url http://127.0.0.1:8110/generate --output answer.mp4
```

The service accepts a JSON POST with `image_url` and `ref_image_url` as data URLs, the compiled `prompt`, integer `duration`, `resolution`, `steps=4`, `audio=true` and `stream=true`. It streams MP4 bytes with video and audio. The first frame sets the aspect ratio. The shorter of `--width` and `--height` sets the resolution (480 or 768). `--seed` applies only to local rendering.

In Python, pair `AvatarSession(..., identity_reference=True)` with `TurboRenderer` from `gwm_elysium.avatar.turbo`. To forward each chunk to your player, pass a callback to `render(clip, on_chunk=...)`.
