"""Validated browser requests and the assets selected for one live edit."""

import base64
import io
from pathlib import Path
from typing import Literal

import av
from fastapi import HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from gwm_elysium.core.checkpoint import SGF_STEPS
from gwm_elysium.pe.captions import is_compiled_prompt
from gwm_elysium.pe.live import LOCAL_MODES, format_live_edit

VIDEOS = {".mp4"}
IMAGES = {".png", ".jpg", ".jpeg", ".webp"}
PACKAGED_ASSETS = Path(__file__).parent / "web" / "demo_assets"


def decode_image(data_url: str) -> Image.Image:
    try:
        raw = base64.b64decode(data_url.partition(",")[2] if "," in data_url else data_url, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            return image.convert("RGB")
    except (ValueError, OSError) as exc:
        raise HTTPException(422, "Invalid image data") from exc


def is_asset(path: Path, suffixes: set[str]) -> bool:
    return path.suffix.lower() in suffixes and not path.is_symlink() and path.is_file()


def asset(root: Path, name: str, suffixes: set[str]) -> Path:
    path = root / name
    if path.name != name or not is_asset(path, suffixes):
        raise HTTPException(404, "Demo asset not found")
    return path


class Reference(BaseModel):
    image_b64: str = ""
    demo_name: str = ""
    packaged: bool = Field(default=False, exclude=True)
    subject_group: str = ""
    role: str = "subject"
    type: str = ""
    operation: str = ""
    source_target: str = ""
    description: str = ""

    def load(self, directory: Path) -> dict:
        if self.image_b64:
            image = decode_image(self.image_b64)
        elif self.demo_name:
            root = PACKAGED_ASSETS if self.packaged else directory
            try:
                with Image.open(asset(root, self.demo_name, IMAGES)) as source:
                    image = source.convert("RGB")
            except OSError as exc:
                raise HTTPException(422, "Invalid reference image") from exc
        else:
            raise HTTPException(422, "Specify image_b64 or demo_name for each reference")
        return {"pil": image, **self.model_dump(exclude={"image_b64", "demo_name"})}


class Frame(BaseModel):
    frame_b64: str | None = None
    sid: str | None = None

    def current_frame(self, session=None, sample: str | None = None):
        if self.frame_b64:
            return decode_image(self.frame_b64)
        if session is not None and session.latest_in_frame is not None:
            return Image.fromarray(session.latest_in_frame)
        if sample:
            with av.open(sample) as video:
                frame = next(video.decode(video=0), None)
                return frame.to_image() if frame is not None else None
        return None


class Point(Frame):
    nx: float = Field(0.5, ge=0, le=1)
    ny: float = Field(0.5, ge=0, le=1)


class Prompt(Frame):
    instruction: str = ""
    compiled_prompt: str = ""
    sound_hint: str = ""
    music_hint: str = ""
    refs: list[Reference] = Field(default_factory=list, max_length=4)

    def load_refs(self, directory: Path) -> list[dict]:
        return [ref.load(directory) for ref in self.refs]

    def compile(self, host, refs: list[dict], *, session=None, sample=None, defer=False, strict=False) -> dict:
        if not self.compiled_prompt and not self.instruction.strip():
            raise HTTPException(422, "Provide an instruction or a compiled prompt")
        frame = None
        replay = self.compiled_prompt or is_compiled_prompt(self.instruction)
        try:
            # Replaying a prompt or filling the source-only template needs no frames.
            if refs and not replay and host.pe.cfg.mode not in LOCAL_MODES:
                if defer and not strict:
                    draft = format_live_edit(self.instruction, refs, self.sound_hint, self.music_hint)
                    return {**draft, "deferred": True}
                frame = self.current_frame(session, sample)
            return host.pe.compile_live_edit(
                self.instruction,
                frame,
                refs,
                sound_hint=self.sound_hint,
                music_hint=self.music_hint,
                session_scope=session.sid if session else "",
                compiled_prompt=self.compiled_prompt,
                strict=strict,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(502, "Conditioning planning failed. Check the planner endpoint.") from exc


class Edit(Prompt):
    base_revision: int | None = Field(None, ge=0)
    passthrough: bool = False
    restart: bool = False
    clear_refs: bool = False
    clear_hist: bool = False
    opening_pe: bool = False


class SessionRequest(Prompt):
    passthrough: bool = False
    steps: int = Field(SGF_STEPS, ge=SGF_STEPS, le=SGF_STEPS)
    width: int | None = Field(None, gt=0)
    height: int | None = Field(None, gt=0)
    video_shift: float | None = None
    audio_shift: float | None = None
    decode_mode: Literal["exact", "taeh3"] | None = None
    source_mode: Literal["webcam", "sample"] = "webcam"
    sample_name: str = ""
    audio_enabled: bool | None = None
    seed: int | None = None
    kv_window: int | None = Field(None, ge=2, le=16)
    max_chunks: int = Field(0, ge=0)
    pace_sample: bool = True
    refresh_chunks: int | None = Field(None, ge=3)
    save_mp4_name: str = ""
    cues: list[dict] = Field(default_factory=list)
    defer_pe: bool = False

    def save_path(self, directory: str) -> str | None:
        if not self.save_mp4_name:
            return None
        if not directory:
            raise HTTPException(403, "Server-side saving requires --allow-save-dir")
        root = Path(directory).resolve()
        root.mkdir(parents=True, exist_ok=True)
        name = Path(self.save_mp4_name).name
        path = root / (name if name.endswith(".mp4") else name + ".mp4")
        if path.is_symlink():
            raise HTTPException(403, "Choose a regular file in the save directory")
        return str(path)
