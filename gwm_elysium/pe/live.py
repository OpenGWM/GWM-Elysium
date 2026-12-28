"""Plan live conditioning from visible source frames and active reference pictures."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import cached_property
from http.client import HTTPException
from typing import Any

from PIL import Image, ImageDraw

from . import api_client, media
from .bindings import TYPES
from .captions import (
    EDIT_SENTENCE,
    HEADERS,
    compile_live_edit_template,
    is_compiled_prompt,
    strip_prefixes,
    validate_official_prompt,
)
from .compiler import compile_response, extract_json_object, strip_thinking
from .language import clean_field
from .prompts import SYSTEM_PROMPT
from .task_specs import LIVE_EDIT, REFERENCE_EDIT, TASKS, CoreRequest, user_text

LOCAL_MODES = {"off", "fast"}
ROLE_DEFAULTS = {
    **dict.fromkeys(("clothing", "wardrobe", "outfit", "garment"), ("object", "the clothing worn by the main person")),
    **dict.fromkeys(("background", "environment", "scene"), ("environment", "the scene background")),
    **dict.fromkeys(("style", "style_filter"), ("graphic asset", None)),
}


def reference_record(ref, index):
    role = (ref.get("role") or "subject").lower()
    kind, target = ROLE_DEFAULTS.get(role, (role if role in TYPES else "character", None))
    locator = (ref.get("source_target") or "").strip() or target
    operation = "attribute_transfer" if role in ("style", "style_filter") else "identity_reference"
    if locator and operation != "attribute_transfer":
        operation = "replacement"
    operation = ref.get("operation") or operation
    return {
        "id": f"<Subject {index}>",
        "type": ref.get("type") or kind,
        "references": [],
        "operation": operation,
        "source_target": locator if operation == "replacement" else None,
        "description": ref.get("description") or "",
    }


def reference_plan(refs):
    """Assign subjects in first-view order and keep bindings in picture order."""
    groups = {}
    bindings = []
    for index, ref in enumerate(refs, 1):
        group = ref.get("subject_group") or index
        if group not in groups:
            groups[group] = reference_record(ref, len(groups) + 1)
        subject = groups[group]
        picture = f"<Picture {index}>"
        subject["references"].append(picture)

        target = (ref.get("source_target") or "").strip()
        if not target and not ref.get("operation"):
            continue
        operation = ref.get("operation") or subject["operation"]
        binding = {"picture": picture, "operation": operation}
        if target:
            binding["source_target" if operation == "replacement" else "target"] = target
        bindings.append(binding)
    return list(groups.values()), bindings


def caption(value, pictures):
    """Keep task prefixes and numbered media labels under the compiler's control."""
    value = strip_prefixes(clean_field(value, "caption"), EDIT_SENTENCE)
    value = value.replace("<Video 1>", "the source scene")
    for picture, subject in pictures.items():
        value = value.replace(picture, subject)
    return clean_field(value, "caption")


def compile_reference_edit_fast(instruction, refs, sound_hint="", music_hint=""):
    """Supply deterministic subject records to the same compiler used by the VLM."""
    subjects, bindings = reference_plan(refs)
    pictures = {picture: subject["id"] for subject in subjects for picture in subject["references"]}
    if len(refs) == 1:
        pictures["<Picture 1>"] = "the reference image"
    instruction = caption(instruction, pictures)
    if not instruction.endswith((".", "?", "!", "。", "？", "！")):
        instruction += "."
    labels = []
    for record in subjects:
        description = caption(record.pop("description") or record["type"], pictures).rstrip(".")
        labels.append(f"{description} ({record['id']})")
    appearance = ", ".join(labels)
    request = CoreRequest(
        REFERENCE_EDIT,
        instruction,
        pictures=tuple(r.get("pil") for r in refs),
        bindings=bindings,
    )
    fields = {
        "subjects": subjects,
        "summary": f"The edited scene uses {appearance}. {instruction}",
        "detailed_description": (
            f"Match the source style and lighting unless explicitly changed. [Shot 1] "
            f"Use {appearance}. {instruction} Preserve all other details, camera movement, "
            "timing, contact and motion throughout the shot."
        ),
        "overall_soundscape": sound_hint.strip() or "N/A",
        "non_diegetic_music": music_hint.strip() or "N/A",
    }
    prompt, errors = compile_response(request, fields)
    if errors:
        raise ValueError(" / ".join(errors))
    return prompt


def validate_live_prompt(text, num_pictures):
    """Match a saved prompt to the current camera session's picture count."""
    task = REFERENCE_EDIT if num_pictures else LIVE_EDIT
    return validate_official_prompt(text, task, num_pictures)


def edit_result(prompt, instruction, refs, sound, music):
    sections = {}
    if refs:
        parts = HEADERS.split(prompt)
        sections = {k: v.strip() for k, v in zip(parts[1::2], parts[2::2], strict=True)}
    return {
        "compiled_prompt": prompt,
        "task_family": REFERENCE_EDIT if refs else LIVE_EDIT,
        "summary": sections.get("summary", instruction),
        "detailed_description": sections.get("detailed_description", ""),
        "overall_soundscape": sections.get("overall_soundscape", sound or "N/A"),
        "non_diegetic_music": sections.get("non_diegetic_music", music or "N/A"),
    }


def format_live_edit(text: str, refs: list[dict], sound_hint: str = "", music_hint: str = "") -> dict[str, str]:
    """Prepare a local cue without a model or access to the source video."""
    if is_compiled_prompt(text):
        errors = validate_live_prompt(text, len(refs))
        if errors:
            raise ValueError(" / ".join(errors))
        prompt = text
    elif refs:
        prompt = compile_reference_edit_fast(text, refs, sound_hint, music_hint)
    else:
        parts = [clean_field(text, "Edit instruction")]
        for name, hint in (("Scene sound", sound_hint.strip()), ("Background music", music_hint.strip())):
            if hint and hint != "N/A" and hint not in text:
                parts.append(f"{name}: {hint}")
        prompt = compile_live_edit_template(" ".join(parts))
    return edit_result(prompt, text, refs, sound_hint, music_hint)


@dataclass
class PlannerConfig:
    mode: str = "fast"
    api_base: str = field(default="", repr=False)
    api_key: str = field(default="", repr=False)
    api_model: str = ""
    local_model_path: str = ""
    device: str = "cuda:0"
    max_new_tokens: int = 1536
    image_max_side: int = 384
    timeout_s: float = 30.0
    cache_size: int = 64


def resize(image: Image.Image, max_side: int) -> Image.Image:
    rgb = image.convert("RGB")
    if max(rgb.size) <= max_side:
        return rgb
    scale = max_side / max(rgb.size)
    size = (max(32, round(rgb.width * scale)), max(32, round(rgb.height * scale)))
    return rgb.resize(size, Image.Resampling.BICUBIC)


def digest(image):
    rgb = image.convert("RGB")
    return rgb.size, hashlib.sha256(rgb.tobytes()).digest()


class QwenChat:
    """Reuse the conditioner's full model or lazily load a separate local VLM."""

    def __init__(self, cfg, model=None, processor=None, lock=None, context=None, outer_lock=None):
        self.cfg = cfg
        self.components = (model, processor) if model is not None and processor is not None else None
        self.lock = lock or threading.Lock()
        self.context = context or nullcontext
        self.outer_lock = outer_lock or nullcontext()

    def load(self):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        path = self.cfg.local_model_path
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                path, dtype=torch.bfloat16, local_files_only=True, device_map={"": self.cfg.device}
            )
            .eval()
            .requires_grad_(False)
        )
        return model, processor

    def prepare(self):
        if self.components is None:
            self.components = self.load()
        return self.components

    def generate(self, system, content, max_tokens):
        import torch

        images = [part["image"] for part in content if part["type"] == "image"]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": content},
        ]
        # Follow the same lock order as the conditioner, including CPU offload.
        with self.outer_lock, self.lock, self.context(), torch.no_grad():
            model, processor = self.prepare()
            device = next(model.parameters()).device
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to(device)
            with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
                out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, use_cache=True)
            reply = out[:, inputs["input_ids"].shape[1] :]
            return processor.batch_decode(reply, skip_special_tokens=True)[0].strip()


class LiveConditioningPlanner:
    """Plan reference edits with the shared verifier and cache accepted specifications per session."""

    def __init__(
        self,
        cfg: PlannerConfig,
        *,
        shared_model=None,
        shared_processor=None,
        shared_lock=None,
        shared_context=None,
        outer_lock=None,
    ):
        self.cfg = cfg
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[tuple, str] = OrderedDict()
        self.qwen = None
        if cfg.mode == "shared":
            if shared_model is None or shared_processor is None:
                raise ValueError("Shared planning requires the full Qwen3-VL model and processor")
            self.qwen = QwenChat(cfg, shared_model, shared_processor, shared_lock, shared_context, outer_lock)
        elif cfg.mode == "local":
            if not cfg.local_model_path:
                raise ValueError("Local planning requires --pe-model")
            self.qwen = QwenChat(cfg)
        elif cfg.mode not in LOCAL_MODES | {"api", "gemini", "qwen4"}:
            raise ValueError(f"Unsupported planner mode: {cfg.mode}")

    @cached_property
    def settings(self):
        cfg = self.cfg
        settings = api_client.Settings.for_live(
            base_url=cfg.api_base,
            api_key=cfg.api_key,
            model=cfg.api_model,
            backend=cfg.mode,
            max_tokens=cfg.max_new_tokens,
        )
        return replace(settings, timeout=cfg.timeout_s)

    @property
    def model(self):
        if self.cfg.mode in LOCAL_MODES:
            return None
        if self.qwen:
            return "Qwen3-VL"
        # Browser capability queries are valid even for a template-only session.
        try:
            return self.settings.model
        except ValueError:
            return None

    def image_part(self, image):
        image = resize(image, self.cfg.image_max_side)
        if self.qwen:
            return {"type": "image", "image": image}
        return {"type": "image_url", "image_url": {"url": media.encode_jpeg(image, quality=90)}}

    def describe(self, instruction, image, max_tokens):
        content = [self.image_part(image), {"type": "text", "text": instruction}]
        system = "Describe only what is visible, without celebrity names."
        if self.qwen:
            reply = self.qwen.generate(system, content, max_tokens)
        else:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
            cfg = replace(self.settings, max_tokens=max_tokens)
            reply, _ = api_client.call_chat(cfg, messages, 0, response_format=None, require_stop=True)
        return strip_thinking(reply)

    def reference_edit(self, instruction, frame, refs, sound, music, scope):
        """Bind only caller-supplied visible frames. Quality mode may supply an ordered sequence."""
        frames = [frame] if isinstance(frame, Image.Image) else frame or []
        records, bindings = reference_plan(refs)
        request = CoreRequest(
            REFERENCE_EDIT,
            instruction,
            pictures=tuple(ref["pil"] for ref in refs),
            video=frames[0] if frames else None,
            bindings=bindings,
        )
        context = json.dumps({"pictures": records, "sound": sound, "music": music}, ensure_ascii=False)
        text = f"Context: {context}\n{user_text(request, live=True)}"
        key = (scope, text, tuple(map(digest, frames)), tuple(map(digest, request.pictures)))
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key], True

        content = [{"type": "text", "text": text}]
        if frames:
            content.append({"type": "text", "text": "<Video 1> (source frames in order)"})
            content.extend(self.image_part(image) for image in frames)
        for i, picture in enumerate(request.pictures, 1):
            content.extend([{"type": "text", "text": f"<Picture {i}>"}, self.image_part(picture)])

        if self.qwen:
            reply = self.qwen.generate(SYSTEM_PROMPT, content, self.cfg.max_new_tokens)
        else:
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
            reply, _ = api_client.call_chat(self.settings, messages, temperature=0, require_stop=True)
        prompt, errors = compile_response(request, extract_json_object(reply))
        if errors:
            raise ValueError(" / ".join(errors))
        if self.cfg.cache_size > 0:
            with self._cache_lock:
                self._cache[key] = prompt
                if len(self._cache) > self.cfg.cache_size:
                    self._cache.popitem(last=False)
        return prompt, False

    def compile_live_edit(
        self,
        instruction: str,
        frame_image: Image.Image | list[Image.Image] | None = None,
        refs: list[dict] | None = None,
        sound_hint: str = "",
        music_hint: str = "",
        session_scope: str = "",
        compiled_prompt: str = "",
        strict: bool = False,
    ) -> dict[str, Any]:
        """Quality runs fail on invalid VLM output. Live sessions keep local edits available."""
        start = time.perf_counter()
        refs = refs or []
        backend = self.cfg.mode
        reason = ""
        hit = False
        if compiled_prompt or is_compiled_prompt(instruction):
            compiled_prompt = compiled_prompt or instruction
            errors = validate_live_prompt(compiled_prompt, len(refs))
            if errors:
                raise ValueError(" / ".join(errors))
            backend = "precompiled"
        elif not refs:
            backend = "template"
        elif backend not in LOCAL_MODES:
            TASKS[REFERENCE_EDIT].check_pictures(len(refs))
            instruction = clean_field(instruction, "Edit instruction")
            try:
                compiled_prompt, hit = self.reference_edit(
                    instruction, frame_image, refs, sound_hint, music_hint, session_scope
                )
            except (ValueError, RuntimeError, OSError, HTTPException) as error:
                if strict:
                    raise RuntimeError("Reference planning failed") from error
                # Do not send provider response text or endpoint credentials to the browser.
                reason = type(error).__name__
                backend = "rule_fallback"

        result = (
            edit_result(compiled_prompt, instruction, refs, sound_hint, music_hint)
            if compiled_prompt
            else format_live_edit(instruction, refs, sound_hint, music_hint)
        )
        return {
            **result,
            "requested_backend": self.cfg.mode,
            "model": self.model if backend == self.cfg.mode else None,
            "backend": backend,
            "effective_backend": backend,
            "fallback_reason": reason,
            "cache_hit": hit,
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
        }

    def identify_point(self, frame_image: Image.Image, nx: float, ny: float) -> dict[str, Any]:
        """Name the subject at a normalized camera coordinate."""
        start = time.perf_counter()
        target = "the marked subject in the foreground"
        if self.cfg.mode not in LOCAL_MODES:
            image = resize(frame_image, self.cfg.image_max_side)
            w, h = image.size
            x, y = max(0, min(1, nx)) * w, max(0, min(1, ny)) * h
            radius = max(10, int(min(w, h) * 0.05))
            ImageDraw.Draw(image).ellipse(
                (x - radius, y - radius, x + radius, y + radius), outline=(255, 45, 45), width=3
            )
            answer = self.describe(
                "Identify the person, body part or object in the red circle in up to 12 objective English words.",
                image,
                32,
            )
            target = answer.strip("'\" .") or target
        return {
            "target": target,
            "backend": self.cfg.mode,
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
        }

    def describe_reference(self, ref_image: Image.Image) -> dict[str, Any]:
        """Describe an uploaded reference image."""
        start = time.perf_counter()
        description = "the visual subject shown in the reference image"
        if self.cfg.mode not in LOCAL_MODES:
            description = self.describe("Describe the subject's appearance in under 25 English words.", ref_image, 48)
        return {
            "description": description,
            "backend": self.cfg.mode,
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
        }


# Keep imports from the first public release working.
AVPromptEnhancer = LiveConditioningPlanner
PEConfig = PlannerConfig
