"""Ground a saved reference edit in a visible source frame."""

import re
from pathlib import Path
from time import perf_counter

from fastapi import Body, FastAPI, HTTPException

from gwm_elysium.pe.live import LiveConditioningPlanner

from .requests import decode_image

# A single frame can reveal contact and occlusion, but cannot prescribe future motion.
DETAILS = {
    "closeup": "Track fine eyelid, eyebrow, cheek and lip movements at the original scale.",
    "profile": "Preserve the visible side of the face and the source head angle throughout each turn.",
    "cropped": "Keep the source crop and let body parts enter or leave the frame only as they do in the source.",
    "hands": "Keep the visible fingers aligned with the source, including their spacing and contact points.",
    "object": "Keep held objects fixed to the same grip and follow their original paths.",
    "occlusion": "Respect the source depth order wherever a face or body passes behind a hand or foreground object.",
    "bystanders": "Keep bystanders distinct from the edited person and preserve their identities and performances.",
}
INSPECT = (
    "Inspect this video frame. Return only the applicable labels separated by spaces, or none. "
    "closeup = face fills the frame, profile = side view of face, cropped = body partly outside the frame, "
    "hands = visible fingers, object = holding an object, occlusion = face or body partly obscured, "
    "bystanders = other people visible."
)


def enhance_preset(planner: LiveConditioningPlanner, frame, prompt: str) -> str:
    """Select visible constraints without rewriting subject bindings, actions or audio."""
    before, marker, after = prompt.partition("\n\noverall_soundscape:")
    if not marker or "\ndetailed_description:\n" not in before:
        return prompt
    labels = set(re.findall("[a-z]+", planner.describe(INSPECT, frame, 30).lower()))
    details = [text for key, text in DETAILS.items() if key in labels and text not in before]
    return " ".join([before, *details]) + marker + after


def attach_preset_planner(app: FastAPI, planner: LiveConditioningPlanner):
    @app.get("/api/pe/preset")
    def capability():
        model = Path(planner.cfg.local_model_path).name or "Qwen3-VL"
        return {"available": planner.qwen is not None, "model": model if planner.qwen else None}

    @app.post("/api/pe/preset")
    def enhance(frame_b64: str = Body(), compiled_prompt: str = Body()):
        if planner.qwen is None:
            raise HTTPException(409, "Enable a local vision model for preset enhancement.")
        start = perf_counter()
        prompt = enhance_preset(planner, decode_image(frame_b64), compiled_prompt)
        return {"compiled_prompt": prompt, "elapsed_ms": round(1000 * (perf_counter() - start))}
