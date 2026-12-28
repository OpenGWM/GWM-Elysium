"""Paper tasks, input conditions and the corresponding checkpoint identifiers."""

from dataclasses import dataclass

TEXT = "text_to_av"
FIRST_FRAME = "image_and_text_to_av"
LIVE_EDIT = "live_video_editing"
REFERENCE_GEN = "reference_guided_generation"
REFERENCE_EDIT = "reference_guided_editing"
PROXY = "proxy_video_rendering"
REFERENCE_TASKS = (REFERENCE_GEN, REFERENCE_EDIT)
EDIT_SIZE = (1344, 768)
GENERATION_SIZE = (896, 512)


@dataclass(frozen=True)
class Task:
    display_name: str
    video_id: str
    av_id: str | None = None
    video_role: str | None = None
    min_pictures: int = 0
    max_pictures: int = 0

    def check_pictures(self, count: int):
        if type(count) is int and self.min_pictures <= count <= self.max_pictures:
            return
        requirement = {
            (0, 0): "does not accept pictures",
            (1, 1): "requires exactly one first-frame picture",
            (0, 1): "accepts 0 to 1 pictures",
            (1, 9): "requires 1 to 9 pictures",
        }
        raise ValueError(f"{self.display_name} {requirement[self.min_pictures, self.max_pictures]}")


# The prompt compiler follows Table 12. The sampler also supports silent output.
TASKS = {
    TEXT: Task("Text-to-AV generation", "t2v", "t2va"),
    FIRST_FRAME: Task("Image-and-text-to-AV generation", "ti2v", "ti2va", min_pictures=1, max_pictures=1),
    REFERENCE_GEN: Task(
        "Reference-guided generation", "multiref_video_gen", "multiref_va_gen", min_pictures=1, max_pictures=9
    ),
    REFERENCE_EDIT: Task("Reference-guided editing", "multiref_video_edit", "multiref_va_edit", "source", 1, 9),
    PROXY: Task("Proxy video rendering", "image_proxy_video", video_role="control", max_pictures=1),
    LIVE_EDIT: Task("Live video editing", "general_v2v", video_role="source"),
}

SAMPLER_TASKS = {(name, "none"): spec.video_id for name, spec in TASKS.items()}
SAMPLER_TASKS.update({(name, "av"): spec.av_id for name, spec in TASKS.items() if spec.av_id})
TASK_ROUTES = {sampler: route for route, sampler in SAMPLER_TASKS.items()}
TASK_ROUTES.update({name: (name, "av" if spec.av_id else "none") for name, spec in TASKS.items()})

ALIASES = {
    "v2v": "general_v2v",
    "instruction_edit": "general_v2v",
    "multi_video_gen": "multiref_video_gen",
    "multi_va_gen": "multiref_va_gen",
    "multi_video_edit": "multiref_video_edit",
    "multi_va_edit": "multiref_va_edit",
}
TASK_ROUTES.update({alias: TASK_ROUTES[task] for alias, task in ALIASES.items()})


def sampler_id(task: str) -> str:
    """Resolve paper names in manifests and timelines without changing existing sampler IDs."""
    name = task.removesuffix("_events")
    if name not in TASK_ROUTES:
        return task
    sampler = SAMPLER_TASKS[TASK_ROUTES[name]]
    return sampler + "_events" if name != task else sampler
