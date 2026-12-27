"""Shared Ref2VA conditioner pixels and labelled token presentation."""

import numpy as np

from gwm_elysium.pipeline.constants import (
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_SAMPLE_FPS,
    MINIMAX_H3_VIDEO_TAG,
)
from gwm_elysium.pipeline.references import sample_reference_frames


def mm_token_type_ids(tokenizer, token_ids):
    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    video_pad_id = tokenizer.convert_tokens_to_ids("<|video_pad|>")
    return [1 if t == image_pad_id else 2 if t == video_pad_id else 0 for t in token_ids]


def gather_ref2va_vision_features(processor, references, *, allow_short_video=False):
    r"""Run references' pixels through the conditioner's processors, batched per modality."""
    merge_size = processor.image_processor.merge_size**2
    vision_inputs = {}
    image_token_counts = []
    video_block_token_counts = []
    video_block_timestamps = []

    images = [ref.image for ref in references if ref.kind == "image"]
    if images:
        image_features = processor.image_processor(images=images, return_tensors="pt")
        vision_inputs["pixel_values"] = image_features["pixel_values"]
        vision_inputs["image_grid_thw"] = image_features["image_grid_thw"]
        image_token_counts = [int(grid.prod()) // merge_size for grid in image_features["image_grid_thw"]]

    videos = [ref for ref in references if ref.kind == "video"]
    if videos:
        temporal_patch = processor.video_processor.temporal_patch_size
        sampled = [
            sample_reference_frames(
                ref.frames,
                float(ref.fps),
                MINIMAX_H3_VIDEO_SAMPLE_FPS,
                temporal_patch,
                allow_short_video=allow_short_video,
            )
            for ref in videos
        ]
        video_block_timestamps = [timestamps for _, timestamps in sampled]
        video_features = processor.video_processor(
            videos=[np.stack(frames) for frames, _ in sampled], do_sample_frames=False, return_tensors="pt"
        )
        vision_inputs["pixel_values_videos"] = video_features["pixel_values_videos"]
        vision_inputs["video_grid_thw"] = video_features["video_grid_thw"]
        video_block_token_counts = [
            int(grid[1]) * int(grid[2]) // merge_size for grid in video_features["video_grid_thw"]
        ]
        for timestamps, grid in zip(video_block_timestamps, video_features["video_grid_thw"], strict=True):
            if int(grid[0]) != len(timestamps):
                raise ValueError(
                    f"The processor merged a reference video into {int(grid[0])} vision blocks, but MiniMax-H3 "
                    f"labels {len(timestamps)} of them."
                )
    return vision_inputs, image_token_counts, video_block_token_counts, video_block_timestamps


def build_ref2va_presentation(
    tokenizer,
    references,
    image_token_counts,
    video_block_token_counts,
    video_block_timestamps,
    prompt,
    include_prompt=True,
):
    """Label the visual inputs in packed order, then optionally append the prompt."""
    token_ids, token_tags = [], []

    def append(ids, tag):
        token_ids.extend(ids)
        token_tags.extend([tag] * len(ids))

    def text(value):
        append(tokenizer(value, add_special_tokens=False)["input_ids"], MINIMAX_H3_TEXT_TAG)

    def vision(pad_token, count):
        token = tokenizer.convert_tokens_to_ids
        ids = [token("<|vision_start|>"), *([token(pad_token)] * count), token("<|vision_end|>")]
        append(ids, MINIMAX_H3_VIDEO_TAG)

    image_index = video_index = 0
    for reference in references:
        if reference.kind == "image":
            text(f"<Picture {image_index + 1}>: ")
            vision("<|image_pad|>", image_token_counts[image_index])
            image_index += 1
        else:
            text(f"<Video {video_index + 1}>: ")
            for timestamp in video_block_timestamps[video_index]:
                text(f"<{timestamp:.1f} seconds>")
                vision("<|video_pad|>", video_block_token_counts[video_index])
            video_index += 1
    if include_prompt:
        text(prompt)
    return token_ids, token_tags
