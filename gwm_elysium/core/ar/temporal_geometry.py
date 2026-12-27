"""Temporal coordinates shared by configurable AR chunks and the H3 codec.

AR chunks are an attention/generation choice.  The pretrained codec keeps
its native independent 17-pixel-frame / five-latent-frame groups.  Within
each group the causal encoder's last pixel dependency is 0, 4, 8, 12, 16;
consequently one latent initially represents one pixel frame, then each
subsequent latent represents four.  These coordinates, rather than a
rounded ``chunk_latent_frames * 17 / 5``, define every condition boundary.
"""

from __future__ import annotations

H3_PIXEL_FRAMES_PER_CODEC_CHUNK = 17
H3_LATENT_FRAMES_PER_CODEC_CHUNK = 5
H3_TEMPORAL_COMPRESSION_RATIO = 4


def _integer(value: int, name: str, *, positive: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < int(positive):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be a {qualifier} integer")
    return value


def h3_pixel_frames_for_latents(latent_frames: int) -> int:
    """Return the exact causal pixel-prefix length for ``latent_frames``.

    For example prefixes of 3, 5, 6 and 9 latents cover 9, 17, 18 and 30
    pixels respectively.  Zero is accepted for the beginning of a stream.
    This is also the native decoder's output length after end padding is
    removed; it does not change the VAE's encoding/tail-drop recipe.
    """
    _integer(latent_frames, "latent_frames")
    groups, remainder = divmod(latent_frames, H3_LATENT_FRAMES_PER_CODEC_CHUNK)
    return groups * H3_PIXEL_FRAMES_PER_CODEC_CHUNK + (
        (remainder - 1) * H3_TEMPORAL_COMPRESSION_RATIO + 1 if remainder else 0
    )


def aligned_latent_frames(raw_latent_frames: int, chunk_latent_frames: int) -> int:
    """Retain only complete codec groups, then complete configured AR chunks.

    A 17n + 5 frame input leaves two trailing latents. Discard them before
    aligning the remaining rows to the attention grid.
    """
    _integer(raw_latent_frames, "raw_latent_frames")
    _integer(chunk_latent_frames, "chunk_latent_frames", positive=True)
    codec_complete = raw_latent_frames // H3_LATENT_FRAMES_PER_CODEC_CHUNK * H3_LATENT_FRAMES_PER_CODEC_CHUNK
    return codec_complete // chunk_latent_frames * chunk_latent_frames


def covered_chunks(pixel_frames: int, chunk_latent_frames: int) -> int:
    """Count complete AR chunks whose causal pixel prefix fits real media."""
    groups, remaining = divmod(pixel_frames, H3_PIXEL_FRAMES_PER_CODEC_CHUNK)
    partial = (remaining - 1) // H3_TEMPORAL_COMPRESSION_RATIO + 1 if remaining else 0
    return (groups * H3_LATENT_FRAMES_PER_CODEC_CHUNK + partial) // chunk_latent_frames


def min_video_frames_for_chunk(chunk_latent_frames: int) -> int:
    """Minimum native ``17*n+5`` data bucket retaining one complete AR chunk.

    The additional five input pixels provide the native trailing two
    latent rows that the existing training convention discards.  They
    are not an AR-chunk or decoder padding change.
    """
    _integer(chunk_latent_frames, "chunk_latent_frames", positive=True)
    groups = (chunk_latent_frames + H3_LATENT_FRAMES_PER_CODEC_CHUNK - 1) // H3_LATENT_FRAMES_PER_CODEC_CHUNK
    return groups * H3_PIXEL_FRAMES_PER_CODEC_CHUNK + 5


def chunk_pixel_range(chunk_id: int, chunk_latent_frames: int) -> tuple[int, int]:
    """Return the half-open source/output pixel interval of one AR chunk."""
    _integer(chunk_id, "chunk_id")
    _integer(chunk_latent_frames, "chunk_latent_frames", positive=True)
    return (
        h3_pixel_frames_for_latents(chunk_id * chunk_latent_frames),
        h3_pixel_frames_for_latents((chunk_id + 1) * chunk_latent_frames),
    )


def snap_pixel_to_chunk(pixel: int, chunk_latent_frames: int) -> int:
    """Nearest AR chunk boundary of a pixel switch point; a tie keeps the earlier segment (later chunk)."""
    _integer(pixel, "pixel")
    _integer(chunk_latent_frames, "chunk_latent_frames", positive=True)
    chunk = 0
    while chunk_pixel_range(chunk, chunk_latent_frames)[1] <= pixel:
        chunk += 1
    start, stop = chunk_pixel_range(chunk, chunk_latent_frames)
    return chunk + 1 if pixel - start >= stop - pixel else chunk


def plan_text_event_segments(clip_frames, chunk_latent_frames: int, total_chunks: int, min_segment_chunks: int = 1):
    """Chunk-aligned segments of consecutive clips: ``(segments, event_of_chunk)``.

    ``segments`` lists ``(chunk_start, chunk_stop, pixel_start, pixel_stop, clip)`` of the kept clips;
    the first segment is clip 0 (global text only) and segment i>0 is event i-1, carrying the prompt that
    precedes clip ``clip``. Switch points snap to the nearest chunk boundary. A segment shorter than
    ``min_segment_chunks`` is dropped (its frames join the previous segment) except the first, which delays the
    next switch; segments past ``total_chunks`` are cut from the tail.
    """
    _integer(chunk_latent_frames, "chunk_latent_frames", positive=True)
    _integer(total_chunks, "total_chunks", positive=True)
    _integer(min_segment_chunks, "min_segment_chunks", positive=True)
    clip_frames = [_integer(int(f), "clip_frames", positive=True) for f in clip_frames]
    if not clip_frames:
        raise ValueError("Text event planning needs at least one clip")
    starts, clips, boundary = [0], [0], 0
    for clip, frames in enumerate(clip_frames[:-1], start=1):
        boundary += frames
        start = snap_pixel_to_chunk(boundary, chunk_latent_frames)
        while start - starts[-1] < min_segment_chunks:
            if len(starts) == 1:
                start = min_segment_chunks
                break
            starts.pop()
            clips.pop()
        starts.append(start)
        clips.append(clip)
    while len(starts) > 1 and total_chunks - starts[-1] < min_segment_chunks:
        starts.pop()
        clips.pop()
    bounds = starts + [total_chunks]
    segments = tuple(
        (
            a,
            b,
            h3_pixel_frames_for_latents(a * chunk_latent_frames),
            h3_pixel_frames_for_latents(b * chunk_latent_frames),
            clip,
        )
        for a, b, clip in zip(bounds[:-1], bounds[1:], clips, strict=True)
    )
    event_of_chunk = tuple(i - 1 for i, (a, b, *_) in enumerate(segments) for _ in range(a, b))
    return segments, event_of_chunk
