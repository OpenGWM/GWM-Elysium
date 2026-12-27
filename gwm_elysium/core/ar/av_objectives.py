"""Map video and audio times through their shared noise level."""

import torch


def shift_sigma(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    if shift <= 0:
        raise ValueError("shift must be positive")
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def audio_times(video_times: torch.Tensor, video_shift: float, audio_shift: float) -> torch.Tensor:
    """Undo the video shift before applying the soundtrack shift."""
    sigma = (1.0 - video_times).double()
    normalized = sigma / (video_shift - (video_shift - 1.0) * sigma)
    return 1.0 - shift_sigma(normalized, audio_shift).to(video_times.dtype)
