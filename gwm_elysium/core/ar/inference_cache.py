"""Cache pre-RoPE condition rows on the host until their last visible chunk."""

from dataclasses import dataclass, field

import torch

from .layout_types import OmniARLayout
from .visibility import condition_key_spans


@dataclass
class H3ConditionKVCache:
    layout: OmniARLayout
    device: str | torch.device = "cpu"
    layers: dict = field(default_factory=dict)  # layer -> [(start, stop, last reading chunk, key, value)]
    ready: bool = False

    def __post_init__(self):
        last = torch.full((self.layout.prefix_rows,), -1)
        for chunk in range(self.layout.num_chunks):
            for start, stop in condition_key_spans(self.layout, chunk):
                last[start:stop] = chunk
        chunks, counts = torch.unique_consecutive(last, return_counts=True)
        stops = counts.cumsum(0).tolist()
        self.runs = [
            (stop - count, stop, chunk)
            for chunk, count, stop in zip(chunks.tolist(), counts.tolist(), stops, strict=True)
            if chunk >= 0
        ]

    def store(self, layer, key, value):
        if torch.is_grad_enabled() or self.ready or layer in self.layers:
            raise RuntimeError("Condition K/V may be recorded once in a no-grad rollout")
        if key.ndim != 4 or key.shape != value.shape or key.shape[1] != self.layout.prefix_rows:
            raise ValueError("Condition cache geometry differs from the complete prefix")
        self.layers[layer] = [
            (
                start,
                stop,
                chunk,
                key[:, start:stop].detach().to(self.device, copy=True),
                value[:, start:stop].detach().to(self.device, copy=True),
            )
            for start, stop, chunk in self.runs
        ]

    def finish(self, num_layers):
        if self.ready or set(self.layers) != set(range(num_layers)):
            raise RuntimeError("Condition K/V capture did not cover every transformer layer")
        self.ready = True

    def select(self, layer, spans, *, device):
        """One K and one V tensor per requested span (callers rotate each with that span's positions)."""
        if not self.ready or torch.is_grad_enabled():
            raise RuntimeError("Condition K/V reads require a completed no-grad capture")
        keys, values = [], []
        for start, stop in spans:
            if not 0 <= start < stop <= self.layout.prefix_rows:
                raise ValueError("Condition cache read escaped its prefix")
            span_keys, span_values = [], []
            for a, b, _, key, value in self.layers[layer]:  # runs in row order
                low, high = max(a, start), min(b, stop)
                if low < high:
                    span_keys.append(key[:, low - a : high - a].to(device))
                    span_values.append(value[:, low - a : high - a].to(device))
            if sum(k.shape[1] for k in span_keys) != stop - start:
                raise RuntimeError("Condition cache read a released row")
            # A span crossing release runs (e.g. text + chunk-0 control) is copied once into one tensor.
            keys.append(span_keys[0] if len(span_keys) == 1 else torch.cat(span_keys, dim=1))
            values.append(span_values[0] if len(span_values) == 1 else torch.cat(span_values, dim=1))
        return keys, values

    def release(self, chunk):
        """Drop the rows no target chunk after `chunk` reads."""
        self.layers = {layer: [run for run in runs if run[2] > chunk] for layer, runs in self.layers.items()}

    def clear(self):
        self.layers.clear()
        self.ready = False
