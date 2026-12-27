"""Lazy, optional compilation for small inference kernels."""

import os
import warnings

import torch


class CompiledOp:
    """Try compilation once per kernel. A compiler failure leaves the eager operation available."""

    def __init__(self, function, *, dynamic=False, fullgraph=False):
        self.function = function
        self.dynamic = dynamic
        self.fullgraph = fullgraph
        self.enabled = os.getenv("GWM_COMPILE", "auto").strip().lower() not in {"0", "off", "false", "no"}
        self.compiled = None

    def __call__(self, *args, use_compile=True, **kwargs):
        if self.enabled and use_compile:
            try:
                if self.compiled is None:
                    self.compiled = torch.compile(self.function, dynamic=self.dynamic, fullgraph=self.fullgraph)
                return self.compiled(*args, **kwargs)
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, ImportError, OSError) as error:
                self.enabled = False
                self.compiled = None
                warnings.warn(f"Running {self.function.__name__} eagerly after a compiler error: {error}", stacklevel=2)
        return self.function(*args, **kwargs)
