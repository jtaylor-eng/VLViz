"""Activation capture and patching via forward hooks."""

from contextlib import contextmanager
from typing import Callable

import torch
from torch import Tensor, nn


def _first(x):
    return x[0] if isinstance(x, (tuple, list)) else x


@contextmanager
def capture(taps: dict[str, tuple]):
    """Yield a dict filled with {site: detached activation} on each forward.

    taps: site -> (module, "in" | "out") or (module, "in" | "out", fn). Tuple outputs are
    read at element 0; inputs are read from the first positional arg, else the first tensor
    kwarg. fn, when given, maps the raw output (or that input tensor) to the activation.
    A module called several times in one forward keeps its last call.
    """
    acts: dict[str, Tensor] = {}
    handles = []

    def out_hook(site, fn):
        def hook(module, args, output):
            acts[site] = (fn(output) if fn else _first(output)).detach()

        return hook

    def in_hook(site, fn):
        def hook(module, args, kwargs):
            x = args[0] if args else next(v for v in kwargs.values() if torch.is_tensor(v))
            acts[site] = (fn(x) if fn else x).detach()

        return hook

    try:
        for site, (module, where, *fn) in taps.items():
            fn = fn[0] if fn else None
            if where == "out":
                handles.append(module.register_forward_hook(out_hook(site, fn)))
            elif where == "in":
                handles.append(module.register_forward_pre_hook(in_hook(site, fn), with_kwargs=True))
            else:
                raise ValueError(f"{site}: tap must be 'in' or 'out', got {where!r}")
        yield acts
    finally:
        for h in handles:
            h.remove()


@contextmanager
def patch(module: nn.Module, fn: Callable[[Tensor], Tensor]):
    """Replace a module's output with fn(output) while active (element 0 of tuple outputs).

    Building block for adapter conditions (zero/mean ablation, resample patching).
    """

    def hook(mod, args, output):
        if isinstance(output, tuple):
            return (fn(output[0]), *output[1:])
        return fn(output)

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
