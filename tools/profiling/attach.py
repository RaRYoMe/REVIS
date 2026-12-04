"""Instance-level timing hooks. Restored after profiling; off by default."""

from __future__ import annotations

from typing import Callable, List, Optional


def _wrap(obj, name: str, wrapper_factory: Callable) -> Optional[object]:
    orig = getattr(obj, name, None)
    if orig is None:
        return None
    setattr(obj, name, wrapper_factory(orig))
    return orig


def attach_stage_hooks(model, timer, strategy: str) -> Callable[[], None]:
    """Wrap decoder / reflector / backbone methods. Returns a restorer."""
    restores: List[Callable[[], None]] = []
    raw = model.module if hasattr(model, "module") else model
    backbone = raw.backbone
    decoder = backbone.decoder
    reflector = getattr(decoder, "query_reflector", None)
    state = {"obs": 0, "blocks": 0, "step": 0}

    def bind(obj, name, fn):
        orig = getattr(obj, name)
        setattr(obj, name, fn(orig))
        restores.append(lambda o=obj, n=name, v=orig: setattr(o, n, v))

    def begin_step():
        state["obs"] = 0
        state["blocks"] = 0
        state["step"] += 1

    decoder._profiling_begin_step = begin_step

    if hasattr(backbone, "dinov2_forward"):
        bind(
            backbone,
            "dinov2_forward",
            lambda orig: (lambda *a, **k: _timed(timer, "encoder", True, orig, *a, **k)),
        )

    bind(
        decoder,
        "forward",
        lambda orig: (lambda *a, **k: _timed(timer, "decoder_total", True, orig, *a, **k)),
    )

    def wrap_run_blocks(orig):
        def wrapped(x_frame, blocks, start, end, H, W, pe, aux_start=None):
            idx = state["blocks"]
            state["blocks"] += 1
            track = int(getattr(decoder, "suspect_track_layers", 0) or 0)
            n_blocks = len(blocks)
            if start == 0 and end == n_blocks:
                name = "B_frame0_decoder"
            elif start == 0 and track and end == track:
                name = "E_track"
            elif track and start == track:
                name = "I_rest"
            else:
                name = f"blocks_{start}_{end}"
            with timer.stage(name, cuda=True):
                return orig(x_frame, blocks, start, end, H, W, pe, aux_start)
        return wrapped

    bind(decoder, "_run_blocks", wrap_run_blocks)

    if reflector is not None and hasattr(reflector, "observe"):
        bind(
            reflector,
            "observe",
            lambda orig: (
                lambda *a, **k: _timed(timer, "observe", True, orig, *a, **k)
            ),
        )
    if hasattr(decoder, "_run_adaptive_pareto_frame"):
        bind(
            decoder,
            "_run_adaptive_pareto_frame",
            lambda orig: (
                lambda *a, **k: _timed(timer, "revis_frame", True, orig, *a, **k)
            ),
        )

    bind(
        decoder,
        "_commit_query_memory",
        lambda orig: (
            lambda *a, **k: _timed(timer, "J_memory_write", True, orig, *a, **k)
        ),
    )
    bind(
        decoder,
        "_predict",
        lambda orig: (lambda *a, **k: _timed(timer, "J_heads", True, orig, *a, **k)),
    )

    bind(
        raw,
        "prepare_targets",
        lambda orig: (
            lambda *a, **k: _timed(timer, "K_prepare_targets", True, orig, *a, **k)
        ),
    )
    bind(
        raw.criterion,
        "forward",
        lambda orig: (lambda *a, **k: _timed(timer, "K_loss", True, orig, *a, **k)),
    )

    def restore():
        for fn in reversed(restores):
            fn()
        if hasattr(decoder, "_profiling_begin_step"):
            delattr(decoder, "_profiling_begin_step")

    return restore


def _timed(timer, name, cuda, orig, *args, **kwargs):
    with timer.stage(name, cuda=cuda):
        return orig(*args, **kwargs)
