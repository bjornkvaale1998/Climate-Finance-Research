from __future__ import annotations


def get_array_module(prefer_gpu: bool = False):
    """Return NumPy or CuPy.

    Colab users can install CuPy and set ``prefer_gpu=True``. The optimizers in
    this package are NumPy based by default because portfolio dimensions are
    often modest; GPU acceleration is most useful for larger bootstrap scenario
    evaluations and very large populations.
    """
    if not prefer_gpu:
        import numpy as np

        return np
    try:
        import cupy as cp

        return cp
    except Exception:
        import numpy as np

        return np
