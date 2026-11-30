"""Isolate backend imports and GPU state from other models in the same environment."""

import runpy
import sys


if __name__ == "__main__":
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required; CPU fallback is disabled")
    module = sys.argv.pop(1)
    runpy.run_module(module, run_name="__main__", alter_sys=True)
