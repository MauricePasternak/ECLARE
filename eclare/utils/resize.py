import torch
from radifox.utils.resize.pytorch import ResizeTorch, resize
from torch import nn


class TrainingResize(nn.Module):
    """Reuse one radifox 2D sampling grid per training site and worker."""

    _max_grid_bytes = 8 * 1024 * 1024

    def __init__(self):
        super().__init__()
        self._entry = None

    def _apply(self, fn, recurse=True):
        # Rebuild coordinates in the destination precision; never cast a cached grid.
        self._entry = None
        return super()._apply(fn, recurse)

    def __getstate__(self):
        # Spawned DataLoader workers and serialized models start with an empty cache.
        state = super().__getstate__()
        state["_entry"] = None
        return state

    def forward(self, image, dxyz, order=3):
        if (
            not self.training
            or torch.is_inference_mode_enabled()
            or torch.compiler.is_compiling()
            or torch.jit.is_tracing()
            or type(image) is not torch.Tensor
            or image.ndim != 4
            or image.device.type not in ("cpu", "cuda")
            or image.layout != torch.strided
            or not isinstance(dxyz, tuple)
            or len(dxyz) != 2
            or not all(type(step) in (float, int) for step in dxyz)
        ):
            self._entry = None
            return resize(image, dxyz, order=order)

        # radifox formats coordinates like the input, under the caller's autocast.
        device = image.device
        amp_dtype = (
            torch.get_autocast_dtype(device.type)
            if torch.is_autocast_enabled(device.type)
            else None
        )
        stream = torch.cuda.current_stream(device) if image.is_cuda else None
        key = (image.shape[2:], dxyz, image.dtype, device, amp_dtype, stream)
        entry = self._entry
        batch_size = image.size(0)
        if entry is not None and entry[0] == key and batch_size <= entry[1].size(0):
            coords = entry[1]
            sampler = ResizeTorch(image, dxyz, order=order)
            # radifox repeats identical coordinates per batch element. A prefix
            # has the original contiguous layout, including for the last batch.
            sampler._coords = coords if batch_size == coords.size(0) else coords[:batch_size]
            sampler._resize()
            return sampler.result

        result, coords = resize(image, dxyz, order=order, return_coords=True)
        self._entry = (key, coords) if coords.nbytes <= self._max_grid_bytes else None
        return result
