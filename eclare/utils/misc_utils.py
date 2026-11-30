from threading import get_ident

import torch
from tqdm.auto import tqdm


def parse_device(gpu_id):
    if torch.cuda.is_available() and gpu_id >= 0:
        device = torch.device(f"cuda:{gpu_id}")
    else:
        print("GPU index not provided or no GPU support currently available.")
        print("!!! Running on CPU !!!")
        device = torch.device("cpu")
    return device


class _LossTqdm(tqdm):
    def __init__(self, loss_names, precision, **kwargs):
        self.values = dict.fromkeys(loss_names)
        self._pending = {}
        self._producer = None
        self.precision = precision
        super().__init__(**kwargs)

    def update_losses(self, loss_dict, n):
        if self.disable:
            self.n += n  # disabled tqdm does not advance its counter
            return
        self._producer = get_ident()
        for name, value in loss_dict.items():
            self._pending[name] = value.detach() if torch.is_tensor(value) else value
        self.update(n)

    def display(self, msg=None, pos=None, **kwargs):
        # Resolve losses on the training thread's refresh (including the final
        # line). tqdm's monitor thread can redraw the last postfix independently.
        if (
            self._pending
            and get_ident() == self._producer
            and msg is None
            and not kwargs.get("close")
        ):
            pending, self._pending = self._pending, {}
            for name, value in pending.items():
                self.values[name] = value.item() if torch.is_tensor(value) else value
            self.set_postfix(
                {
                    name: f"{value:.{self.precision}f}"
                    for name, value in self.values.items()
                    if value is not None
                },
                refresh=False,
            )
        return super().display(msg=msg, pos=pos, **kwargs)

    def close(self):
        super().close()
        self._pending.clear()  # a hidden final line did not consume pending tensors


class LossProgBar:
    def __init__(self, total, update_amount, loss_names, precision=4, **tqdm_kwargs):
        self.total = total
        self.update_amount = update_amount
        self.pbar = _LossTqdm(loss_names, precision, total=total, **tqdm_kwargs)
        self.pbar_dict = self.pbar.values

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        self.pbar.close()

    def update(self, loss_dict, n=None):
        if n is None:
            n = self.update_amount
            if self.total is not None:
                n = min(n, self.total - self.pbar.n)
        self.pbar.update_losses(loss_dict, n)
