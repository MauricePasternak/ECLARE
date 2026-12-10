import pickle
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import torch
from radifox.utils.resize.pytorch import ResizeTorch, resize

from eclare.models.wdsr import WDSR
from eclare.utils.resize import TrainingResize
from eclare.utils.train_set import TrainSet


def count_grid_builds():
    return patch.object(
        ResizeTorch, "_format_coords", autospec=True, side_effect=ResizeTorch._format_coords
    )


class TrainingResizeTest(unittest.TestCase):
    def test_train_set_reuses_grid_for_distinct_patches(self):
        volume = np.arange(17 * 13 * 3, dtype=np.float32).reshape(17, 13, 3)
        dataset = TrainSet(volume, lr_axis=2, verbose=False)
        dataset.init_eclare((8, 6), torch.ones(1, 1, 1, 1), 1.7, 3, patch_sampling="uniform")
        with warnings.catch_warnings(), count_grid_builds() as builds:
            warnings.filterwarnings(
                "error",
                message="Using a non-tuple sequence for multidimensional indexing",
                category=UserWarning,
            )
            samples = [dataset[i] for i in range(len(dataset))]
        self.assertEqual(builds.call_count, 1)
        for low, high in samples:
            # The identity blur kernel leaves the sampled, augmented patch untouched.
            expected = resize(high.unsqueeze(0), (1.7, 1), order=3)
            torch.testing.assert_close(low, expected.squeeze(0), rtol=0, atol=0)

    def test_wdsr_matches_both_upstream_resizes_and_gradients_on_partial_batch(self):
        model = WDSR(n_resblocks=1, num_channels=4, scale=1.75)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.03)
        base = torch.linspace(0.1, 0.6, 3 * 5 * 7).reshape(3, 1, 5, 7).transpose(2, 3)
        batches = [x.detach().requires_grad_() for x in (base, 1 - base, base[:1])]
        with count_grid_builds() as builds:
            outputs = [model(batch) for batch in batches]
        self.assertEqual(builds.call_count, 2)
        with patch.object(TrainingResize, "forward", staticmethod(resize)):
            for batch, actual in zip(batches, outputs):
                expected = model(batch)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)
                inputs = (batch, model.head.weight, model.tail.conv0.weight)
                actual_grads = torch.autograd.grad(actual.square().sum(), inputs)
                expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
                torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)

    def test_shape_spacing_dtype_changes_do_not_reuse_incompatible_coordinates(self):
        resizer = TrainingResize()
        image = torch.linspace(-1, 1, 2 * 7 * 9).reshape(2, 1, 7, 9)
        cropped = image[..., :-1]
        # The two spacings round to the same output size, but the coordinates differ.
        cases = [
            (image, (1.70, 1)),
            (cropped, (1.70, 1)),
            (cropped, (1.74, 1)),
            (cropped.double(), (1.74, 1)),
        ]
        with count_grid_builds() as builds:
            outputs = [resizer(x, steps) for x, steps in cases]
        self.assertEqual(builds.call_count, len(cases))
        for actual, (x, steps) in zip(outputs, cases):
            torch.testing.assert_close(actual, resize(x, steps), rtol=0, atol=0)

    def test_inference_then_backward_and_cpu_autocast(self):
        resizer = TrainingResize()
        steps = (0.65, 1)
        image = torch.linspace(-1, 1, 35).reshape(1, 1, 7, 5).requires_grad_()
        with torch.inference_mode():
            resizer(image, steps)
        # Autograd cannot save an inference-mode grid for backward.
        resizer(image, steps).sum().backward()
        low_precision = image.detach().bfloat16().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with count_grid_builds() as builds:
                resizer(low_precision, steps)
                actual = resizer(low_precision, steps)
            expected = resize(low_precision, steps)
        self.assertEqual(builds.call_count, 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), low_precision),
            torch.autograd.grad(expected.sum(), low_precision),
            rtol=0, atol=0,
        )

    def test_workers_transfers_and_large_grids_start_cold(self):
        image = torch.ones(1, 1, 5, 7)
        steps = (1.25, 1)
        resizer = TrainingResize()
        resizer(image, steps)
        worker_copy = pickle.loads(pickle.dumps(resizer))
        with count_grid_builds() as builds:
            worker_copy(image, steps)
            resizer(image, steps)
            self.assertEqual(builds.call_count, 1)
            resizer.double().float()(image, steps)
            self.assertEqual(builds.call_count, 2)
        with patch.object(resizer, "_max_grid_bytes", 1), count_grid_builds() as builds:
            resizer(image, (1.5, 1))
            resizer(image, (1.5, 1))
            self.assertEqual(builds.call_count, 2)
