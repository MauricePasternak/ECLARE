from io import StringIO
import unittest
from unittest.mock import patch

import torch

from eclare.utils.misc_utils import LossProgBar


class LossProgressTest(unittest.TestCase):
    def test_reads_only_latest_losses_on_display_and_close(self):
        output = StringIO()
        bar = LossProgBar(
            7, 3, ["loss", "extra"], miniters=6, mininterval=0, disable=False, file=output
        )
        reads = []
        item = torch.Tensor.item

        def read_scalar(tensor):
            self.assertFalse(tensor.requires_grad)
            value = item(tensor)
            reads.append(value)
            return value

        with patch.object(torch.Tensor, "item", read_scalar):
            with patch.object(bar.pbar, "set_postfix", wraps=bar.pbar.set_postfix) as postfix:
                with bar:
                    bar.update({"loss": torch.tensor(9.0), "extra": torch.tensor(0.0)})
                    self.assertEqual(reads, [])
                    postfix.assert_not_called()

                    bar.update({"loss": torch.tensor(2.0, requires_grad=True)})
                    self.assertEqual(reads, [2.0, 0.0])
                    self.assertIn("6/7", output.getvalue())
                    self.assertIn("loss=2.0000, extra=0.0000", output.getvalue())

                    bar.update({"loss": torch.tensor(1.0)}, n=1)
                    self.assertEqual(postfix.call_count, 1)
                self.assertEqual(postfix.call_count, 2)
            bar.close()
        self.assertEqual(reads, [2.0, 0.0, 1.0])
        self.assertEqual(bar.pbar.n, 7)
        final_line = output.getvalue().split("\r")[-1]
        self.assertIn("7/7", final_line)
        self.assertIn("loss=1.0000, extra=0.0000", final_line)

    def test_disabled_bar_counts_partial_batch_without_readbacks(self):
        output = StringIO()
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected readback")):
            with LossProgBar(5, 3, ["loss"], disable=True, file=output) as bar:
                bar.update({"loss": torch.tensor(1.0)})
                bar.update({"loss": torch.tensor(2.0)})
        self.assertEqual(bar.pbar.n, 5)
        self.assertEqual(output.getvalue(), "")
