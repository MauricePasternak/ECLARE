from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import nibabel as nib
import numpy as np
from typer.testing import CliRunner

from eclare.cli import app


class CommandTests(unittest.TestCase):
    def test_dry_run_accepts_thick_slices_only_and_does_not_create_output(self):
        with TemporaryDirectory() as root:
            source, out = Path(root) / "input.nii", Path(root) / "new"
            data = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
            args = ["-i", str(source), "-o", str(out), "--dry-run"]
            nib.save(nib.Nifti1Image(data, np.eye(4)), source)
            result = CliRunner().invoke(app, args)
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn("coarser through-plane", result.output)
            nib.save(nib.Nifti1Image(data, np.diag([1, 1, 3, 1])), source)
            result = CliRunner().invoke(app, args)
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("--batch-size 128 --n-patches 1000000", result.output)
            self.assertFalse(out.exists())
