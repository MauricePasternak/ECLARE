from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch
from typer.testing import CliRunner

from eclare.cli import app


class CommandTests(unittest.TestCase):
    def test_dry_run_accepts_thick_slices_only_and_does_not_create_output(self):
        with TemporaryDirectory() as root:
            source = Path(root) / "input.nii"
            out = Path(root) / "new" / "reconstructed.nii.gz"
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

    def test_main_writes_exact_output_and_espreso_sidecars_beside_it(self):
        from importlib import import_module

        eclare_main = import_module("eclare.main")
        with TemporaryDirectory() as root:
            source = Path(root) / "input.nii.gz"
            output = Path(root) / "results" / "custom.nii.gz"
            parsed = (
                np.ones((2, 2, 2), dtype=np.float32),
                2,
                np.ones(3),
                2,
                nib.Nifti1Header(),
                np.eye(4),
                0,
                1,
            )
            dataset = object()

            def espreso(_separation, _dataset, _device, psf_path, plot_path):
                self.assertEqual(psf_path, output.with_name("custom_espreso_psf.npy"))
                self.assertEqual(plot_path, output.with_name("custom_espreso_psf_plot.png"))
                psf_path.write_bytes(b"psf")
                plot_path.write_bytes(b"plot")
                return lambda: torch.ones(1), 0.25

            with (
                patch.object(eclare_main, "parse_device", return_value="cpu"),
                patch.object(eclare_main, "parse_image", return_value=parsed),
                patch.object(eclare_main, "TrainSet", return_value=dataset),
                patch.object(eclare_main, "run_espreso", side_effect=espreso),
                patch.object(
                    eclare_main,
                    "run_eclare",
                    return_value=(np.ones((2, 2, 2), dtype=np.float32), {}, 0.5),
                ),
                patch.object(eclare_main, "update_affine", return_value=np.eye(4)),
            ):
                eclare_main.main(
                    [
                        "--in-fpath",
                        str(source),
                        "--out-fpath",
                        str(output),
                        "--gpu-id",
                        "0",
                    ]
                )

            self.assertTrue(output.is_file())
            self.assertTrue(output.with_name("custom_espreso_psf.npy").is_file())
            self.assertTrue(output.with_name("custom_espreso_psf_plot.png").is_file())
