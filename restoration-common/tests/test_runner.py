from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch
import typer

from restoration_common.grid import affine_mm
from restoration_common.runner import restore


class RunnerTests(TestCase):
    def test_writes_the_result_to_the_exact_output_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.nii.gz"
            output = root / "nested" / "result.nii.gz"
            sidecar = root / "nested" / "result_info.txt"
            image = nib.Nifti1Image(np.arange(64, dtype=np.float32).reshape(4, 4, 4), np.eye(4))
            nib.save(image, source)
            staged_paths = []

            def backend(input_path, output_path):
                staged_paths.append((input_path, output_path))
                return ["test-backend"]

            def run_backend(command, env, check):
                staged_output = staged_paths[-1][1]
                self.assertNotEqual(staged_output, output)
                self.assertEqual(staged_output.name, output.name)
                nib.save(nib.load(source), staged_output)
                (staged_output.parent / sidecar.name).write_text("sidecar")
                return SimpleNamespace(returncode=0)

            with (
                patch("restoration_common.runner.subprocess.run", side_effect=run_backend),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.device_count", return_value=1),
                patch("torch.cuda.get_device_name", return_value="test GPU"),
            ):
                restore(
                    source,
                    output,
                    expected_grid=lambda result: (result.shape, affine_mm(result)),
                    backend=backend,
                    sidecar_outputs=(sidecar,),
                    gpu_id=0,
                    threads=1,
                )

            self.assertTrue(output.is_file())
            self.assertTrue(sidecar.is_file())
            self.assertEqual(set(output.parent.iterdir()), {output, sidecar})

    def test_refuses_to_overwrite_an_existing_output_file(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.nii.gz"
            output = root / "result.nii.gz"
            nib.save(
                nib.Nifti1Image(np.arange(64, dtype=np.float32).reshape(4, 4, 4), np.eye(4)),
                source,
            )
            output.write_bytes(b"user data")

            with self.assertRaises(typer.Exit):
                restore(
                    source,
                    output,
                    expected_grid=lambda result: (result.shape, affine_mm(result)),
                    backend=lambda *_: self.fail("backend must not run"),
                    gpu_id=0,
                    threads=1,
                )

            self.assertEqual(output.read_bytes(), b"user data")
