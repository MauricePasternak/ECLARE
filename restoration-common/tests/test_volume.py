import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from restoration_common.grid import affine_mm
from restoration_common.volume import load_volume, read_mask, stage_input, write_masked


class VolumeTests(unittest.TestCase):
    def test_scanner_roundoff_preserves_scaled_samples_and_accepts_original_grid_mask(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            samples = np.arange(256 * 4 * 5, dtype=np.int16).reshape(256, 4, 5)
            scanner = np.diag([0.9375, 0.9375, 3, 1])
            rounded = scanner.copy()
            rounded[1, 0] = 2e-5
            src = nib.Nifti1Image(samples, scanner)
            src.set_qform(scanner, code=1)
            src.set_sform(rounded, code=1)
            src.header.set_slope_inter(2.5, -7)
            nib.save(src, root / "input.nii")
            binary = np.zeros(samples.shape, dtype=np.uint8)
            binary[:, 0, :] = 1
            nib.save(nib.Nifti1Image(binary, rounded), root / "mask.nii")

            image, working = load_volume(root / "input.nii", input_volume=True)
            original = affine_mm(image)
            np.testing.assert_array_equal(working, scanner)
            self.assertFalse(np.array_equal(original, working))
            image.set_sform(working, code=1)
            stage_input(image, root / "staged.nii.gz")
            staged = nib.load(root / "staged.nii.gz")
            np.testing.assert_array_equal(staged.get_fdata(), samples * 2.5 - 7)
            np.testing.assert_array_equal(staged.affine, scanner)
            mask = read_mask(root / "mask.nii", image, original, radius=0)
            write_masked(mask, image, staged, root / "staged.nii.gz")
            masked = nib.load(root / "staged_masked.nii.gz")
            np.testing.assert_array_equal(masked.get_fdata(), np.where(binary, samples * 2.5 - 7, 0))
            np.testing.assert_array_equal(masked.affine, scanner)
