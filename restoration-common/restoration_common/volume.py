"""Read and verify native grids without reorienting or resampling input images."""

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.ndimage import distance_transform_edt

from .grid import affine_mm, grid_mismatch, is_orthogonal, load_spatial_image, spatial_units


def load_volume(path, *, input_volume=False):
    if not path.is_file() or not path.name.endswith((".nii", ".nii.gz")):
        raise ValueError(f"Expected a .nii or .nii.gz file: {path}")
    image, affine = load_spatial_image(path, prefer_scanner_qform=input_volume)
    if isinstance(image.header, nib.Nifti2Header) or len(image.shape) != 3 or min(image.shape) < 2:
        raise ValueError(f"Expected a scalar 3D NIfTI-1 without singleton axes: {path}")
    dtype = image.get_data_dtype()
    if np.issubdtype(dtype, np.complexfloating) or dtype.fields:
        raise ValueError(f"Expected real scalar intensities: {path}")
    values = image.get_fdata(dtype=np.float32)
    if not np.isfinite(values).all() or (input_volume and np.ptp(values) == 0):
        raise ValueError(f"Invalid intensities (nonfinite or constant input): {path}")
    if not is_orthogonal(affine) or spatial_units(image) not in ("mm", "unknown"):
        raise ValueError(f"Expected an orthogonal voxel grid in mm: {path}")
    return image, affine


def stage_input(image, path):
    # Preserve stored samples and their on-disk scaling when reconciling sform.
    staged = nib.Nifti1Image(image.dataobj.get_unscaled(), None, image.header)
    staged.header.set_slope_inter(image.dataobj.slope, image.dataobj.inter)
    nib.save(staged, path)


def nifti_stem(path):
    name = path.name
    return name.removesuffix(".nii.gz").removesuffix(".nii")


def masked_output_paths(output):
    stem = nifti_stem(output)
    return (
        output.with_name(f"{stem}_mask.nii.gz"),
        output.with_name(f"{stem}_masked.nii.gz"),
    )


def read_mask(path, image, original_affine, radius):
    mask, affine = load_spatial_image(path.expanduser(), prefer_scanner_qform=True)
    if mask.get_data_dtype().kind not in "biuf":
        raise ValueError("Output mask must contain real binary values")
    for candidate in (affine_mm(image), original_affine):
        if not grid_mismatch((image.shape, candidate), (mask.shape, affine)):
            break
    else:
        raise ValueError("Output mask grid does not match input")
    values = mask.get_fdata(dtype=np.float32)
    if not np.isin(values, (0, 1)).all() or not np.any(values):
        raise ValueError("Output mask must be nonempty and binary (0/1)")
    binary = values.astype(bool)
    if radius:
        if spatial_units(image) != "mm":
            raise ValueError("--mask-dilate-mm requires explicit mm units")
        if not binary.all():
            spacing = nib.affines.voxel_sizes(affine_mm(image))
            binary |= distance_transform_edt(~binary, sampling=spacing) <= radius
    return binary


def write_masked(mask, image, result, output):
    mask_image = nib.Nifti1Image(mask.astype(np.uint8), image.affine)
    binary = resample_from_to(mask_image, (result.shape, result.affine), order=0).get_fdata() > 0
    masked = np.where(binary, result.get_fdata(dtype=np.float32), np.float32(0))
    mask_path, masked_path = masked_output_paths(output)
    for values, path in (
        (binary.astype(np.uint8), mask_path),
        (masked, masked_path),
    ):
        obj = nib.Nifti1Image(values, None, result.header.copy())
        obj.set_data_dtype(values.dtype)
        obj.header.set_slope_inter(1, 0)
        nib.save(obj, path)
