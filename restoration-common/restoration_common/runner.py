"""One-volume execution: validate first, run an isolated model, then verify its grid."""

import math
import os
import shlex
import subprocess
import sys

import nibabel as nib
import numpy as np
import typer

from .grid import affine_mm, grid_mismatch
from .volume import load_volume, read_mask, stage_input, write_masked


def restore(
    input_path,
    output_dir,
    *,
    suffix,
    expected_grid,
    backend,
    gpu_id,
    threads,
    output_mask=None,
    mask_dilate_mm=0,
    dry_run=False,
):
    """backend(input, output) returns [module, *args]; expected_grid(image) returns shape and mm affine."""
    try:
        source = input_path.expanduser().resolve()
        destination = output_dir.expanduser().absolute()
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Choose a new output directory: {destination}")
        if (
            not math.isfinite(mask_dilate_mm)
            or mask_dilate_mm < 0
            or (mask_dilate_mm and output_mask is None)
        ):
            raise ValueError("--mask-dilate-mm requires a finite nonnegative radius and an output mask")
        image, affine = load_volume(source, input_volume=True)
        original_affine = affine_mm(image)
        staged = not np.array_equal(original_affine, affine)
        stem = source.name.removesuffix(".gz").removesuffix(".nii")
        backend_input = source
        if staged:
            image.set_sform(affine, code=int(image.header["sform_code"]))
            backend_input = destination / f"{stem}.nii.gz"
            print(f"Using scanner qform; temporary backend input: {backend_input}", flush=True)
        grid = expected_grid(image)
        mask = (
            read_mask(output_mask, image, original_affine, mask_dilate_mm)
            if output_mask is not None
            else None
        )
        output = destination / f"{stem}_{suffix}.nii.gz"
        args = backend(backend_input, output)
        command = [sys.executable, "-I", "-B", "-m", "restoration_common.worker", *map(str, args)]
        print(f"Output: {output}\nCUDA device: {gpu_id}\n{shlex.join(command)}", flush=True)
        if mask is not None:
            print(
                f"Post-restoration mask: {output_mask}; dilation {mask_dilate_mm:g} mm; raw output retained.",
                flush=True,
            )
        if dry_run:
            return

        import torch

        if not torch.cuda.is_available() or not 0 <= gpu_id < torch.cuda.device_count():
            raise ValueError(f"CUDA device {gpu_id} unavailable; CPU fallback is disabled")
        print(
            f"GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}; PyTorch {torch.__version__}", flush=True
        )
        env = os.environ.copy()
        visible = env.get("CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[gpu_id].strip() if visible else str(gpu_id)
        for key in ("PYTHONHOME", "PYTHONPATH", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"):
            env.pop(key, None)
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
        ):
            env[key] = str(threads)
        env.update(TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
        destination.mkdir(parents=True, exist_ok=False)
        try:
            if staged:
                stage_input(image, backend_input)
            status = subprocess.run(command, env=env, check=False).returncode
        finally:
            if staged:
                backend_input.unlink(missing_ok=True)
        if status:
            typer.echo(f"Restoration failed; partial outputs retained in {destination}", err=True)
            raise typer.Exit(status if status > 0 else 128 - status)
        result, result_affine = load_volume(output)
        mismatch = grid_mismatch(grid, (result.shape, result_affine))
        if mismatch:
            raise ValueError(f"Unexpected restoration output grid: {mismatch}")
        if mask is not None:
            write_masked(mask, image, result, output)
        print(f"Done: {output}", flush=True)
    except (ValueError, OSError, EOFError, nib.filebasedimages.ImageFileError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
