"""One-volume execution: validate first, run an isolated model, then verify its grid."""

import math
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import typer

from .grid import affine_mm, grid_mismatch
from .volume import load_volume, masked_output_paths, read_mask, stage_input, write_masked


def restore(
    input_path,
    output_path,
    *,
    expected_grid,
    backend,
    gpu_id,
    threads,
    sidecar_outputs=(),
    output_mask=None,
    mask_dilate_mm=0,
    dry_run=False,
):
    """Run a backend for one input and write its verified result to an exact NIfTI path."""
    try:
        source = input_path.expanduser().resolve()
        destination = output_path.expanduser().absolute()
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Choose a new output file: {destination}")
        if not destination.name.endswith((".nii", ".nii.gz")):
            raise ValueError(f"Expected an output .nii or .nii.gz file: {destination}")
        sidecars = tuple(Path(path).expanduser().absolute() for path in sidecar_outputs)
        if any(path.parent != destination.parent for path in sidecars):
            raise ValueError("Additional output files must be beside the requested NIfTI")
        if len({destination, *sidecars}) != 1 + len(sidecars):
            raise ValueError("Output paths must be distinct")
        if (
            not math.isfinite(mask_dilate_mm)
            or mask_dilate_mm < 0
            or (mask_dilate_mm and output_mask is None)
        ):
            raise ValueError("--mask-dilate-mm requires a finite nonnegative radius and an output mask")
        image, affine = load_volume(source, input_volume=True)
        original_affine = affine_mm(image)
        staged = not np.array_equal(original_affine, affine)
        if staged:
            image.set_sform(affine, code=int(image.header["sform_code"]))
            print("Scanner qform differs; the backend input will be staged beside the output.", flush=True)
        grid = expected_grid(image)
        mask = (
            read_mask(output_mask, image, original_affine, mask_dilate_mm)
            if output_mask is not None
            else None
        )
        mask_sidecars = masked_output_paths(destination) if mask is not None else ()
        planned_outputs = (destination, *sidecars, *mask_sidecars)
        if len(set(planned_outputs)) != len(planned_outputs):
            raise ValueError("Output paths must be distinct")
        for path in planned_outputs:
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        preflight_args = backend(source, destination)
        preflight_command = [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "restoration_common.worker",
            *map(str, preflight_args),
        ]
        print(f"Output: {destination}\nCUDA device: {gpu_id}", flush=True)
        if mask is not None:
            print(
                f"Post-restoration mask: {output_mask}; dilation {mask_dilate_mm:g} mm; raw output retained.",
                flush=True,
            )
        if dry_run:
            print(shlex.join(preflight_command), flush=True)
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
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as scratch:
            scratch_dir = Path(scratch)
            staged_output = scratch_dir / destination.name
            backend_input = source
            if staged:
                backend_input = scratch_dir / "input.nii.gz"
                stage_input(image, backend_input)
            args = backend(backend_input, staged_output)
            command = [
                sys.executable,
                "-I",
                "-B",
                "-m",
                "restoration_common.worker",
                *map(str, args),
            ]
            print(shlex.join(command), flush=True)
            status = subprocess.run(command, env=env, check=False).returncode
            if status:
                typer.echo(
                    f"Restoration failed (exit {status}); staged outputs discarded.",
                    err=True,
                )
                raise typer.Exit(status if status > 0 else 128 - status)
            result, result_affine = load_volume(staged_output)
            mismatch = grid_mismatch(grid, (result.shape, result_affine))
            if mismatch:
                raise ValueError(f"Unexpected restoration output grid: {mismatch}")
            if mask is not None:
                write_masked(mask, image, result, staged_output)
            staged_outputs = [(scratch_dir / path.name, path) for path in planned_outputs]
            for temporary, final in staged_outputs:
                if not temporary.is_file():
                    raise ValueError(f"Expected output was not produced: {temporary}")
            published = []
            try:
                for temporary, final in staged_outputs:
                    os.link(temporary, final)
                    published.append(final)
            except OSError:
                for final in published:
                    final.unlink(missing_ok=True)
                raise
        print(f"Done: {destination}", flush=True)
    except (ValueError, OSError, EOFError, nib.filebasedimages.ImageFileError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
