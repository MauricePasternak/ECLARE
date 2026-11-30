"""CUDA restoration of one thick-slice acquisition."""

import math
from typing import Annotated

import numpy as np
import typer
from restoration_common.cli import Batch, DryRun, GPU, Input, Mask, Output, Radius, Threads, application
from restoration_common.grid import affine_mm
from restoration_common.runner import restore


app = application()


def through_plane_grid(image):
    zooms = np.asarray(image.header.get_zooms())
    first, second, thick = sorted(zooms)
    if not np.isclose(first, second, rtol=1e-3) or thick <= second * 1.001:
        raise ValueError(
            "ECLARE requires two matching in-plane spacings and one coarser through-plane spacing"
        )
    axis = int(zooms.argmax())
    ratio = round(float(thick / first), 3)
    shape = list(image.shape)
    shape[axis] = round(shape[axis] * ratio)
    affine = affine_mm(image)
    old_axis = affine[:3, axis].copy()
    affine[:3, axis] /= ratio
    affine[:3, 3] += (affine[:3, axis] - old_axis) / 2
    return tuple(shape), affine


@app.command()
def eclare_sr(
    input: Input,
    output_dir: Output,
    batch_size: Batch = 128,
    threads: Threads = 4,
    gpu_id: GPU = 0,
    n_patches: Annotated[
        int, typer.Option(min=1, help="Training patches per volume.", rich_help_panel="ECLARE training")
    ] = 1_000_000,
    relative_slice_thickness: Annotated[
        float | None,
        typer.Option(
            help="Acquired thickness / in-plane spacing; omit for ESPRESO.",
            rich_help_panel="ECLARE training",
        ),
    ] = None,
    output_mask: Mask = None,
    mask_dilate_mm: Radius = 0,
    dry_run: DryRun = False,
):
    """Train ECLARE on one thick-slice MRI and reconstruct its slice axis."""

    def backend(source, output):
        if n_patches < batch_size:
            raise ValueError("--n-patches must be at least --batch-size")
        args = [
            "eclare.main",
            "--in-fpath",
            source,
            "--out-dir",
            output.parent,
            "--output-gzip",
            "--gpu-id",
            0,
            "--batch-size",
            batch_size,
            "--n-patches",
            n_patches,
        ]
        if relative_slice_thickness is not None:
            if not math.isfinite(relative_slice_thickness) or relative_slice_thickness <= 0:
                raise ValueError("--relative-slice-thickness must be finite and positive")
            args += ["--relative-slice-thickness", relative_slice_thickness]
        return args

    restore(
        input,
        output_dir,
        suffix="eclare",
        expected_grid=through_plane_grid,
        backend=backend,
        gpu_id=gpu_id,
        threads=threads,
        output_mask=output_mask,
        mask_dilate_mm=mask_dilate_mm,
        dry_run=dry_run,
    )
