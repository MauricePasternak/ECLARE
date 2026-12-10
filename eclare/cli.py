"""CUDA restoration of one thick-slice acquisition."""

import json
import math
from typing import Annotated

import nibabel as nib
import numpy as np
import typer
from restoration_common.cli import Batch, DryRun, GPU, Input, Mask, OutputFile, Radius, Threads, application
from restoration_common.grid import affine_mm
from restoration_common.runner import restore
from restoration_common.volume import nifti_stem


app = application()


def sidecar_slice_thickness(input_path):
    """Read the adjacent JSON SliceThickness in mm, if present."""
    input_path = input_path.expanduser()
    sidecar = input_path.with_name(f"{nifti_stem(input_path)}.json")
    if not sidecar.is_file():
        return None
    try:
        metadata = json.loads(sidecar.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid ECLARE JSON sidecar {sidecar}: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError(f"Expected a JSON object in ECLARE sidecar {sidecar}")
    thickness = metadata.get("SliceThickness")
    if thickness is None:
        return None
    if (
        isinstance(thickness, bool)
        or not isinstance(thickness, (int, float))
        or not math.isfinite(thickness)
        or thickness <= 0
    ):
        raise ValueError(f"SliceThickness in {sidecar} must be a positive finite number")
    return float(thickness)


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
    output_file: OutputFile,
    batch_size: Batch = 128,
    threads: Threads = 4,
    gpu_id: GPU = 0,
    n_patches: Annotated[
        int, typer.Option(min=1, help="Training patches per volume.", rich_help_panel="ECLARE training")
    ] = 1_000_000,
    relative_slice_thickness: Annotated[
        float | None,
        typer.Option(
            help=(
                "Relative acquired slice thickness; overrides adjacent JSON SliceThickness. "
                "If omitted, uses that metadata when present or fits ESPRESO."
            ),
            rich_help_panel="ECLARE training",
        ),
    ] = None,
    output_mask: Mask = None,
    mask_dilate_mm: Radius = 0,
    dry_run: DryRun = False,
):
    """Train ECLARE on one thick-slice MRI and reconstruct its slice axis."""
    metadata_thickness = None
    if relative_slice_thickness is None:
        try:
            metadata_thickness = sidecar_slice_thickness(input)
        except ValueError as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(1) from error

    def backend(source, output):
        if n_patches < batch_size:
            raise ValueError("--n-patches must be at least --batch-size")
        effective_thickness = relative_slice_thickness
        if effective_thickness is None and metadata_thickness is not None:
            zooms = nib.load(source).header.get_zooms()
            in_plane_spacing = min(zooms[:3])
            if not math.isfinite(in_plane_spacing) or in_plane_spacing <= 0:
                raise ValueError("Cannot derive relative slice thickness from input voxel spacing")
            effective_thickness = metadata_thickness / in_plane_spacing
        args = [
            "eclare.main",
            "--in-fpath",
            source,
            "--out-fpath",
            output,
            "--gpu-id",
            0,
            "--batch-size",
            batch_size,
            "--n-patches",
            n_patches,
        ]
        if effective_thickness is not None:
            if not math.isfinite(effective_thickness) or effective_thickness <= 0:
                raise ValueError("--relative-slice-thickness must be finite and positive")
            args += ["--relative-slice-thickness", effective_thickness]
        return args

    sidecar_outputs = ()
    if relative_slice_thickness is None and metadata_thickness is None:
        stem = nifti_stem(output_file)
        sidecar_outputs = (
            output_file.with_name(f"{stem}_espreso_psf.npy"),
            output_file.with_name(f"{stem}_espreso_psf_plot.png"),
        )

    restore(
        input,
        output_file,
        expected_grid=through_plane_grid,
        backend=backend,
        sidecar_outputs=sidecar_outputs,
        gpu_id=gpu_id,
        threads=threads,
        output_mask=output_mask,
        mask_dilate_mm=mask_dilate_mm,
        dry_run=dry_run,
    )
