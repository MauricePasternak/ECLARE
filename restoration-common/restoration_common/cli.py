"""Options shared by the three single-volume Typer commands."""

import os
from pathlib import Path
from typing import Annotated

import typer


def application():
    return typer.Typer(
        add_completion=False, pretty_exceptions_enable=False,
        context_settings={"help_option_names": ["-h", "--help"]},
    )


Input = Annotated[Path, typer.Option("--input", "-i", help="Finite, nonconstant scalar 3D NIfTI.")]
Output = Annotated[Path, typer.Option("--output-dir", "-o", help="New output directory.")]
Batch = Annotated[int, typer.Option("--batch-size", min=1, help="Patches or slices per batch.")]
Threads = Annotated[int, typer.Option("--threads", min=1, help="CPU threads for the model process.")]
GPU = Annotated[int, typer.Option("--gpu-id", min=0, help="Logical index among visible CUDA devices.")]
Mask = Annotated[Path | None, typer.Option("--output-mask", help="Binary input-grid mask applied after restoration.")]
Radius = Annotated[float, typer.Option("--mask-dilate-mm", min=0, help="Physical dilation of the output mask.")]
DryRun = Annotated[bool, typer.Option("--dry-run", help="Check inputs/assets without writing or using CUDA.")]


def asset_root():
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return Path(os.environ.get("MRI_RESTORATION_ASSETS") or data / "mri-restoration").expanduser().resolve()
