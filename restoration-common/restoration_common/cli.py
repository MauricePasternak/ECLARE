"""Options shared by the three single-volume Typer commands."""

import os
from pathlib import Path
from typing import Annotated

import typer


def application():
    return typer.Typer(
        add_completion=False,
        pretty_exceptions_enable=False,
        context_settings={"help_option_names": ["-h", "--help"]},
    )


Input = Annotated[
    Path,
    typer.Option(
        "--input", "-i", help="Finite, nonconstant scalar 3D NIfTI.", rich_help_panel="Input / output"
    ),
]
OutputFile = Annotated[
    Path,
    typer.Option(
        "--output",
        "-o",
        help="New output NIfTI file (.nii or .nii.gz).",
        rich_help_panel="Input / output",
    ),
]
Batch = Annotated[
    int,
    typer.Option(
        "--batch-size", min=1, help="Patches or slices per batch.", rich_help_panel="CUDA / performance"
    ),
]
Threads = Annotated[
    int,
    typer.Option(
        "--threads", min=1, help="CPU threads for the model process.", rich_help_panel="CUDA / performance"
    ),
]
GPU = Annotated[
    int,
    typer.Option(
        "--gpu-id",
        min=0,
        help="Logical index among visible CUDA devices.",
        rich_help_panel="CUDA / performance",
    ),
]
Mask = Annotated[
    Path | None,
    typer.Option(
        "--output-mask",
        help="Apply a binary input-grid mask; writes *_mask and *_masked NIfTIs beside the output.",
        rich_help_panel="Masking (opt-in)",
    ),
]
Radius = Annotated[
    float,
    typer.Option(
        "--mask-dilate-mm",
        min=0,
        help="Physical dilation of the output mask.",
        rich_help_panel="Masking (opt-in)",
    ),
]
DryRun = Annotated[
    bool,
    typer.Option(
        "--dry-run", help="Check inputs/assets without writing or using CUDA.", rich_help_panel="Execution"
    ),
]


def asset_root():
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return Path(os.environ.get("MRI_RESTORATION_ASSETS") or data / "mri-restoration").expanduser().resolve()
