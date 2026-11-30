"""Native voxel-grid geometry, independent of any processing or viewer policy."""

from itertools import product


GRID_ROUNDOFF_MM = 1e-4
GRID_ROUNDOFF_VOXELS = 1e-4
MM_PER_UNIT = {"meter": 1000, "mm": 1, "micron": 0.001, "unknown": 1}


def grid_mismatch(first, second, *, max_mm=GRID_ROUNDOFF_MM, max_voxels=GRID_ROUNDOFF_VOXELS):
    """Explain a mismatch between 3D grids with prevalidated finite voxel-to-world affines in mm."""
    import numpy as np

    shape, reference = first
    other_shape, affine = second
    if shape != other_shape:
        return f"shape {other_shape} differs from reference shape {shape}"
    if np.array_equal(reference, affine):
        return None
    # Bound physical differences over the entire grid without a relative
    # tolerance that would let a large world origin hide a real shift.
    corners = np.array([(*corner, 1.0) for corner in product(*[(-0.5, size - 0.5) for size in shape])])
    offsets = corners @ (affine - reference)[:3].T
    displacement = np.linalg.norm(offsets, axis=1).max()
    smallest_voxel = min(np.linalg.norm(reference[:3, :3], axis=0).min(), np.linalg.norm(affine[:3, :3], axis=0).min())
    tolerance = min(max_mm, max_voxels * smallest_voxel)
    if not displacement <= tolerance:
        return f"max voxel-boundary corner displacement {displacement:.6g} mm exceeds tolerance {tolerance:.6g} mm"
    return None


def same_grid(first, second):
    """Allow only sub-roundoff displacement over the whole, same-shaped grid."""
    return grid_mismatch(first, second) is None


def is_orthogonal(affine):
    import numpy as np

    basis = affine[:3, :3]
    direction = basis / np.linalg.norm(basis, axis=0)
    return np.allclose(direction.T @ direction, np.eye(3), atol=1e-5)


def _scanner_roundoff(shape, qform, sform):
    """Bound scanner header rounding, both locally and across the entire field of view."""
    import numpy as np

    spacing = np.linalg.norm(qform[:3, :3], axis=0)
    # No extra translation allowance. Limit each basis error to 30 ppm so even
    # a small field of view cannot hide meaningful rotation, scaling or shear.
    origin_delta = np.linalg.norm(sform[:3, 3] - qform[:3, 3])
    basis_delta = np.linalg.norm(sform[:3, :3] - qform[:3, :3], axis=0)
    return (
        origin_delta <= min(GRID_ROUNDOFF_MM, GRID_ROUNDOFF_VOXELS * spacing.min())
        and np.all(basis_delta <= 3e-5 * spacing)
        and grid_mismatch((shape, qform), (shape, sform), max_mm=0.01, max_voxels=0.01) is None
    )


def spatial_units(image):
    """Read NIfTI spatial units; MGH/MGZ scanner RAS is in mm."""
    import nibabel as nib

    if isinstance(image, nib.Nifti1Pair):
        code = int(image.header["xyzt_units"]) & 0x07
        try:
            return nib.nifti1.unit_codes.label[code]
        except KeyError as error:
            raise ValueError(f"invalid NIfTI spatial units code {code}; set the correct units") from error
    return "mm"


def _in_mm(affine, scale, name):
    import numpy as np

    affine = np.array(affine, dtype=np.float64, copy=True)
    if affine.shape == (4, 4):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            affine[:3] *= scale
            spacing = np.linalg.norm(affine[:3, :3], axis=0)
            if np.isfinite(affine).all() and np.isfinite(spacing).all() and np.all(spacing > 0):
                if np.linalg.slogdet(affine[:3, :3])[0] in (-1, 1):
                    return affine
    raise ValueError(f"invalid {name}: expected a finite, nonsingular voxel-to-world transform")


def load_spatial_image(path, *, prefer_scanner_qform=False):
    """Return the unmodified image and validated mm affine; scanner-roundoff recovery is opt-in."""
    import nibabel as nib
    import numpy as np

    try:
        image = nib.load(path)
    except (nib.spatialimages.HeaderDataError, ValueError) as error:
        raise ValueError(f"invalid spatial header (check coded qform/sform for NIfTI): {error}") from error
    except (
        nib.filebasedimages.ImageFileError,
        nib.freesurfer.mghformat.MGHError,
        OSError,
        EOFError,
        KeyError,
        TypeError,
    ) as error:
        raise ValueError(f"cannot read volume: {error}") from error

    if isinstance(image, nib.Nifti1Pair):
        # Only reread the fixed header, not extensions or voxels. NiBabel
        # otherwise resets invalid transform codes and repairs invalid pixdims.
        header = image.header
        holder = image.file_map.get("header", image.file_map["image"])
        with holder.get_prepare_fileobj("rb") as stream:
            raw = type(header)(stream.read(header.sizeof_hdr), endianness=header.endianness, check=False)
        spatial_pixdim = raw["pixdim"][1:4]
        if not np.isfinite(spatial_pixdim).all() or np.any(spatial_pixdim <= 0):
            raise ValueError("invalid NIfTI spatial pixdim[1:4]: voxel spacing must be finite and positive")
        return image, _nifti_affine_mm(image.shape[:3], raw, MM_PER_UNIT[spatial_units(image)], prefer_scanner_qform)
    elif isinstance(image, nib.MGHImage):
        # NiBabel synthesizes scanner geometry when goodRASFlag is unset.
        with nib.openers.ImageOpener(path, "rb") as stream:
            prefix = stream.read(30)
        if len(prefix) != 30 or int.from_bytes(prefix[28:30], "big", signed=True) != 1:
            raise ValueError("missing valid scanner RAS geometry in MGH header")
    return image, affine_mm(image)


def _nifti_affine_mm(shape, header, scale, prefer_scanner_qform):
    from nibabel.nifti1 import xform_codes
    from nibabel.spatialimages import HeaderDataError

    forms = {}
    for name in ("qform", "sform"):
        code = int(header[f"{name}_code"])
        if code not in xform_codes.value_set():
            raise ValueError(f"invalid {name} code {code}; set the correct spatial transform")
        if code:
            try:
                transform = getattr(header, f"get_{name}")()
            except (HeaderDataError, ValueError) as error:
                raise ValueError(f"invalid coded {name}: {error}") from error
            forms[name] = _in_mm(transform, scale, f"coded {name}")
    if not forms:
        raise ValueError("no coded qform or sform; set the correct spatial transform")
    if len(shape) == 3 and len(forms) == 2:
        qform, sform = forms["qform"], forms["sform"]
        mismatch = grid_mismatch((shape, qform), (shape, sform))
        if prefer_scanner_qform and header["qform_code"] == 1 and (mismatch or not is_orthogonal(sform)):
            if _scanner_roundoff(shape, qform, sform):
                return qform
        if mismatch:
            raise ValueError(f"conflicting qform and sform: {mismatch}; resolve spatial metadata first")
    return forms["sform"] if "sform" in forms else forms["qform"]


def affine_mm(image, affine=None):
    """Convert the selected transform; unspecified NIfTI units are assumed mm."""
    return _in_mm(image.affine if affine is None else affine, MM_PER_UNIT[spatial_units(image)], "spatial transform")
