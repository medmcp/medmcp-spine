"""Typed shim over nibabel for the tests.

nibabel ships no type information, so pyright (strict here) sees every value it
returns as Unknown. Narrowing it once in this helper keeps the test modules
themselves fully typed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np

_nib: Any = cast("Any", nib)

#: Orientation codes of the affines below, as nibabel's aff2axcodes reads them.
#: A diagonal affine with positive entries is RAS.
RAS = ("R", "A", "S")


def affine(zooms: tuple[float, float, float], axcodes: tuple[str, str, str] = RAS) -> Any:
    """Build a diagonal affine with the given voxel sizes and orientation.

    Args:
        zooms: Voxel size in mm per axis.
        axcodes: Anatomical direction each axis points at. Only the axis order
            matters here, so this maps a code onto the RAS axis it names.

    Returns:
        A 4x4 affine.
    """
    axis_of = {"R": 0, "L": 0, "A": 1, "P": 1, "S": 2, "I": 2}
    sign_of = {"R": 1.0, "L": -1.0, "A": 1.0, "P": -1.0, "S": 1.0, "I": -1.0}
    matrix = np.zeros((4, 4), dtype="float64")
    matrix[3, 3] = 1.0
    for index, code in enumerate(axcodes):
        matrix[axis_of[code], index] = sign_of[code] * zooms[index]
    return matrix


def save(
    path: Path,
    data: Any,
    zooms: tuple[float, float, float] = (1.0, 1.0, 1.0),
    axcodes: tuple[str, str, str] = RAS,
) -> Path:
    """Write *data* as a NIfTI at *path*.

    Args:
        path: Destination (``.nii`` or ``.nii.gz``).
        data: The voxel array.
        zooms: Voxel size in mm.
        axcodes: Orientation of the axes.

    Returns:
        The path written.
    """
    image = _nib.Nifti1Image(np.asarray(data), affine(zooms, axcodes))
    _nib.save(image, str(path))
    return path


def load_array(path: Path) -> Any:
    """Return a NIfTI's voxels as a numpy array."""
    return np.asarray(_nib.load(str(path)).dataobj)
