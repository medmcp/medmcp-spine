"""Shared helpers for the spine tools.

Deliberately free of heavy imports at module scope: the MCP server imports this
at start-up, and the agent gives a stack only a few seconds to answer "what
tools do you have" before dropping it for the whole session. nibabel and numpy
are imported inside the functions that need them; SPINEPS and torch are never
imported here at all -- they live only in
:mod:`medmcp_spine.tools._run_spineps`, which the inference subprocess loads.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from medmcp_spine.tools import models

#: Where a tool may be asked to run. "auto" prefers cuda, then cpu.
Device = Literal["auto", "cuda", "mps", "cpu"]

#: The imaging planes SPINEPS distinguishes.
Plane = Literal["ax", "cor", "sag", "iso"]

#: NIfTI suffixes SPINEPS accepts.
_NIFTI_SUFFIXES: tuple[str, ...] = (".nii", ".nii.gz")

#: Anatomical axis code to the plane whose slices it stacks.
_PLANE_BY_AXCODE: dict[str, Plane] = {
    "S": "ax",
    "I": "ax",
    "L": "sag",
    "R": "sag",
    "A": "cor",
    "P": "cor",
}

#: TPTBox's ``get_plane`` clamps every zoom to this before comparing, so a
#: 0.6 x 0.6 x 3.3 sagittal stack is not mistaken for anisotropic noise.
_PLANE_RES_THRESHOLD: float = 1.0

#: Below this, CT is unmistakable: air sits near -1000 HU and no MR magnitude
#: image goes negative at all.
_CT_INTENSITY_FLOOR: float = -500.0

#: Slice spacings above this are flagged; SPINEPS's T2w model was trained at
#: 0.75 x 0.75 x 1.65 mm and its own compatibility check warns past ~1.2 mm.
_THICK_SLICE_MM: float = 4.5

#: BIDS keys in a filename, e.g. "sub-223_acq-lowresSag_T2w" -> acq.
_BIDS_KEY = re.compile(r"(?:^|_)([a-zA-Z]+)-([a-zA-Z0-9]+)")


@dataclass(frozen=True)
class VolumeInfo:
    """What the parent process needs to know about an input volume.

    Attributes:
        shape: Voxel grid shape.
        zooms: Voxel size in mm along each axis.
        axcodes: Anatomical direction of each axis, e.g. ``("P", "I", "R")``.
        plane: The acquisition plane, by TPTBox's rule.
        intensity_min: Smallest voxel value seen in the sampled slices.
        intensity_max: Largest voxel value seen in the sampled slices.
    """

    shape: tuple[int, ...]
    zooms: tuple[float, ...]
    axcodes: tuple[str, ...]
    plane: Plane
    intensity_min: float
    intensity_max: float

    @property
    def voxel_volume_mm3(self) -> float:
        """Volume of one voxel in mm³."""
        volume = 1.0
        for zoom in self.zooms[:3]:
            volume *= zoom
        return volume


def nii_stem(path: Path) -> str:
    """Return the file name without its NIfTI suffix.

    Args:
        path: A ``.nii`` or ``.nii.gz`` path (any path, in fact).

    Returns:
        The name with ``.nii.gz`` or ``.nii`` removed.
    """
    name = path.name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def validate_input_image(image_path: Path) -> Path:
    """Check *image_path* is an existing, absolute NIfTI file.

    Args:
        image_path: The path the caller passed.

    Returns:
        The path, expanded.

    Raises:
        ValueError: The path is relative, missing, not a file, or not a NIfTI.
    """
    path = Path(image_path).expanduser()
    if not path.is_absolute():
        raise ValueError(
            f"input_path must be absolute, got {str(image_path)!r}. The workspace is mounted at "
            "the same path inside this container as on the host, so pass the path exactly as it "
            "appears in the workspace."
        )
    if not path.exists():
        raise ValueError(f"no such file: {path}")
    if not path.is_file():
        raise ValueError(f"not a file: {path}")
    if not path.name.endswith(_NIFTI_SUFFIXES):
        raise ValueError(
            f"expected a NIfTI file (.nii / .nii.gz), got {path.name!r}. Convert DICOM to NIfTI "
            "with the medmcp-dicom stack first."
        )
    return path


def plane_of(zooms: tuple[float, ...], axcodes: tuple[str, ...]) -> Plane:
    """Return the acquisition plane, mirroring TPTBox's ``NII.get_plane``.

    The rule (``TPTBox.core.nii_poi_abstract``): clamp every zoom to 1 mm, round
    to one decimal, and look at which axes carry the largest spacing. One such
    axis is the through-plane direction; if two tie, the remaining axis is. Three
    equal spacings mean an isotropic volume with no acquisition plane.

    Reimplemented rather than imported because importing TPTBox would pull torch
    into the MCP server process. A test compares both on synthetic affines.

    Args:
        zooms: Voxel sizes in mm.
        axcodes: Anatomical direction per axis, as ``nibabel.aff2axcodes`` gives.

    Returns:
        ``"sag"``, ``"cor"``, ``"ax"`` or ``"iso"``.
    """
    rounded = [round(max(zoom, _PLANE_RES_THRESHOLD), 1) for zoom in zooms[:3]]
    largest = max(rounded)
    at_max = [index for index, zoom in enumerate(rounded) if zoom == largest]
    if len(at_max) == 1:
        axis = at_max[0]
    elif len(at_max) == 2:
        axis = next(index for index in range(3) if index not in at_max)
    else:
        return "iso"
    return _PLANE_BY_AXCODE[axcodes[axis]]


def read_volume_info(path: Path, max_sampled_slices: int = 8) -> VolumeInfo:
    """Read geometry and an intensity range from a NIfTI without loading it all.

    Only the header is needed for the geometry. The intensity range decides
    MR-versus-CT, for which a handful of evenly spaced slices is plenty, so a
    1 GB whole-body CT is not pulled into memory to answer it.

    Args:
        path: The NIfTI to read.
        max_sampled_slices: How many slices along the last axis to sample.

    Returns:
        The volume's geometry, plane and sampled intensity range.

    Raises:
        ValueError: The file is not a 3D (or trivially 4D) volume.
    """
    import nibabel as nib
    import nibabel.orientations  # pyright: ignore[reportUnusedImport]
    import numpy as np

    # nibabel ships no type information, so everything it returns is Unknown to
    # pyright. Narrow it once here, at the single call site that crosses into it,
    # rather than relaxing reportUnknown* for the whole package. The
    # nibabel.orientations import above is for its side effect only: aff2axcodes
    # is reached through this handle, so pyright would otherwise call it unused.
    nibabel: Any = cast("Any", nib)

    image: Any = nibabel.load(str(path))
    shape = tuple(int(size) for size in image.shape)
    if len(shape) < 3 or any(size < 2 for size in shape[:3]):
        raise ValueError(
            f"{path.name} has shape {shape}; SPINEPS needs a 3D volume. "
            "Extract one volume first (the medmcp-tptbox stack can do that)."
        )
    if len(shape) > 3 and any(size > 1 for size in shape[3:]):
        raise ValueError(
            f"{path.name} has shape {shape}, i.e. more than one volume. Pass a single 3D "
            "sagittal T2w or CT volume; split the series first."
        )
    zooms = tuple(float(zoom) for zoom in image.header.get_zooms()[:3])
    axcodes = tuple(str(code) for code in nibabel.orientations.aff2axcodes(image.affine))

    step = max(1, shape[2] // max_sampled_slices)
    sample = np.asarray(image.dataobj[:, :, ::step], dtype="float32")
    return VolumeInfo(
        shape=shape,
        zooms=zooms,
        axcodes=axcodes,
        plane=plane_of(zooms, axcodes),
        intensity_min=float(sample.min()),
        intensity_max=float(sample.max()),
    )


def bids_entities(stem: str) -> dict[str, str]:
    """Return the BIDS key-value entities in a file stem.

    Args:
        stem: A file name without its NIfTI suffix.

    Returns:
        Mapping of entity key to value, e.g. ``{"sub": "223", "acq": "lowresSag"}``.
    """
    return {key: value for key, value in _BIDS_KEY.findall(stem)}


def infer_modality(path: Path, info: VolumeInfo) -> tuple[models.Resolved, str]:
    """Infer ``t2w`` or ``ct`` from the file name, else the intensity range.

    Args:
        path: The input image.
        info: Its geometry and sampled intensity range.

    Returns:
        The modality and how it was decided (``"filename"`` or
        ``"intensity range"``).

    Raises:
        ValueError: The name names a contrast this image cannot run, or the
            modality could not be decided.
    """
    stem = nii_stem(path).lower()
    if "_t2w" in stem or stem.startswith("t2w"):
        return "t2w", "filename"
    if "_ct" in stem or stem.startswith("ct"):
        return "ct", "filename"
    for token, contrast in (("_t1w", "T1w"), ("_vibe", "VIBE")):
        if token in stem:
            raise ValueError(
                f"{path.name} looks like a {contrast} scan, whose model is not baked into this "
                "image, and the container has no network to fetch it. Only sagittal T2w MR and "
                "CT run here; call list_spine_models() for the full list."
            )

    if info.intensity_min < _CT_INTENSITY_FLOOR:
        return "ct", "intensity range"
    if info.intensity_min >= 0.0:
        return "t2w", "intensity range"
    raise ValueError(
        f"could not infer the modality of {path.name} (minimum sampled voxel value "
        f"{info.intensity_min:.1f}, which is negative but above Hounsfield air). Pass "
        "modality='t2w' or modality='ct' explicitly."
    )


def input_warnings(path: Path, info: VolumeInfo) -> list[str]:
    """Return warnings about an input that will run but may run badly.

    Args:
        path: The input image.
        info: Its geometry.

    Returns:
        Zero or more warnings, each a full sentence for the agent to relay.
    """
    warnings: list[str] = []
    thickest = max(info.zooms[:3])
    if thickest > _THICK_SLICE_MM:
        warnings.append(
            f"{path.name} has a largest voxel spacing of {thickest:.1f} mm. SPINEPS was "
            "developed on 0.75 x 0.75 x 1.65 mm sagittal T2w data; thick slices degrade the "
            "instance separation, so treat level counts and volumes as approximate."
        )
    if info.plane == "iso":
        warnings.append(
            "The volume is isotropic, so no acquisition plane could be determined. SPINEPS "
            "handles this, but check the result if the scan is not actually sagittal."
        )
    return warnings


def detect_devices() -> list[str]:
    """Return the devices available to this process, best first.

    Returns:
        Some of ``["cuda", "cpu"]``; ``"cpu"`` is always present. Importing torch
        is deferred to here, so the MCP server never pays for it at start-up.
    """
    devices: list[str] = []
    try:
        import torch

        if torch.cuda.is_available():
            devices.append("cuda")
    except Exception:
        pass
    devices.append("cpu")
    return devices


def resolve_device(device: Device) -> str:
    """Resolve a requested device to one this process can actually use.

    Args:
        device: ``"auto"``, ``"cuda"``, ``"mps"`` or ``"cpu"``.

    Returns:
        ``"cuda"`` or ``"cpu"``. ``"mps"`` resolves to ``"cpu"``: SPINEPS's
        nnU-Net backend has no Metal path.

    Raises:
        ValueError: ``"cuda"`` was requested and is not available.
    """
    available = detect_devices()
    if device == "auto":
        return available[0]
    if device == "mps":
        return "cpu"
    if device == "cuda" and "cuda" not in available:
        raise ValueError(f"cuda was requested but is not available. {cuda_unavailable_note()}")
    return device


def cuda_unavailable_note() -> str:
    """Return the standard explanation for a missing GPU."""
    return (
        "torch reports no CUDA device. If this stack runs in a container, it may be missing "
        "'--device nvidia.com/gpu=all' (or a specific index); on the host, the driver may be "
        "older than the CUDA 12.8 build this stack ships (R570)."
    )


def staged_subject(stem: str) -> str:
    """Turn a file stem into a BIDS-safe subject label.

    BIDS entity values must be alphanumeric; TPTBox rewrites ``_`` to ``-`` and
    validates the rest, so anything else has to go before the name reaches it.

    Args:
        stem: The input's file name without its NIfTI suffix.

    Returns:
        An alphanumeric label, never empty.
    """
    label = re.sub(r"[^A-Za-z0-9]", "", stem)
    return label or "scan"


def stage_input(source: Path, destination: Path) -> None:
    """Place *source* at *destination* without copying bytes if it can be helped.

    A hard link, falling back to a copy across filesystems. Never a symlink:
    TPTBox resolves real paths when deriving its output names, and a symlink
    would send the derivatives tree back next to the caller's original image --
    outside the output directory the tool promised to confine its writes to.

    Args:
        source: The file to stage.
        destination: Where it should appear. Its parent must exist.

    Raises:
        OSError: Neither linking nor copying worked.
    """
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def baked_manifest(models_dir: Path) -> dict[str, str] | None:
    """Return the image's baked-weight manifest, or None if there is none.

    Written by ``scripts/verify_bake.py`` at image build time. Its absence means
    a development install rather than the container, which is not an error.

    Args:
        models_dir: ``$SPINEPS_SEGMENTOR_MODELS``.

    Returns:
        Model id to resolved weight folder, or None.
    """
    path = models_dir / models.BAKED_MANIFEST_NAME
    try:
        payload: Any = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    baked: Any = cast("dict[str, Any]", payload).get("models")
    if not isinstance(baked, dict):
        return None
    return {str(key): str(value) for key, value in cast("dict[Any, Any]", baked).items()}


def spineps_models_dir() -> Path:
    """Return the directory SPINEPS reads its weights from."""
    return Path(os.environ.get(models.SPINEPS_MODELS_ENV, "/opt/spineps-models"))


def write_labels_csv(path: Path, labels: Mapping[int, str]) -> Path:
    """Write a ``label,structure`` CSV, sorted by label.

    Args:
        path: Destination file.
        labels: Mask value to structure name.

    Returns:
        The path written.
    """
    lines = ["label,structure"]
    lines += [f"{value},{name}" for value, name in sorted(labels.items())]
    path.write_text("\n".join(lines) + "\n")
    return path


def write_volumes_csv(path: Path, volumes: Mapping[str, float]) -> Path:
    """Write a ``structure,volume_mm3`` CSV, largest first.

    Args:
        path: Destination file.
        volumes: Structure name to volume in mm³.

    Returns:
        The path written.
    """
    lines = ["structure,volume_mm3"]
    ordered = sorted(volumes.items(), key=lambda item: (-item[1], item[0]))
    lines += [f"{name},{volume:.2f}" for name, volume in ordered]
    path.write_text("\n".join(lines) + "\n")
    return path
