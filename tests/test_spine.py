"""Tests for the shared spine helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from medmcp_spine.tools import _spine, models

from . import _nifti


def _volume(
    zooms: tuple[float, float, float] = (0.75, 0.75, 1.65),
    axcodes: tuple[str, str, str] = _nifti.RAS,
    intensity_min: float = 0.0,
    plane: _spine.Plane = "sag",
) -> _spine.VolumeInfo:
    """Build a VolumeInfo without touching the filesystem."""
    return _spine.VolumeInfo(
        shape=(64, 64, 24),
        zooms=zooms,
        axcodes=axcodes,
        plane=plane,
        intensity_min=intensity_min,
        intensity_max=intensity_min + 1000.0,
    )


# ── nii_stem ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("sub-223_T2w.nii.gz", "sub-223_T2w"),
        ("sub-223_T2w.nii", "sub-223_T2w"),
        ("scan.with.dots.nii.gz", "scan.with.dots"),
        ("plain.txt", "plain"),
    ],
)
def test_nii_stem(name: str, expected: str) -> None:
    """Both NIfTI suffixes come off, and only those."""
    assert _spine.nii_stem(Path("/tmp") / name) == expected


# ── validate_input_image ─────────────────────────────────────────────────────


def test_validate_rejects_a_relative_path() -> None:
    """Path parity is the whole point; a relative path has no meaning here."""
    with pytest.raises(ValueError, match="must be absolute"):
        _spine.validate_input_image(Path("sub-223_T2w.nii.gz"))


def test_validate_rejects_a_missing_file(tmp_path: Path) -> None:
    """Fail before loading models, not after."""
    with pytest.raises(ValueError, match="no such file"):
        _spine.validate_input_image(tmp_path / "absent_T2w.nii.gz")


def test_validate_rejects_a_directory(tmp_path: Path) -> None:
    """A directory that happens to end in .nii.gz is not an input."""
    target = tmp_path / "wrong_T2w.nii.gz"
    target.mkdir()
    with pytest.raises(ValueError, match="not a file"):
        _spine.validate_input_image(target)


def test_validate_rejects_a_non_nifti_and_says_where_to_convert(tmp_path: Path) -> None:
    """DICOM is the common mistake, so the error names the stack that converts it."""
    target = tmp_path / "scan.dcm"
    target.write_bytes(b"x")
    with pytest.raises(ValueError, match="medmcp-dicom"):
        _spine.validate_input_image(target)


def test_validate_accepts_a_nifti(tmp_path: Path) -> None:
    """The happy path returns the path itself."""
    target = tmp_path / "sub-223_T2w.nii.gz"
    target.write_bytes(b"x")
    assert _spine.validate_input_image(target) == target


# ── plane_of / read_volume_info ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("zooms", "axcodes", "expected"),
    [
        ((0.75, 0.75, 1.65), ("P", "I", "R"), "sag"),  # thick axis is L/R
        ((0.6, 3.3, 0.6), ("A", "R", "S"), "sag"),
        ((0.5, 0.5, 5.0), ("R", "A", "S"), "ax"),  # thick axis is S/I
        ((0.5, 5.0, 0.5), ("R", "A", "S"), "cor"),  # thick axis is A/P
        ((1.0, 1.0, 1.0), ("R", "A", "S"), "iso"),
        ((0.8, 0.8, 0.8), ("R", "A", "S"), "iso"),  # clamped to 1 mm, so still iso
    ],
)
def test_plane_of(
    zooms: tuple[float, float, float], axcodes: tuple[str, str, str], expected: str
) -> None:
    """One thick axis names the plane; two tied thick axes leave the third to."""
    assert _spine.plane_of(zooms, axcodes) == expected


@pytest.mark.parametrize(
    ("zooms", "axcodes"),
    [
        ((0.75, 0.75, 1.65), ("R", "A", "S")),
        ((0.6, 3.3, 0.6), ("R", "A", "S")),
        ((0.5, 0.5, 5.0), ("R", "A", "S")),
        ((1.0, 1.0, 1.0), ("R", "A", "S")),
        ((0.8571, 0.8571, 3.3), ("P", "I", "R")),
        ((3.0, 1.0, 1.0), ("L", "A", "S")),
    ],
)
def test_plane_of_agrees_with_tptbox(
    tmp_path: Path, zooms: tuple[float, float, float], axcodes: tuple[str, str, str]
) -> None:
    """The reimplementation must match the library it replaces.

    TPTBox is not imported in the server process (it drags in torch), so its
    ``NII.get_plane`` is reimplemented in ``_spine``. This pins the two
    together: if TPTBox changes its rule, this fails rather than the stack
    quietly rejecting valid scans.
    """
    nii = pytest.importorskip("TPTBox")
    path = _nifti.save(
        tmp_path / "probe.nii.gz", np.zeros((8, 8, 8), dtype="float32"), zooms, axcodes
    )
    reference: Any = nii.NII.load(str(path), seg=False)
    assert _spine.plane_of(zooms, axcodes) == reference.get_plane()


def test_read_volume_info_reads_geometry_and_samples_intensities(tmp_path: Path) -> None:
    """Geometry from the header, intensity range from a few slices."""
    data = np.zeros((16, 16, 8), dtype="float32")
    data[0, 0, 0] = -1024.0
    data[1, 1, 0] = 2000.0
    path = _nifti.save(tmp_path / "sub-1_ct.nii.gz", data, (1.0, 1.0, 3.0))
    info = _spine.read_volume_info(path)
    assert info.shape == (16, 16, 8)
    assert info.zooms == (1.0, 1.0, 3.0)
    assert info.plane == "ax"
    assert info.intensity_min == -1024.0
    assert info.intensity_max == 2000.0
    assert abs(info.voxel_volume_mm3 - 3.0) < 1e-6


def test_read_volume_info_rejects_a_4d_series(tmp_path: Path) -> None:
    """A cine or a DWI series is not one volume."""
    path = _nifti.save(tmp_path / "series_T2w.nii.gz", np.zeros((8, 8, 8, 5), dtype="float32"))
    with pytest.raises(ValueError, match="more than one volume"):
        _spine.read_volume_info(path)


def test_read_volume_info_rejects_a_2d_image(tmp_path: Path) -> None:
    """A single slice cannot be segmented in 3D."""
    path = _nifti.save(tmp_path / "slice_T2w.nii.gz", np.zeros((8, 8, 1), dtype="float32"))
    with pytest.raises(ValueError, match="needs a 3D volume"):
        _spine.read_volume_info(path)


# ── modality inference ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("sub-223_T2w.nii.gz", "t2w"),
        ("sub-223_acq-sag_T2w.nii.gz", "t2w"),
        ("sub-001_ct.nii.gz", "ct"),
        ("sub-001_CT.nii.gz", "ct"),
    ],
)
def test_infer_modality_prefers_the_filename(name: str, expected: str) -> None:
    """A BIDS suffix is the caller's own statement; trust it over the voxels."""
    # An intensity range that would say the opposite, to prove precedence.
    info = _volume(intensity_min=-1000.0 if expected == "t2w" else 0.0)
    assert _spine.infer_modality(Path("/d") / name, info) == (expected, "filename")


@pytest.mark.parametrize("name", ["sub-1_T1w.nii.gz", "sub-1_vibe.nii.gz"])
def test_infer_modality_explains_an_unbaked_contrast(name: str) -> None:
    """Those models exist upstream but are not in this image, and cannot be fetched."""
    with pytest.raises(ValueError, match="list_spine_models"):
        _spine.infer_modality(Path("/d") / name, _volume())


def test_infer_modality_falls_back_to_hounsfield_air() -> None:
    """Air near -1000 HU is something no MR magnitude image produces."""
    assert _spine.infer_modality(Path("/d/scan.nii.gz"), _volume(intensity_min=-1024.0)) == (
        "ct",
        "intensity range",
    )


def test_infer_modality_falls_back_to_a_non_negative_range() -> None:
    """A magnitude MR image has no negative voxels."""
    assert _spine.infer_modality(Path("/d/scan.nii.gz"), _volume(intensity_min=0.0)) == (
        "t2w",
        "intensity range",
    )


def test_infer_modality_gives_up_loudly_when_ambiguous() -> None:
    """Slightly negative is neither; ask rather than guess."""
    with pytest.raises(ValueError, match="modality='t2w'"):
        _spine.infer_modality(Path("/d/scan.nii.gz"), _volume(intensity_min=-20.0))


# ── warnings ─────────────────────────────────────────────────────────────────


def test_thick_slices_warn_without_blocking() -> None:
    """Thick slices run, but the numbers deserve a caveat."""
    warnings = _spine.input_warnings(Path("/d/s_T2w.nii.gz"), _volume(zooms=(0.6, 0.6, 6.0)))
    assert len(warnings) == 1
    assert "6.0 mm" in warnings[0]


def test_an_isotropic_volume_says_the_plane_is_unknown() -> None:
    """An isotropic volume is accepted, so say why no plane check was possible."""
    warnings = _spine.input_warnings(Path("/d/s_T2w.nii.gz"), _volume(plane="iso"))
    assert any("isotropic" in w for w in warnings)


def test_a_textbook_sagittal_t2w_warns_about_nothing() -> None:
    """No noise on the normal case."""
    assert _spine.input_warnings(Path("/d/s_T2w.nii.gz"), _volume()) == []


# ── devices ──────────────────────────────────────────────────────────────────


def test_cpu_is_always_available() -> None:
    """The fallback must exist even with no torch and no driver."""
    assert _spine.detect_devices()[-1] == "cpu"


def test_resolve_device_passes_cpu_through(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit cpu request never consults the GPU."""
    monkeypatch.setattr(_spine, "detect_devices", lambda: ["cpu"])
    assert _spine.resolve_device("cpu") == "cpu"


def test_resolve_device_auto_prefers_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """The auto setting takes the best device present."""
    monkeypatch.setattr(_spine, "detect_devices", lambda: ["cuda", "cpu"])
    assert _spine.resolve_device("auto") == "cuda"


def test_resolve_device_auto_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """A GPU-less host still runs, slowly."""
    monkeypatch.setattr(_spine, "detect_devices", lambda: ["cpu"])
    assert _spine.resolve_device("auto") == "cpu"


def test_mps_resolves_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """nnU-Net has no Metal path, so mps would fail deep inside inference."""
    monkeypatch.setattr(_spine, "detect_devices", lambda: ["cpu"])
    assert _spine.resolve_device("mps") == "cpu"


def test_explicit_cuda_without_a_gpu_explains_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    """The likely cause is a missing --device flag, so say so."""
    monkeypatch.setattr(_spine, "detect_devices", lambda: ["cpu"])
    with pytest.raises(ValueError, match=re.escape("nvidia.com/gpu")):
        _spine.resolve_device("cuda")


# ── staging ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("sub-223_acq-lowresSag_T2w", "sub223acqlowresSagT2w"),
        ("scan.with dots_and spaces", "scanwithdotsandspaces"),
        ("___", "scan"),
    ],
)
def test_staged_subject_is_bids_safe(stem: str, expected: str) -> None:
    """BIDS entity values are alphanumeric; TPTBox validates them."""
    assert _spine.staged_subject(stem) == expected


def test_stage_input_hardlinks_and_never_symlinks(tmp_path: Path) -> None:
    """A symlink would send the derivatives tree back next to the original."""
    source = tmp_path / "original_T2w.nii.gz"
    source.write_bytes(b"voxels")
    destination = tmp_path / "staged" / "sub-1_T2w.nii.gz"
    destination.parent.mkdir()
    _spine.stage_input(source, destination)
    assert destination.read_bytes() == b"voxels"
    assert not destination.is_symlink()
    assert destination.resolve() != source.resolve() or os.stat(destination).st_nlink == 2


def test_stage_input_overwrites_a_previous_staging(tmp_path: Path) -> None:
    """A second call on the same output_dir must not fail on the leftover."""
    source = tmp_path / "a_T2w.nii.gz"
    source.write_bytes(b"new")
    destination = tmp_path / "sub-1_T2w.nii.gz"
    destination.write_bytes(b"old")
    _spine.stage_input(source, destination)
    assert destination.read_bytes() == b"new"


def test_stage_input_copies_when_linking_is_impossible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Across filesystems os.link raises; the copy keeps the tool working."""

    def _no_links(*_args: object, **_kwargs: object) -> None:
        raise OSError("cross-device link")

    monkeypatch.setattr(_spine.os, "link", _no_links)
    source = tmp_path / "a_T2w.nii.gz"
    source.write_bytes(b"voxels")
    destination = tmp_path / "sub-1_T2w.nii.gz"
    _spine.stage_input(source, destination)
    assert destination.read_bytes() == b"voxels"


def test_bids_entities_reads_the_keys_a_name_carries() -> None:
    """Used to tell the caller which entities staging dropped."""
    assert _spine.bids_entities("sub-223_acq-lowresSag_T2w") == {
        "sub": "223",
        "acq": "lowresSag",
    }


# ── baked manifest ───────────────────────────────────────────────────────────


def test_baked_manifest_is_absent_in_a_dev_checkout(tmp_path: Path) -> None:
    """No manifest means a uv-tool install, not an error."""
    assert _spine.baked_manifest(tmp_path) is None


def test_baked_manifest_survives_a_corrupt_file(tmp_path: Path) -> None:
    """A truncated manifest must not take the tool down with it."""
    (tmp_path / models.BAKED_MANIFEST_NAME).write_text("{not json")
    assert _spine.baked_manifest(tmp_path) is None


def test_baked_manifest_reads_the_models_it_lists(tmp_path: Path) -> None:
    """The happy path: id -> resolved weight folder."""
    (tmp_path / models.BAKED_MANIFEST_NAME).write_text(
        '{"spineps": "2.1.3", "models": {"t2w": "/opt/spineps-models/T2w_semantic_v1.0.9"}}'
    )
    assert _spine.baked_manifest(tmp_path) == {"t2w": "/opt/spineps-models/T2w_semantic_v1.0.9"}


def test_models_dir_follows_the_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Dockerfile sets it; a dev install may point somewhere else."""
    monkeypatch.setenv(models.SPINEPS_MODELS_ENV, "/weights")
    assert _spine.spineps_models_dir() == Path("/weights")


# ── CSV writers ──────────────────────────────────────────────────────────────


def test_labels_csv_has_the_ecosystem_header_and_is_sorted(tmp_path: Path) -> None:
    """Other stacks and the UI read these files; the header is a contract."""
    path = _spine.write_labels_csv(tmp_path / "labels.csv", {49: "Corpus", 41: "Arcus"})
    assert path.read_text() == "label,structure\n41,Arcus\n49,Corpus\n"


def test_volumes_csv_has_the_ecosystem_header_and_leads_with_the_largest(tmp_path: Path) -> None:
    """Largest first is what a reader wants; the header is the contract."""
    path = _spine.write_volumes_csv(tmp_path / "v.csv", {"L1": 1.5, "T12": 30.25})
    assert path.read_text() == "structure,volume_mm3\nT12,30.25\nL1,1.50\n"
