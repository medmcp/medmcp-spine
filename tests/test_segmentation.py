"""Tests for `segment_spine`, with SPINEPS replaced by a stand-in.

The subprocess boundary is what makes this testable: everything the tool does
around inference -- validation, staging, the error-code mapping, the flat output
names, the CSVs -- is exercised without a GPU, weights or a 20-minute run.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from medmcp_spine import server
from medmcp_spine.tools import _spine, models, segmentation

from . import _nifti

REPO_ROOT = Path(__file__).resolve().parents[1]

#: A sagittal T2w-like volume: thin in-plane, thick through-plane along L/R.
SAG_ZOOMS = (0.75, 0.75, 3.3)
SAG_AXCODES = ("P", "I", "R")


@pytest.fixture
def scan(tmp_path: Path) -> Path:
    """A sagittal T2w NIfTI with non-negative voxels."""
    data = np.abs(np.random.default_rng(0).normal(300, 50, (32, 32, 12))).astype("float32")
    return _nifti.save(
        tmp_path / "in" / "sub-223_acq-lowresSag_T2w.nii.gz", data, SAG_ZOOMS, SAG_AXCODES
    )


@pytest.fixture(autouse=True)
def _input_dir(tmp_path: Path) -> None:  # pyright: ignore[reportUnusedFunction]
    """Make sure the input directory exists before the scan fixture writes."""
    (tmp_path / "in").mkdir(exist_ok=True)


@pytest.fixture(autouse=True)
def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    """The workspace is tmp_path, so results/medmcp/spine/ lands there."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    """Keep device resolution off the host's GPU and out of torch."""
    monkeypatch.setattr(_spine, "detect_devices", lambda: ["cuda", "cpu"])


FakeRun = Callable[..., subprocess.CompletedProcess[str]]


def _fake_spineps(
    errcode: str = "OK",
    *,
    make_outputs: bool = True,
    returncode: int = 0,
    stderr: str = "",
    spine_counts: dict[str, int] | None = None,
    vert_counts: dict[str, int] | None = None,
    write_result: bool = True,
) -> tuple[FakeRun, list[dict[str, Any]]]:
    """Return a subprocess.run stand-in and the list it records requests in.

    It writes the files SPINEPS would write (into the staging tree the tool
    created) and the result payload the real subprocess would hand back.
    """
    seen: list[dict[str, Any]] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        request_path, result_path = Path(argv[-2]), Path(argv[-1])
        request: dict[str, Any] = json.loads(request_path.read_text())
        seen.append({"argv": argv, "request": request, "kwargs": kwargs})
        if returncode == 0 and make_outputs:
            derivatives = Path(request["dataset_dir"]) / request["derivative_name"]
            derivatives.mkdir(parents=True, exist_ok=True)
            stem = Path(request["staged_path"]).name.removesuffix(".nii.gz")
            outputs = {
                "out_spine": derivatives / f"{stem}_seg-spine_msk.nii.gz",
                "out_vert": derivatives / f"{stem}_seg-vert_msk.nii.gz",
                "out_ctd": derivatives / f"{stem}_seg-spine_ctd.json",
                "out_snap": derivatives / f"{stem}_seg-spine_snp.png",
                "out_vibeseg": derivatives / f"{stem}_seg-VIBESeg-100_msk.nii.gz",
            }
            for key, path in outputs.items():
                if key in ("out_spine", "out_vert", "out_vibeseg"):
                    _nifti.save(path, np.zeros((4, 4, 4), dtype="uint8"), SAG_ZOOMS, SAG_AXCODES)
                else:
                    path.write_text("{}")
            if write_result:
                result_path.write_text(
                    json.dumps(
                        {
                            "errcode": errcode,
                            "explanation": f"explanation for {errcode}",
                            "outputs": {k: str(v) for k, v in outputs.items()},
                            "label_counts": {
                                "spine": spine_counts
                                if spine_counts is not None
                                else {"41": 100, "49": 2000, "100": 500},
                                "vert": vert_counts
                                if vert_counts is not None
                                else {"19": 1000, "20": 1100, "119": 300, "219": 50},
                            },
                            "voxel_volume_mm3": 2.0,
                            "crop_applied": True,
                            "device": "cuda",
                            "gpu_name": "NVIDIA L40S",
                            "elapsed_sec": 42.0,
                            "spineps_version": models.SPINEPS_VERSION,
                            "tptbox_version": "1.1.0",
                        }
                    )
                )
        return subprocess.CompletedProcess(argv, returncode, "", stderr)

    return run, seen


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., list[dict[str, Any]]]]:
    """Install a SPINEPS stand-in and hand back its request log."""

    def install(**kwargs: Any) -> list[dict[str, Any]]:
        run, seen = _fake_spineps(**kwargs)
        monkeypatch.setattr(segmentation.subprocess, "run", run)
        return seen

    yield install


# ── the happy path ───────────────────────────────────────────────────────────


def test_a_named_output_dir_gets_everything(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """A folder the user names is used as it is, for masks and tables alike."""
    patched()
    before = sorted(p.name for p in scan.parent.iterdir())
    out = tmp_path / "out"
    result = segmentation.segment_spine(scan, output_dir=out, modality="t2w")

    for key in (
        "semantic_path",
        "semantic_labels_path",
        "semantic_volumes_path",
        "instance_path",
        "instance_labels_path",
        "instance_volumes_path",
        "centroids_path",
        "snapshot_path",
    ):
        path = Path(result[key])  # pyright: ignore[reportTypedDictNotRequiredAccess]
        assert path.exists(), key
        assert path.parent == out, f"{key} is not in output_dir"
    assert Path(result["derivatives_dir"]).is_dir()
    assert out in Path(result["derivatives_dir"]).parents
    assert sorted(p.name for p in scan.parent.iterdir()) == before, "wrote next to the input"
    assert not (tmp_path / "results").exists()


STEM = "sub-223_acq-lowresSag_T2w"


def test_default_places_follow_the_convention(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """Masks and the SPINEPS folder beside the input, tables in results/medmcp/spine."""
    patched()
    result = segmentation.segment_spine(scan, modality="t2w")
    results = tmp_path / "results" / "medmcp" / "spine" / "in"
    assert (
        Path(result["semantic_path"])
        == scan.parent / f"{STEM}_seg-semantic_desc-spineps_dseg.nii.gz"
    )
    assert (
        Path(result["instance_path"])
        == scan.parent / f"{STEM}_seg-instance_desc-spineps_dseg.nii.gz"
    )
    assert (
        Path(result["semantic_labels_path"])
        == scan.parent / f"{STEM}_seg-semantic_desc-spineps_dseg.tsv"
    )
    assert (
        Path(result["instance_labels_path"])
        == scan.parent / f"{STEM}_seg-instance_desc-spineps_dseg.tsv"
    )
    assert Path(result["derivatives_dir"]).parent == scan.parent / f"{STEM}_desc-spineps"
    assert Path(result["semantic_volumes_path"]) == results / f"{STEM}_semantic-volumes.csv"
    assert Path(result["instance_volumes_path"]) == results / f"{STEM}_instance-volumes.csv"
    assert Path(result["centroids_path"]) == results / f"{STEM}_centroids.json"
    assert Path(result["snapshot_path"]) == results / f"{STEM}_snapshot.png"


def test_every_output_has_a_sidecar(
    scan: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """One sidecar per file and one for the SPINEPS folder, all returned."""
    patched()
    result = segmentation.segment_spine(scan, modality="t2w")
    sidecars = {Path(p) for p in result["sidecar_paths"]}
    assert len(sidecars) == 7
    for name in (
        f"{STEM}_seg-semantic_desc-spineps_dseg.json",
        f"{STEM}_seg-instance_desc-spineps_dseg.json",
        f"{STEM}_desc-spineps.json",
    ):
        assert scan.parent / name in sidecars
    for sidecar in sidecars:
        assert sidecar.exists()
    # a JSON result gets a provenance sidecar, not a clash with itself
    assert Path(result["centroids_path"]).with_name(f"{STEM}_centroids_provenance.json") in sidecars
    record = json.loads((scan.parent / f"{STEM}_desc-spineps.json").read_text())
    assert record["Sources"] == [str(scan)]
    assert record["GeneratedBy"][0]["Tool"] == "segment_spine"
    assert record["Parameters"]["modality"] == "t2w"


def test_label_tables_are_dseg_tsv(
    scan: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """Only the labels present, as `index` and `name`."""
    patched()
    result = segmentation.segment_spine(scan, modality="t2w")
    semantic = Path(result["semantic_labels_path"]).read_text().splitlines()
    assert semantic[0] == "index\tname"
    assert [line.split("\t")[0] for line in semantic[1:]] == ["41", "49", "100"]
    instance = Path(result["instance_labels_path"]).read_text().splitlines()[1:]
    assert instance == ["19\tT12", "20\tL1", "119\tdisc below T12", "219\tendplate of T12"]


def test_the_result_has_exactly_the_declared_keys(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """The TypedDict is the tool's contract with the agent."""
    patched()
    result = segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    assert set(result) == set(segmentation.SpineSegmentationResult.__annotations__)


def test_the_subprocess_is_invoked_the_way_it_must_be(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """Captured output and a bounded wait are what protect the protocol stream."""
    seen = patched()
    segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    call = seen[0]
    assert call["argv"][1:3] == ["-m", "medmcp_spine.tools._run_spineps"]
    assert call["kwargs"]["capture_output"] is True
    assert call["kwargs"]["timeout"] == segmentation.SUBPROCESS_TIMEOUT_SEC
    assert call["kwargs"]["check"] is False
    assert call["kwargs"]["env"]["SPINEPS_NO_CITATION_REMINDER"] == "1"


def test_vertebrae_and_discs_come_from_the_instance_counts(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """19/20 are T12/L1; 119 is the disc below T12 and 219 its endplate."""
    patched()
    result = segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    assert result["vertebrae"] == ["T12", "L1"]
    assert result["n_vertebrae"] == 2
    assert result["n_discs"] == 1
    assert result["crop_applied"] is True
    assert result["device"] == "cuda"
    assert result["runtime_sec"] == 42.0


def test_volumes_are_counts_times_the_voxel_volume(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """The parent never opens a mask's voxels to compute these."""
    patched()
    result = segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    rows = dict(
        line.split(",")
        for line in Path(result["semantic_volumes_path"]).read_text().splitlines()[1:]
    )
    assert rows["Vertebra_Corpus_border"] == "4000.00"  # 2000 voxels x 2.0 mm3
    assert rows["Arcus_Vertebrae"] == "200.00"


# ── staging ──────────────────────────────────────────────────────────────────


def test_the_staged_name_drops_the_entities_that_would_fail_the_model_check(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """`acq-lowresSag` is compared against "sagittal"/"sag"/"iso" and loses.

    The staged name carries only sub- and the modality suffix, and the result
    warns that the other entities were dropped -- the plane is checked from the
    affine instead, which is more reliable than a file name anyway.
    """
    seen = patched()
    result = segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    staged = Path(seen[0]["request"]["staged_path"])
    assert staged.name == "sub-sub223acqlowresSagT2w_T2w.nii.gz"
    assert staged.exists() and not staged.is_symlink()
    assert any("acq" in warning for warning in result["warnings"])


def test_staging_and_derivatives_live_under_output_dir(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """TPTBox derives output paths relative to the dataset root we hand it."""
    seen = patched()
    out = tmp_path / "out"
    segmentation.segment_spine(scan, output_dir=out, modality="t2w")
    assert Path(seen[0]["request"]["dataset_dir"]) == out / "sub-223_acq-lowresSag_T2w_desc-spineps"


# ── modality ─────────────────────────────────────────────────────────────────


def test_modality_is_inferred_from_the_filename(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """_T2w in the name is authoritative, and the source is reported."""
    patched()
    result = segmentation.segment_spine(scan, output_dir=tmp_path / "out")
    assert (result["modality"], result["modality_source"]) == ("t2w", "filename")
    assert "inferred from the filename" in result["_render"]


def test_an_explicit_modality_is_reported_as_such(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """Nothing to second-guess when the caller said so."""
    patched()
    result = segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="ct")
    assert (result["modality"], result["modality_source"]) == ("ct", "argument")
    assert result["models"] == {
        "semantic": "ct",
        "instance": "ct_instance",
        "labeling": "ct_labeling",
    }


def test_an_unsupported_modality_is_rejected(scan: Path) -> None:
    """Before anything is loaded or staged."""
    with pytest.raises(ValueError, match="unsupported modality"):
        segmentation.segment_spine(scan, modality="t1w")  # pyright: ignore[reportArgumentType]


# ── pre-flight rejections ────────────────────────────────────────────────────


def test_an_axial_scan_is_refused_before_inference_starts(
    tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """SPINEPS would reject it minutes in; the affine says so in milliseconds."""
    seen = patched()
    axial = _nifti.save(
        tmp_path / "in" / "sub-1_T2w.nii.gz",
        np.zeros((32, 32, 12), dtype="float32"),
        (0.5, 0.5, 5.0),
        ("R", "A", "S"),
    )
    with pytest.raises(ValueError, match="ax acquisition"):
        segmentation.segment_spine(axial, output_dir=tmp_path / "out")
    assert seen == [], "inference was started anyway"


def test_ignore_compatibility_lets_an_axial_scan_through(
    tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """The escape hatch has to actually open, and reach SPINEPS."""
    seen = patched()
    axial = _nifti.save(
        tmp_path / "in" / "sub-1_T2w.nii.gz",
        np.zeros((32, 32, 12), dtype="float32"),
        (0.5, 0.5, 5.0),
        ("R", "A", "S"),
    )
    segmentation.segment_spine(axial, output_dir=tmp_path / "out", ignore_compatibility=True)
    assert seen[0]["request"]["ignore_compatibility"] is True


def test_an_unbaked_model_is_refused_with_the_image_in_mind(
    scan: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patched: Callable[..., list[dict[str, Any]]],
) -> None:
    """A download inside the container cannot work, so fail before trying."""
    seen = patched()
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / models.BAKED_MANIFEST_NAME).write_text(
        json.dumps({"spineps": models.SPINEPS_VERSION, "models": {"t2w": "/w/T2w_semantic"}})
    )
    monkeypatch.setattr(_spine, "spineps_models_dir", lambda: weights)
    with pytest.raises(ValueError, match="not baked into this image"):
        segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    assert seen == []


def test_a_dev_install_without_a_manifest_still_runs(
    scan: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patched: Callable[..., list[dict[str, Any]]],
) -> None:
    """No manifest means a uv-tool install, which may download. Not an error."""
    patched()
    monkeypatch.setattr(_spine, "spineps_models_dir", lambda: tmp_path / "nowhere")
    assert segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")


# ── error-code mapping ───────────────────────────────────────────────────────


def test_all_done_is_success_with_a_warning(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """Reuse is usually what the caller wants, but it must not look like work."""
    patched(errcode="ALL_DONE")
    result = segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    assert result["reused"] is True
    assert any("override=true" in warning for warning in result["warnings"])


def test_override_reuse_does_not_warn(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """Asked for a fresh run, got one: nothing to report."""
    patched(errcode="ALL_DONE")
    result = segmentation.segment_spine(
        scan, output_dir=tmp_path / "out", modality="t2w", override=True
    )
    assert not any("override=true" in warning for warning in result["warnings"])


def test_compatibility_names_the_override(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """A ValueError the caller can act on, not an opaque failure."""
    patched(errcode="COMPATIBILITY")
    with pytest.raises(ValueError, match="ignore_compatibility=true"):
        segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")


def test_compatibility_drops_the_command_line_wording(tmp_path: Path) -> None:
    """SPINEPS's CLI text ("warnings above", a CLI flag) is turned into the tool's terms."""
    generic = (
        "the input does not match the selected models (see the warnings above). Pick models "
        "for this modality, or pass --ignore-inference-compatibility to run anyway."
    )
    with pytest.raises(ValueError) as info:
        segmentation._raise_for_errcode("COMPATIBILITY", generic, tmp_path)  # pyright: ignore[reportPrivateUsage]
    message = str(info.value)
    assert "warnings above" not in message
    assert "--ignore-inference-compatibility" not in message
    assert "ignore_compatibility=true" in message
    assert "isotropic" in message


def test_compatibility_reasons_are_read_from_spineps_log(monkeypatch: pytest.MonkeyPatch) -> None:
    """The re-check's log lines (colour codes and level tags removed) become the reasons."""
    import sys
    import types

    from medmcp_spine.tools import _run_spineps

    def check(img_ref: object, model: object, verbose: bool = True) -> bool:
        # As SPINEPS prints it: the header sentence and the reasons on one line.
        print(
            "\x1b[93m[SPINEPS] ct.nii.gz is incompatible with the selected model. input "
            "img_nii.get_plane()='sag' is not 'iso' or one of the expected ['iso'].\x1b[0m\x1b[0m"
        )
        return False

    seg_utils = types.ModuleType("spineps.seg_utils")
    seg_utils.check_input_model_compatibility = check  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spineps.seg_utils", seg_utils)
    reasons = _run_spineps._compatibility_reasons(object(), [object(), object()])  # pyright: ignore[reportPrivateUsage]
    assert reasons == [
        "input img_nii.get_plane()='sag' is not 'iso' or one of the expected ['iso']."
    ]


@pytest.mark.parametrize(
    ("errcode", "needle"),
    [
        ("EMPTY", "really show a spine"),
        ("SHAPE", "medmcp-tptbox"),
        ("UNKNOWN", "do not retry unchanged"),
    ],
)
def test_structured_failures_carry_upstream_text_and_a_hint(
    scan: Path,
    tmp_path: Path,
    patched: Callable[..., list[dict[str, Any]]],
    errcode: str,
    needle: str,
) -> None:
    """SPINEPS's own explanation plus what to do about it."""
    patched(errcode=errcode)
    with pytest.raises(RuntimeError, match=needle) as raised:
        segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    assert f"explanation for {errcode}" in str(raised.value)


def test_a_crash_quotes_the_tail_of_stderr(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """nnU-Net tracebacks are long; the useful part is the end."""
    stderr = "\n".join(["FIRST-LINE", *[f"noise {i}" for i in range(40)], "LAST-LINE"])
    patched(returncode=1, stderr=stderr, make_outputs=False)
    with pytest.raises(RuntimeError) as raised:
        segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    assert "LAST-LINE" in str(raised.value)
    assert "FIRST-LINE" not in str(raised.value)


def test_a_missing_result_file_is_a_failure(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """Exit 0 with no result means the contract was broken, not that it worked."""
    patched(write_result=False)
    with pytest.raises(RuntimeError, match="SPINEPS failed"):
        segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")


def test_a_timeout_names_the_budget_and_the_device(
    scan: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CPU run really can exceed the budget; say so rather than hanging."""

    def _timeout(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(argv, segmentation.SUBPROCESS_TIMEOUT_SEC)

    monkeypatch.setattr(segmentation.subprocess, "run", _timeout)
    with pytest.raises(RuntimeError, match="did not finish within 1800 s"):
        segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")


def test_success_without_outputs_is_still_a_failure(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """Never return a path that is not there."""
    patched(errcode="OK", make_outputs=False)
    with pytest.raises(RuntimeError):
        segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")


# ── device and labeling options ──────────────────────────────────────────────


def test_cpu_warns_about_the_runtime(
    scan: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patched: Callable[..., list[dict[str, Any]]],
) -> None:
    """An hour-long run should never be a surprise."""
    seen = patched()
    monkeypatch.setattr(_spine, "detect_devices", lambda: ["cpu"])
    result = segmentation.segment_spine(
        scan, output_dir=tmp_path / "out", modality="t2w", device="cpu"
    )
    assert seen[0]["request"]["use_cpu"] is True
    assert any("20-60 minutes" in warning for warning in result["warnings"])


def test_auto_without_a_gpu_explains_the_fallback(
    scan: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patched: Callable[..., list[dict[str, Any]]],
) -> None:
    """A silent CPU fallback is how a 'slow stack' bug report starts."""
    patched()
    monkeypatch.setattr(_spine, "detect_devices", lambda: ["cpu"])
    result = segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    assert any("nvidia.com/gpu" in warning for warning in result["warnings"])


def test_labeling_off_sends_no_labeling_model_and_says_so(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """Unnamed instances are a different product; flag it."""
    seen = patched(vert_counts={"1": 10, "2": 20})
    result = segmentation.segment_spine(
        scan, output_dir=tmp_path / "out", modality="t2w", labeling=False
    )
    assert seen[0]["request"]["model_labeling"] is None
    assert result["models"]["labeling"] is None
    assert result["vertebrae"] == []
    assert any("not anatomical levels" in warning for warning in result["warnings"])


def test_an_empty_instance_mask_warns_even_on_success(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """SPINEPS can return OK with nothing found; that needs saying."""
    patched(vert_counts={})
    result = segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    assert any("No vertebra was detected" in warning for warning in result["warnings"])


# ── render contract and the timeout triple ───────────────────────────────────


def test_render_carries_display_rules_and_a_next_action(
    scan: Path, tmp_path: Path, patched: Callable[..., list[dict[str, Any]]]
) -> None:
    """The system prompt treats _render as mandatory; it must be usable."""
    patched()
    result = segmentation.segment_spine(scan, output_dir=tmp_path / "out", modality="t2w")
    render = result["_render"]
    assert "DISPLAY RULES" in render
    assert "NEXT ACTION" in render
    assert "list_spine_labels" in render


def test_the_timeout_agrees_with_the_discovery_config() -> None:
    """The subprocess budget and what the core is told must be the same number.

    The Dockerfile's `org.medmcp.stack` label is the third place this number
    appears; tests/test_image.py holds that one to it.
    """
    assert server.server_config()["tool_timeout_sec"] == segmentation.SUBPROCESS_TIMEOUT_SEC
