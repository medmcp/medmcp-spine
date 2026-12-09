"""Whole-spine segmentation: the `segment_spine` tool."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

from medmcp_spine import _outputs
from medmcp_spine.tools import _spine, models
from medmcp_spine.tools._spine import Device

#: The whole-spine pipeline is minutes on a GPU and 20-60 min on CPU. Keep in
#: step with `server_config()["tool_timeout_sec"]` and the Dockerfile's
#: `org.medmcp.stack` label -- a test asserts all three agree.
SUBPROCESS_TIMEOUT_SEC: float = 1800.0

#: How much of the subprocess's stderr to quote when it fails. nnU-Net's
#: tracebacks are long and the useful part is at the end.
_ERROR_TAIL_LINES: int = 25

#: The stack's short name in MedMCP's file convention (``results/medmcp/spine/``).
_STACK: str = "spine"

#: The ``desc-`` value of this method in output names.
_DESC: str = "spineps"

#: SPINEPS's own derivatives folder name, inside the per-call staging directory.
_DERIVATIVE_NAME: str = "derivatives_seg"

#: The BIDS modality suffix each model expects in the input's file name.
_BIDS_SUFFIX: dict[models.Resolved, str] = {"t2w": "T2w", "ct": "ct"}

#: Planes SPINEPS is validated on. Anything else runs but produces poor masks,
#: and SPINEPS's own compatibility check would reject it minutes in.
_ACCEPTED_PLANES: tuple[str, ...] = ("sag", "iso")


class SpineSegmentationResult(TypedDict):
    """What `segment_spine` returns."""

    input_path: str
    modality: str
    modality_source: str
    models: dict[str, str | None]
    device: str
    semantic_path: str
    semantic_labels_path: str
    semantic_volumes_path: str
    instance_path: str
    instance_labels_path: str
    instance_volumes_path: str
    centroids_path: str
    snapshot_path: str
    derivatives_dir: str
    sidecar_paths: list[str]
    vertebrae: list[str]
    n_vertebrae: int
    n_discs: int
    labeling: bool
    crop_applied: bool
    reused: bool
    runtime_sec: float
    spineps_outputs: dict[str, str]
    warnings: list[str]
    _render: str


def _preflight_weights(triple: models.ModelTriple, labeling: bool) -> None:
    """Fail early if a model this call needs is not baked into the image.

    The container has no network, so an unbaked model means SPINEPS tries to
    download mid-inference and dies several minutes in with a connection error.

    Args:
        triple: The three model ids this call will use.
        labeling: Whether the labeling model is part of the call.

    Raises:
        ValueError: A needed model is absent from the image's baked manifest.
    """
    manifest = _spine.baked_manifest(_spine.spineps_models_dir())
    if manifest is None:  # a development install, not the image
        return
    needed = [triple["semantic"], triple["instance"]] + ([triple["labeling"]] if labeling else [])
    missing = [model_id for model_id in needed if model_id not in manifest]
    if missing:
        raise ValueError(
            f"{', '.join(missing)} is not baked into this image, and the container has no network "
            "to fetch it. Call list_spine_models() to see what this image can run."
        )


def _run_subprocess(request: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """Run the SPINEPS pipeline out-of-process and return its result payload.

    Args:
        request: The payload for `_run_spineps`.
        work_dir: Where to put the request/result JSON files.

    Returns:
        The parsed result payload.

    Raises:
        RuntimeError: The subprocess failed, timed out, or wrote no result.
    """
    request_path = work_dir / "request.json"
    result_path = work_dir / "result.json"
    request_path.write_text(json.dumps(request, indent=2, sort_keys=True))

    environment = dict(os.environ)
    environment["SPINEPS_NO_CITATION_REMINDER"] = "1"
    try:
        completed = subprocess.run(  # fixed argv, no shell, nothing from the caller
            [
                sys.executable,
                "-m",
                "medmcp_spine.tools._run_spineps",
                str(request_path),
                str(result_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=SUBPROCESS_TIMEOUT_SEC,
            env=environment,
        )
    except subprocess.TimeoutExpired as expired:
        raise RuntimeError(
            f"SPINEPS did not finish within {SUBPROCESS_TIMEOUT_SEC:.0f} s on "
            f"{Path(str(request['input_path'])).name} "
            f"(device: {'cpu' if request['use_cpu'] else 'cuda'}). A CPU run of a whole spine can "
            "exceed this budget; retry on a GPU, or segment a cropped volume."
        ) from expired

    if completed.returncode != 0 or not result_path.exists():
        tail = "\n".join(completed.stderr.strip().splitlines()[-_ERROR_TAIL_LINES:])
        raise RuntimeError(f"SPINEPS failed on {Path(str(request['input_path'])).name}:\n{tail}")
    payload: dict[str, Any] = json.loads(result_path.read_text())
    return payload


def _raise_for_errcode(errcode: str, explanation: str, derivatives_dir: Path) -> None:
    """Turn a SPINEPS error code into an actionable exception.

    ``OK`` and ``ALL_DONE`` both mean success -- the second means the outputs
    already existed and were reused.

    Args:
        errcode: The ``ErrCode`` member name SPINEPS returned.
        explanation: SPINEPS's own one-line explanation of it.
        derivatives_dir: Where its outputs would be.

    Raises:
        ValueError: A model/input compatibility problem, which the caller can
            override.
        RuntimeError: Any other failure.
    """
    if errcode in ("OK", "ALL_DONE"):
        return
    if errcode == "COMPATIBILITY":
        # SPINEPS's generic text is written for its command line; say it for the tool.
        explanation = explanation.replace(" (see the warnings above)", "").replace(
            "pass --ignore-inference-compatibility", "pass ignore_compatibility=true"
        )
        raise ValueError(
            f"SPINEPS rejected the input as incompatible with the model: {explanation} "
            "Check the modality. The models expect an isotropic scan or the acquisition "
            "plane they were trained on (sagittal for MRI); a scan with thick slices can be "
            "resampled to isotropic voxels first (medmcp-tptbox process_nifti), or pass "
            "ignore_compatibility=true to run anyway."
        )
    hints = {
        "EMPTY": (
            "Does the image really show a spine, and is the modality right? An empty mask also "
            "happens when the spine crop finds nothing."
        ),
        "SHAPE": (
            "Resample or reorient the volume first -- the medmcp-tptbox stack's process_nifti can."
        ),
        "UNKNOWN": "Check the stack logs for the phase that failed; do not retry unchanged.",
    }
    raise RuntimeError(
        f"SPINEPS failed with {errcode}: {explanation} {hints.get(errcode, '')} "
        f"Partial outputs, if any, are under {derivatives_dir}."
    )


def _volumes_from_counts(
    counts: dict[str, int], voxel_volume_mm3: float, name_of: Callable[[int], str]
) -> dict[str, float]:
    """Convert per-label voxel counts into named volumes in mm³.

    Args:
        counts: Label value (as a string) to voxel count.
        voxel_volume_mm3: Volume of one voxel.
        name_of: Callable mapping a label value to a structure name.

    Returns:
        Structure name to volume in mm³.
    """
    volumes: dict[str, float] = {}
    for value, count in counts.items():
        name = name_of(int(value))
        volumes[name] = volumes.get(name, 0.0) + count * voxel_volume_mm3
    return volumes


def _instance_namer(labeling: bool) -> Callable[[int], str]:
    """Return the function that names instance-mask values.

    Without the labeling phase the instance ids are arbitrary (1, 2, 3 ... in
    the order the vertebrae were found), *not* anatomical levels, so naming them
    C1, C2 ... would be exactly the plausible-but-wrong labelling this stack
    warns the agent about. The 100/200 disc and endplate offsets still hold.

    Args:
        labeling: Whether the labeling model ran.

    Returns:
        A callable from mask value to structure name.
    """
    if labeling:
        return models.instance_label_name

    def unnamed(value: int) -> str:
        for offset, template in (
            (models.ENDPLATE_OFFSET, "endplate of instance {}"),
            (models.DISC_OFFSET, "disc below instance {}"),
        ):
            if value - offset in models.VERTEBRA_NAMES:
                return template.format(value - offset)
        if value in models.VERTEBRA_NAMES:
            return f"instance {value}"
        return f"unknown instance {value}"

    return unnamed


def _render_rules(modality_source: str) -> str:
    """Return the display rules for a segmentation result."""
    inferred = (
        "State that the modality was inferred from the "
        + modality_source
        + ", and offer a re-run with an explicit modality if that is wrong. "
        if modality_source != "argument"
        else ""
    )
    return (
        "DISPLAY RULES:\n"
        "Relay every entry of warnings first, verbatim.\n"
        "Then report, as a short list: the semantic mask (semantic_path), the instance mask "
        "(instance_path), the centroids (centroids_path) and the QC snapshot (snapshot_path); "
        "the modality and device used; and the vertebrae found (vertebrae), with n_discs.\n"
        f"{inferred}"
        "If reused is true, say the outputs already existed and were not recomputed.\n"
        "Mention the two volume CSVs only if the user asked about sizes or volumes.\n"
        "Do not quote label integers from memory: call list_spine_labels for the modality that "
        "produced the mask.\n"
        "These are research outputs from an automatic segmentation, not a clinical finding.\n"
        "The tool verified every path it returns -- do not re-check them.\n"
        "NEXT ACTION: offer to display snapshot_path so the user can sanity-check the result "
        "before anything is built on it, then stop."
    )


def segment_spine(
    input_path: Path,
    output_dir: Path | None = None,
    modality: models.Modality = "auto",
    labeling: bool = True,
    device: Device = "auto",
    override: bool = False,
    ignore_compatibility: bool = False,
) -> SpineSegmentationResult:
    """Segment the whole spine in a sagittal T2w MR or CT volume with SPINEPS.

    Produces a semantic mask of the spinal structures, an instance mask
    separating individual vertebrae and intervertebral discs, named vertebra
    levels, centroids and a QC snapshot, plus per-structure volume tables.
    Files: ``<stem>_seg-semantic_desc-spineps_dseg.nii.gz`` and
    ``<stem>_seg-instance_desc-spineps_dseg.nii.gz`` (each with a ``.tsv`` of
    its labels and a ``.json`` sidecar), ``<stem>_desc-spineps/`` (SPINEPS's own
    derivatives tree), and ``<stem>_semantic-volumes.csv``,
    ``<stem>_instance-volumes.csv``, ``<stem>_centroids.json`` and
    ``<stem>_snapshot.png`` with their sidecars.

    Args:
        input_path: Absolute path to a 3D NIfTI (``.nii`` / ``.nii.gz``).
        output_dir: Where to write. Default: the masks, the SPINEPS folder
            (``<stem>_desc-spineps/``) and their label tables go beside the
            input, and the volume tables, centroids and snapshot go to
            ``results/medmcp/spine/``. A folder you give is used as it is for
            all of them.
        modality: ``"t2w"``, ``"ct"``, or ``"auto"`` to infer from the file name
            and then the intensity range.
        labeling: Also name each vertebra (C1, T5, L3 ...). Without it the
            instance mask is unnamed.
        device: ``"auto"``, ``"cuda"`` or ``"cpu"``. ``"mps"`` runs on CPU.
        override: Recompute outputs that already exist instead of reusing them.
        ignore_compatibility: Run even when SPINEPS considers the input
            incompatible with the model (wrong plane, unexpected resolution).

    Returns:
        The output paths, the models and device used, the vertebrae found, and
        any warnings.

    Raises:
        ValueError: The input, the modality or the acquisition plane is
            unusable, or a required model is not baked into this image.
        RuntimeError: SPINEPS failed, timed out, or produced no outputs.
    """
    path = _spine.validate_input_image(Path(input_path))
    info = _spine.read_volume_info(path)
    warnings = _spine.input_warnings(path, info)

    requested = modality.strip().lower()
    if requested == "auto":
        resolved_modality, modality_source = _spine.infer_modality(path, info)
    elif requested in models.TRIPLES:
        resolved_modality, modality_source = requested, "argument"  # pyright: ignore[reportAssignmentType]
    else:
        raise ValueError(
            f"unsupported modality {modality!r}; expected 't2w', 'ct' or 'auto'. "
            "Call list_spine_models() to see what this image ships."
        )
    triple = models.triple_for(resolved_modality)

    if info.plane not in _ACCEPTED_PLANES and not ignore_compatibility:
        raise ValueError(
            f"{path.name} looks like a {info.plane} acquisition (voxel size "
            f"{info.zooms[0]:.2f} x {info.zooms[1]:.2f} x {info.zooms[2]:.2f} mm). SPINEPS is "
            "validated on sagittal and isotropic volumes and SPINEPS itself would reject this "
            "several minutes into the run. Reorient or resample it first (the medmcp-tptbox "
            "stack's process_nifti can), or pass ignore_compatibility=true to run anyway."
        )
    _preflight_weights(triple, labeling)

    resolved_device = _spine.resolve_device(device)
    use_cpu = resolved_device != "cuda"
    if device == "mps":
        warnings.append("SPINEPS has no Metal (mps) backend; this ran on the CPU instead.")
    if use_cpu:
        warnings.append(
            "Running on the CPU. A whole-spine run takes 20-60 minutes there against a few "
            f"minutes on a GPU, and may exceed this stack's {SUBPROCESS_TIMEOUT_SEC:.0f} s "
            f"budget. {_spine.cuda_unavailable_note() if device == 'auto' else ''}".strip()
        )

    stem = _spine.nii_stem(path)
    # SPINEPS's own derivatives tree is a set of files made together: it lives in
    # a set folder beside the input, which also holds the staged copy of the input.
    staging = _outputs.derived_set_folder(path, desc=_DESC, output_dir=output_dir)

    # SPINEPS derives its output names from the input's BIDS entities, so the
    # staged name decides them. A single `sub-<label>_<modality>` name keeps every
    # write inside `staging` (TPTBox builds `<dataset>/<derivative>/<file>` from
    # the path relative to the dataset root) and drops entities a model's
    # compatibility check would otherwise reject -- an `acq-lowresSag` key is
    # compared against "sagittal"/"sag"/"iso" and fails. The plane check above
    # replaces that, from the affine rather than from the file name.
    staged = staging / f"sub-{_spine.staged_subject(stem)}_{_BIDS_SUFFIX[resolved_modality]}.nii.gz"
    _spine.stage_input(path, staged)
    dropped = sorted(set(_spine.bids_entities(stem)) - {"sub"})
    if dropped:
        warnings.append(
            f"The BIDS entities {', '.join(dropped)} in the file name were not passed to SPINEPS; "
            "the acquisition plane was taken from the image geometry instead. Output names derive "
            f"from {staged.name}."
        )

    request: dict[str, Any] = {
        "input_path": str(path),
        "staged_path": str(staged),
        "dataset_dir": str(staging),
        "derivative_name": _DERIVATIVE_NAME,
        "model_semantic": triple["semantic"],
        "model_instance": triple["instance"],
        "model_labeling": triple["labeling"] if labeling else None,
        "use_cpu": use_cpu,
        "override": override,
        "ignore_compatibility": ignore_compatibility,
        "save_raw": False,
    }
    with tempfile.TemporaryDirectory(prefix="medmcp_spine_") as work:
        payload = _run_subprocess(request, Path(work))

    derivatives_dir = staging / _DERIVATIVE_NAME
    _raise_for_errcode(
        str(payload.get("errcode", "UNKNOWN")),
        str(payload.get("explanation", "")),
        derivatives_dir,
    )
    reused = str(payload.get("errcode")) == "ALL_DONE"
    if reused and not override:
        warnings.append(
            f"Outputs already existed under {derivatives_dir} and were reused rather than "
            "recomputed. Pass override=true for a fresh run."
        )

    spineps_outputs = {str(key): str(value) for key, value in dict(payload["outputs"]).items()}
    counts: dict[str, dict[str, int]] = payload.get("label_counts", {})
    voxel_volume = float(payload.get("voxel_volume_mm3", info.voxel_volume_mm3))

    semantic_labels = models.semantic_labels(resolved_modality)
    name_instance = _instance_namer(labeling)
    present_semantic = {
        value: semantic_labels.get(value, f"unknown_label_{value}")
        for value in sorted(int(key) for key in counts.get("spine", {}))
    }
    present_instance = {
        value: name_instance(value) for value in sorted(int(key) for key in counts.get("vert", {}))
    }
    parameters: dict[str, object] = {
        "modality": resolved_modality,
        "labeling": labeling,
        "models": {
            "semantic": triple["semantic"],
            "instance": triple["instance"],
            "labeling": triple["labeling"] if labeling else None,
        },
        "device": str(payload.get("device", resolved_device)),
        "ignore_compatibility": ignore_compatibility,
    }
    sidecars: list[str] = []

    def record(output: Path) -> None:
        sidecars.append(
            str(
                _outputs.write_sidecar(
                    output,
                    stack=_STACK,
                    tool="segment_spine",
                    sources=[path],
                    parameters=parameters,
                )
            )
        )

    # Copy SPINEPS's BIDS-named outputs to the convention's names. The
    # derivatives tree stays, for anything that wants the raw masks or the
    # per-phase intermediates.
    flat: dict[str, Path] = {}
    for key, kind in (("out_spine", "semantic"), ("out_vert", "instance")):
        flat[key] = _outputs.derived_path(
            path,
            desc=_DESC,
            suffix="dseg",
            entities={"seg": kind},
            output_dir=output_dir,
        )
    for key, what, ext in (("out_ctd", "centroids", ".json"), ("out_snap", "snapshot", ".png")):
        flat[key] = _outputs.result_path(_STACK, what, ext, source=path, output_dir=output_dir)
    for key, target in flat.items():
        source = Path(spineps_outputs.get(key, ""))
        if source.name and source.exists():
            shutil.copy2(source, target)
        else:
            raise RuntimeError(
                f"SPINEPS reported success but produced no {key} for {path.name}. "
                f"Look under {derivatives_dir}."
            )
    semantic_labels_path = _outputs.write_label_table(flat["out_spine"], present_semantic)
    instance_labels_path = _outputs.write_label_table(flat["out_vert"], present_instance)
    semantic_volumes_path = _spine.write_volumes_csv(
        _outputs.result_path(
            _STACK, "semantic-volumes", ".csv", source=path, output_dir=output_dir
        ),
        _volumes_from_counts(
            counts.get("spine", {}),
            voxel_volume,
            lambda value: semantic_labels.get(value, f"unknown_label_{value}"),
        ),
    )
    instance_volumes_path = _spine.write_volumes_csv(
        _outputs.result_path(
            _STACK, "instance-volumes", ".csv", source=path, output_dir=output_dir
        ),
        _volumes_from_counts(counts.get("vert", {}), voxel_volume, name_instance),
    )
    for written in (*flat.values(), semantic_volumes_path, instance_volumes_path, staging):
        record(written)

    vertebrae = (
        [
            models.VERTEBRA_NAMES[value]
            for value in present_instance
            if value in models.VERTEBRA_NAMES
        ]
        if labeling
        else []
    )
    n_discs = sum(
        1
        for value in present_instance
        if value < models.ENDPLATE_OFFSET and value - models.DISC_OFFSET in models.VERTEBRA_NAMES
    )
    if labeling and not vertebrae:
        warnings.append(
            "No vertebra was detected. Check the QC snapshot before using any of these outputs."
        )
    if not labeling:
        warnings.append(
            "Vertebra labeling was skipped, so the instance ids are not anatomical levels; "
            "vertebrae is empty by design."
        )

    return {
        "input_path": str(path),
        "modality": resolved_modality,
        "modality_source": modality_source,
        "models": {
            "semantic": triple["semantic"],
            "instance": triple["instance"],
            "labeling": triple["labeling"] if labeling else None,
        },
        "device": str(payload.get("device", resolved_device)),
        "semantic_path": str(flat["out_spine"]),
        "semantic_labels_path": str(semantic_labels_path),
        "semantic_volumes_path": str(semantic_volumes_path),
        "instance_path": str(flat["out_vert"]),
        "instance_labels_path": str(instance_labels_path),
        "instance_volumes_path": str(instance_volumes_path),
        "centroids_path": str(flat["out_ctd"]),
        "snapshot_path": str(flat["out_snap"]),
        "derivatives_dir": str(derivatives_dir),
        "sidecar_paths": sidecars,
        "vertebrae": vertebrae,
        "n_vertebrae": len(vertebrae),
        "n_discs": n_discs,
        "labeling": labeling,
        "crop_applied": bool(payload.get("crop_applied", False)),
        "reused": reused,
        "runtime_sec": float(payload.get("elapsed_sec", 0.0)),
        "spineps_outputs": spineps_outputs,
        "warnings": warnings,
        "_render": _render_rules(modality_source),
    }
