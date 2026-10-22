"""What this image can run and what its output labels mean.

Both tools answer from :mod:`medmcp_spine.tools.models` alone -- no SPINEPS, no
TPTBox, no weights on disk -- so they are instant, they behave identically in a
development checkout, and the agent can call them freely before committing to a
segmentation run.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from medmcp_spine.tools import _spine, models


class SpineModelsResult(TypedDict):
    """What `list_spine_models` returns."""

    available: list[models.ModelSpec]
    unavailable: list[models.ModelSpec]
    modalities: list[str]
    spineps_version: str
    weights_dir: str
    weights_present: bool
    warnings: list[str]
    _render: str


class SpineLabelsResult(TypedDict):
    """What `list_spine_labels` returns."""

    semantic: dict[str, dict[str, str]]
    semantic_note: str
    instance: dict[str, str]
    instance_note: str
    modalities: list[str]
    warnings: list[str]
    _render: str


def list_spine_models() -> SpineModelsResult:
    """List the SPINEPS models in this image and whether they can run offline.

    Returns:
        The models baked into the image, those SPINEPS knows but this image does
        not ship, the modalities that can be segmented, and where the weights
        live.
    """
    weights_dir = _spine.spineps_models_dir()
    manifest = _spine.baked_manifest(weights_dir)
    warnings: list[str] = []
    if manifest is None:
        warnings.append(
            f"No baked-weight manifest in {weights_dir}, so this is a development install rather "
            "than the published image. Models will be downloaded on first use, which needs "
            "network access."
        )
    else:
        unexpected = [
            model["model_id"]
            for model in models.baked_models()
            if model["model_id"] not in manifest
        ]
        if unexpected:
            warnings.append(
                f"The registry lists {', '.join(unexpected)} as baked, but the image's manifest "
                "does not. Those models cannot run here."
            )
    return {
        "available": list(models.baked_models()),
        "unavailable": list(models.unavailable_models()),
        "modalities": sorted(models.TRIPLES),
        "spineps_version": models.SPINEPS_VERSION,
        "weights_dir": str(weights_dir),
        "weights_present": manifest is not None,
        "warnings": warnings,
        "_render": (
            "DISPLAY RULES:\n"
            "Report the modalities this image can segment. Name an unavailable model only if the "
            "user asked about that contrast, and then say it is not shipped in this image and "
            "cannot be downloaded, because the stack runs without network access.\n"
            "Relay every entry of warnings.\n"
            "NEXT ACTION: if the user has a scan of a supported modality, offer to segment it; "
            "otherwise stop."
        ),
    }


def list_spine_labels(modality: Literal["all", "t2w", "ct"] = "all") -> SpineLabelsResult:
    """Explain the label values in the segmentation masks.

    Call this before interpreting, extracting or measuring any structure.

    Args:
        modality: Restrict the semantic tables to ``"t2w"`` or ``"ct"``, or
            ``"all"`` for both.

    Returns:
        The semantic label map per modality and the instance numbering
        convention.

    Raises:
        ValueError: The modality has no label table in this image.
    """
    wanted = modality.strip().lower()
    selected: list[models.Resolved]
    if wanted == "all":
        selected = sorted(models.SEMANTIC_LABELS)
    elif wanted in models.SEMANTIC_LABELS:
        selected = [wanted]
    else:
        raise ValueError(
            f"unsupported modality {modality!r}; expected 't2w', 'ct' or 'all'. Only those two "
            "modalities have models in this image."
        )

    return {
        "semantic": {
            key: {str(value): name for value, name in models.semantic_labels(key).items()}
            for key in selected
        },
        "semantic_note": (
            "Values in the semantic mask (*_spine_dseg.nii.gz), following TPTBox's Location "
            "numbering. The sets differ by modality: the CT model emits the sacrum as subregions "
            "(70-74) and a Dens_axis and Metal class, and has no spinal cord or canal; the T2w "
            "model emits cord (60), canal (61) and a single sacrum label (26, named S1). Labels "
            "52 and 53 come from post-processing, not from the network."
        ),
        "instance": {str(value): name for value, name in sorted(models.VERTEBRA_NAMES.items())},
        "instance_note": (
            "Values in the instance mask (*_vert_dseg.nii.gz). Each vertebra carries its own id "
            f"from the table above; the disc below vertebra X is {models.DISC_OFFSET} + X and its "
            f"endplate is {models.ENDPLATE_OFFSET} + X. T13 (28) and L6 (25) are transitional "
            "levels and appear only when present."
        ),
        "modalities": [str(key) for key in selected],
        "warnings": [],
        "_render": (
            "DISPLAY RULES:\n"
            "Use the table for the modality that produced the mask -- quoting CT labels for a "
            "T2w result, or the reverse, names the wrong anatomy and yields measurements that "
            "look plausible and are wrong.\n"
            "Quote only the labels relevant to the question, not the whole table.\n"
            "If a mask holds a value this table does not list, say so rather than naming it.\n"
            "NEXT ACTION: answer the user's question about the labels, then stop."
        ),
    }
