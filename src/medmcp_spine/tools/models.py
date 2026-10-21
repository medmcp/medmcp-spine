"""The SPINEPS models this stack ships, and the labels they produce.

Pure data, stdlib only. The container build loads this file **on its own** --
before the rest of the package is copied in -- to decide which weights to bake,
so the image can never ship a different set than the tools offer. Everything a
caller needs to interpret an output mask is here too, which is why
``list_spine_labels`` can answer without importing SPINEPS, torch or TPTBox.

Three couplings to one SPINEPS release (hence the exact pin in pyproject.toml):

* model ids -- ``spineps.utils.auto_download.download_names``;
* weight folder names -- ``download_names[id] + "_" + phase_to_version[...]``,
  which is what makes a baked model resolve offline (see ``scripts/verify_bake.py``);
* the semantic label integers -- each model's ``inference_config.json`` maps a
  network output index to a *name*, which SPINEPS resolves through TPTBox's
  ``Location`` enum, falling back to ``v_name2idx`` for vertebra names
  (``spineps/utils/seg_modelconfig.py``). The tables below hold the resolved
  integers, i.e. the values actually written into the mask.
"""

from typing import Literal, TypedDict

#: The SPINEPS release this registry mirrors. A test asserts it matches the
#: installed distribution, so a bump cannot slip past review.
SPINEPS_VERSION = "2.1.3"

#: Where SPINEPS looks for its weights; set by the Dockerfile.
SPINEPS_MODELS_ENV = "SPINEPS_SEGMENTOR_MODELS"

#: Where TPTBox looks for the VIBESeg crop weights; set by the Dockerfile.
VIBESEG_MODELS_ENV = "VIBESEG_WEIGHTS_PATH"

#: Written into the weights directory by the image build (scripts/verify_bake.py)
#: and read back by the tools, so a call can fail fast with "not baked into this
#: image" instead of stalling on a download the container cannot make.
BAKED_MANIFEST_NAME = "baked_models.json"

#: What ``segment_spine`` accepts. "auto" infers from the filename, then the
#: intensity range.
Modality = Literal["auto", "t2w", "ct"]

#: A modality the image can actually run.
Resolved = Literal["t2w", "ct"]

#: Pipeline phase. "crop" is TPTBox's VIBESeg spine crop, not a SPINEPS model.
Phase = Literal["semantic", "instance", "labeling", "crop"]


class ModelSpec(TypedDict):
    """One entry of the model registry."""

    model_id: str
    phase: Phase
    modality: str
    baked: bool
    weight_dir: str
    dataset_id: int | None
    description: str


class ModelTriple(TypedDict):
    """The three models one modality needs."""

    semantic: str
    instance: str
    labeling: str


#: The registry. ``weight_dir`` is the folder SPINEPS resolves the id to inside
#: ``$SPINEPS_SEGMENTOR_MODELS``; tests recompute it from SPINEPS's own download
#: tables so a release bump that renames a folder fails loudly.
#:
#: The crop model is listed first and baked last (it is the largest): it is **not
#: optional**. The CT semantic model's inference_config sets ``needs_corp: true``,
#: which makes the crop unconditional, and ``auto_crop_to_spine="auto"`` also
#: fires for high-resolution T2w. Without it baked, the first CT call tries to
#: pull ~2 GB mid-inference and dies in a container with no egress.
MODELS: tuple[ModelSpec, ...] = (
    {
        "model_id": "vibeseg-100",
        "phase": "crop",
        "modality": "any",
        "baked": True,
        "weight_dir": "Dataset100",
        "dataset_id": 100,
        "description": (
            "VIBESegmentator whole-body model (TPTBox dataset 100). Predicts the spine so the "
            "pipeline can crop to it before segmenting. Mandatory for CT (needs_corp) and used "
            "for high-resolution T2w."
        ),
    },
    {
        "model_id": "t2w",
        "phase": "semantic",
        "modality": "t2w",
        "baked": True,
        "weight_dir": "T2w_semantic_v1.0.9",
        "dataset_id": None,
        "description": "Semantic segmentation of 14 spinal structures on sagittal T2w MR.",
    },
    {
        "model_id": "instance",
        "phase": "instance",
        "modality": "t2w",
        "baked": True,
        "weight_dir": "instance_sagittal_v1.2.0",
        "dataset_id": None,
        "description": "Vertebra and disc instance masks from the T2w semantic mask.",
    },
    {
        "model_id": "t2w_labeling",
        "phase": "labeling",
        "modality": "t2w",
        "baked": True,
        "weight_dir": "T2w_labeling_v1.4.0",
        "dataset_id": None,
        "description": "Vertebra labeling (VERIDAH) for T2w MR: names each instance C1-L6/S1.",
    },
    {
        "model_id": "ct",
        "phase": "semantic",
        "modality": "ct",
        "baked": True,
        "weight_dir": "CT_semantic_v2.0.0",
        "dataset_id": None,
        "description": "Semantic segmentation of the spinal structures on CT.",
    },
    {
        "model_id": "ct_instance",
        "phase": "instance",
        "modality": "ct",
        "baked": True,
        "weight_dir": "CT_instance_v2.0.0",
        "dataset_id": None,
        "description": "Vertebra and disc instance masks from the CT semantic mask.",
    },
    {
        "model_id": "ct_labeling",
        "phase": "labeling",
        "modality": "ct",
        "baked": True,
        "weight_dir": "CT_labeling_v1.4.0",
        "dataset_id": None,
        "description": "Vertebra labeling for CT: names each instance C1-L6/S1.",
    },
    # Declared but deliberately not baked: available upstream, left out to keep
    # the image smaller. list_spine_models() reports them as unavailable so the
    # agent can explain the gap instead of failing on a download.
    {
        "model_id": "t1w",
        "phase": "semantic",
        "modality": "t1w",
        "baked": False,
        "weight_dir": "T1w_semantic_v1.0.9",
        "dataset_id": None,
        "description": "Semantic segmentation on T1w MR. Not shipped in this image.",
    },
    {
        "model_id": "vibe",
        "phase": "semantic",
        "modality": "vibe",
        "baked": False,
        "weight_dir": "Vibe_semantic_v1.0.9",
        "dataset_id": None,
        "description": "Semantic segmentation on VIBE MR. Not shipped in this image.",
    },
)

#: Which three models each runnable modality uses.
TRIPLES: dict[Resolved, ModelTriple] = {
    "t2w": {"semantic": "t2w", "instance": "instance", "labeling": "t2w_labeling"},
    "ct": {"semantic": "ct", "instance": "ct_instance", "labeling": "ct_labeling"},
}

#: Structures shared by both semantic models.
_SHARED_SEMANTIC: dict[int, str] = {
    41: "Arcus_Vertebrae",
    42: "Spinosus_Process",
    43: "Costal_Process_Left",
    44: "Costal_Process_Right",
    45: "Superior_Articular_Left",
    46: "Superior_Articular_Right",
    47: "Inferior_Articular_Left",
    48: "Inferior_Articular_Right",
    49: "Vertebra_Corpus_border",
    100: "Vertebra_Disc",
}

#: The split endplates. The CT model declares them itself; on T2w they are
#: produced by post-processing, which splits the generic Endplate (62) into a
#: superior and an inferior plate per vertebra and leaves whatever stays
#: unclaimed as 62 (spineps/phase_post.py). That asymmetry is why the build
#: checks each model's config against these tables as a *subset* rather than for
#: equality.
_POST_ENDPLATES: dict[int, str] = {
    52: "Vertebral_Body_Endplate_Superior",
    53: "Vertebral_Body_Endplate_Inferior",
}

#: The values in the semantic mask, **per modality**. The sets genuinely differ:
#: reading a CT mask with the T2w table names the wrong anatomy and produces
#: measurements that look plausible and are wrong.
#:
#: Transcribed from the baked models' own inference_config.json (resolved
#: through Location / v_name2idx, as seg_modelconfig does) and widened by what
#: post-processing can add:
#:   T2w_semantic_v1.0.9 declares 26, 41-49, 60, 61, 62, 100
#:   CT_semantic_v2.0.0  declares 41-53, 70-74, 80, 100
#: plus 52/53 on T2w and a leftover 62 on CT, both from phase_post.
SEMANTIC_LABELS: dict[Resolved, dict[int, str]] = {
    "t2w": dict(
        sorted(
            {
                **_SHARED_SEMANTIC,
                # 26 is the sacrum, which SPINEPS and TPTBox both name S1 (the
                # T2w model's config declares exactly that name).
                26: "S1",
                60: "Spinal_Cord",
                61: "Spinal_Canal",
                62: "Endplate",
                **_POST_ENDPLATES,
            }.items()
        )
    ),
    "ct": dict(
        sorted(
            {
                **_SHARED_SEMANTIC,
                50: "Vertebra_Corpus",
                51: "Dens_axis",
                62: "Endplate",
                70: "Sacrum_Sacral_Ala_Left",
                71: "Sacrum_Sacral_Ala_Right",
                72: "Sacrum_Posterior_Sacral_Elements",
                73: "Sacrum_Body",
                74: "Sacrum_Endplate",
                80: "Metal",
                **_POST_ENDPLATES,
            }.items()
        )
    ),
}

#: Instance ids after labeling: one per vertebra, cranio-caudal. The spellings
#: are TPTBox's own (``v_name2idx``) -- "Cocc", not "Coccyx" -- because that is
#: the vocabulary the centroid files and the rest of the ecosystem use, and a
#: test holds them to it.
VERTEBRA_NAMES: dict[int, str] = {
    1: "C1",
    2: "C2",
    3: "C3",
    4: "C4",
    5: "C5",
    6: "C6",
    7: "C7",
    8: "T1",
    9: "T2",
    10: "T3",
    11: "T4",
    12: "T5",
    13: "T6",
    14: "T7",
    15: "T8",
    16: "T9",
    17: "T10",
    18: "T11",
    19: "T12",
    20: "L1",
    21: "L2",
    22: "L3",
    23: "L4",
    24: "L5",
    25: "L6",
    26: "S1",
    27: "Cocc",
    28: "T13",
}

#: In the instance mask, vertebra X's disc is 100 + X and its endplate 200 + X.
DISC_OFFSET = 100
ENDPLATE_OFFSET = 200


def baked_models() -> tuple[ModelSpec, ...]:
    """Return the models baked into the image, in registry order."""
    return tuple(m for m in MODELS if m["baked"])


def unavailable_models() -> tuple[ModelSpec, ...]:
    """Return the models SPINEPS knows but this image does not ship."""
    return tuple(m for m in MODELS if not m["baked"])


def weight_specs() -> tuple[ModelSpec, ...]:
    """Return the bake plan: every baked model, biggest last.

    The container build reads this and bakes one model per invocation, so a flaky
    download re-fetches one archive instead of restarting a multi-gigabyte layer.

    Returns:
        The baked models with the crop model (the largest download) last.
    """
    baked = baked_models()
    return tuple(m for m in baked if m["phase"] != "crop") + tuple(
        m for m in baked if m["phase"] == "crop"
    )


def triple_for(modality: Resolved) -> ModelTriple:
    """Return the semantic/instance/labeling ids for *modality*.

    Args:
        modality: ``"t2w"`` or ``"ct"``.

    Returns:
        The three model ids that modality's pipeline needs.

    Raises:
        ValueError: The modality has no model triple in this image.
    """
    try:
        return TRIPLES[modality]
    except KeyError:
        raise ValueError(
            f"no models for modality {modality!r} in this image; "
            f"available: {', '.join(sorted(TRIPLES))}"
        ) from None


def semantic_labels(modality: Resolved) -> dict[int, str]:
    """Return the semantic mask's label map for *modality*.

    Args:
        modality: ``"t2w"`` or ``"ct"``.

    Returns:
        Mask value to structure name.

    Raises:
        ValueError: The modality has no label table in this image.
    """
    try:
        return SEMANTIC_LABELS[modality]
    except KeyError:
        raise ValueError(
            f"no semantic label table for modality {modality!r}; "
            f"available: {', '.join(sorted(SEMANTIC_LABELS))}"
        ) from None


def instance_label_name(value: int) -> str:
    """Name an instance-mask value.

    Args:
        value: A value found in the instance mask.

    Returns:
        The vertebra name (``"T1"``), or the disc/endplate that belongs to it
        (``"disc below T1"``, ``"endplate of T1"``), or ``"unknown instance
        <value>"`` for a value outside the convention.
    """
    if value in VERTEBRA_NAMES:
        return VERTEBRA_NAMES[value]
    for offset, template in ((ENDPLATE_OFFSET, "endplate of {}"), (DISC_OFFSET, "disc below {}")):
        vertebra = value - offset
        if vertebra in VERTEBRA_NAMES:
            return template.format(VERTEBRA_NAMES[vertebra])
    return f"unknown instance {value}"
