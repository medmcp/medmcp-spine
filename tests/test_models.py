"""Tests for the model registry — the one place the image and the tools agree."""

from __future__ import annotations

import importlib.metadata
import importlib.util
from pathlib import Path
from typing import Any

import pytest

from medmcp_spine.tools import models

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_standalone() -> Any:
    """Load models.py the way the Dockerfile does: by path, with no package."""
    path = REPO_ROOT / "src" / "medmcp_spine" / "tools" / "models.py"
    spec = importlib.util.spec_from_file_location("models_probe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_registry_loads_standalone_by_path() -> None:
    """The weight-bake layer imports this file alone, before `COPY src`.

    If it ever grows a relative import or a dependency, the Dockerfile breaks at
    the one step whose failure is most expensive to discover.
    """
    probe = _load_standalone()
    assert [m["model_id"] for m in probe.weight_specs()] == [
        m["model_id"] for m in models.weight_specs()
    ]
    assert probe.SEMANTIC_LABELS == models.SEMANTIC_LABELS


def test_version_matches_the_installed_distribution() -> None:
    """The registry mirrors one release; a silent bump would invalidate its tables."""
    assert importlib.metadata.version("spineps") == models.SPINEPS_VERSION


def test_every_model_a_triple_names_is_baked() -> None:
    """A triple pointing at an unbaked model would try to download at inference time."""
    baked = {m["model_id"] for m in models.baked_models()}
    for modality, triple in models.TRIPLES.items():
        for phase, model_id in triple.items():
            assert model_id in baked, f"{modality}/{phase} -> {model_id} is not baked"


def test_bake_plan_covers_every_baked_model_once_and_crops_last() -> None:
    """One entry per model, and the largest download last."""
    plan = models.weight_specs()
    ids = [m["model_id"] for m in plan]
    assert len(ids) == len(set(ids))
    assert set(ids) == {m["model_id"] for m in models.baked_models()}
    assert plan[-1]["phase"] == "crop"


def test_the_crop_model_carries_a_dataset_id() -> None:
    """The crop phase resolves through TPTBox by numeric dataset id, not by name."""
    crop = [m for m in models.MODELS if m["phase"] == "crop"]
    assert len(crop) == 1
    assert crop[0]["dataset_id"] == 100
    assert crop[0]["baked"] is True
    assert "mandatory for ct" in crop[0]["description"].lower()


def test_unavailable_models_say_they_are_not_shipped() -> None:
    """The agent must be able to explain the gap instead of retrying a download."""
    unavailable = models.unavailable_models()
    assert {m["model_id"] for m in unavailable} == {"t1w", "vibe"}
    for model in unavailable:
        assert "not shipped" in model["description"].lower()


@pytest.mark.parametrize("modality", ["t2w", "ct"])
def test_semantic_tables_are_well_formed(modality: models.Resolved) -> None:
    """Positive, unique, sorted keys and non-empty names."""
    table = models.semantic_labels(modality)
    assert table
    assert all(isinstance(k, int) and k > 0 for k in table)
    assert all(v and not v.isdigit() for v in table.values())
    assert list(table) == sorted(table)


def test_the_two_semantic_tables_really_differ() -> None:
    """CT has the sacrum as subregions and no cord or canal; T2w is the other way."""
    t2w, ct = models.semantic_labels("t2w"), models.semantic_labels("ct")
    assert {60, 61} <= set(t2w) and t2w[26] == "S1"
    assert not {60, 61} & set(ct)
    assert {51, 70, 71, 72, 73, 74, 80} <= set(ct)
    assert t2w != ct


def test_unknown_modality_is_rejected_by_name() -> None:
    """Both lookups name what they do support."""
    for call in (models.triple_for, models.semantic_labels):
        with pytest.raises(ValueError, match="t2w"):
            call("t1w")  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, "C1"),
        (8, "T1"),
        (20, "L1"),
        (26, "S1"),
        (28, "T13"),
        (108, "disc below T1"),
        (119, "disc below T12"),
        (208, "endplate of T1"),
        (999, "unknown instance 999"),
    ],
)
def test_instance_label_names(value: int, expected: str) -> None:
    """The 100/200 offset convention, including the T13 and L6 anomalies."""
    assert models.instance_label_name(value) == expected


def test_weight_dirs_match_spineps_own_download_tables() -> None:
    """The folder name is what makes a baked model resolve offline.

    ``get_*_model("t2w")`` goes through the release-URL registry and only
    short-circuits when ``<models_dir>/<download_name>_<version>`` already
    exists, so a renamed folder in a new release means a silent ~GB download
    mid-inference. Recompute the names from SPINEPS's own tables instead of
    trusting the strings in the registry.
    """
    auto_download = pytest.importorskip("spineps.utils.auto_download")
    from spineps.seg_enums import SpinepsPhase

    phases = {
        "semantic": SpinepsPhase.SEMANTIC,
        "instance": SpinepsPhase.INSTANCE,
        "labeling": SpinepsPhase.LABELING,
    }
    for model in models.MODELS:
        if model["phase"] == "crop":
            continue
        model_id = model["model_id"]
        phase = phases[model["phase"]]
        version = auto_download.phase_to_version.get(
            f"{phase.name}_{model_id}", auto_download.phase_to_version[phase.name]
        )
        expected = f"{auto_download.download_names[model_id]}_{version}"
        assert model["weight_dir"] == expected, f"{model_id}: expected {expected}"


def test_label_names_resolve_the_way_spineps_resolves_them() -> None:
    """Every name in the tables is one SPINEPS could have written into a mask.

    ``seg_modelconfig`` resolves a config's label name through TPTBox's
    ``Location`` enum, falling back to ``v_name2idx`` for vertebra names (which
    is how the T2w model's ``"S1"`` becomes 26). A name/integer pair that
    disagrees with those tables would mislabel anatomy in every report.
    """
    vert_constants = pytest.importorskip("TPTBox.core.vert_constants")
    location, v_name2idx = vert_constants.Location, vert_constants.v_name2idx
    names = {member.name for member in location}
    for modality, table in models.SEMANTIC_LABELS.items():
        for value, name in table.items():
            if name in names:
                resolved = location[name].value
            else:
                assert name in v_name2idx, f"{modality}: {name!r} is not a TPTBox name"
                resolved = v_name2idx[name]
            assert resolved == value, f"{modality}: {name} is {resolved}, not {value}"
    for value, name in models.VERTEBRA_NAMES.items():
        assert v_name2idx[name] == value
