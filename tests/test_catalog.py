"""Tests for the two read-only catalogue tools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from medmcp_spine.tools import _spine, catalog, models


@pytest.fixture
def weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A weights directory with a manifest listing every baked model."""
    directory = tmp_path / "weights"
    directory.mkdir()
    (directory / models.BAKED_MANIFEST_NAME).write_text(
        json.dumps(
            {
                "spineps": models.SPINEPS_VERSION,
                "models": {
                    model["model_id"]: f"/opt/spineps-models/{model['weight_dir']}"
                    for model in models.baked_models()
                },
            }
        )
    )
    monkeypatch.setattr(_spine, "spineps_models_dir", lambda: directory)
    return directory


# ── list_spine_models ────────────────────────────────────────────────────────


def test_available_and_unavailable_are_split(weights: Path) -> None:
    """The agent needs to know what it can run before offering to run it."""
    result = catalog.list_spine_models()
    assert {m["model_id"] for m in result["available"]} == {
        m["model_id"] for m in models.baked_models()
    }
    assert {m["model_id"] for m in result["unavailable"]} == {"t1w", "vibe"}
    assert result["modalities"] == ["ct", "t2w"]
    assert result["weights_present"] is True
    assert result["weights_dir"] == str(weights)
    assert result["warnings"] == []


def test_the_core_integration_tests_substrings_are_present(weights: Path) -> None:
    """The core's tests/test_spine_integration.py greps the serialised result."""
    blob = json.dumps(catalog.list_spine_models())
    for model_id in ("t2w", "ct", "instance", "ct_instance"):
        assert model_id in blob


def test_a_dev_install_says_the_weights_are_not_baked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a manifest, a call may try to download; say so up front."""
    monkeypatch.setattr(_spine, "spineps_models_dir", lambda: tmp_path / "absent")
    result = catalog.list_spine_models()
    assert result["weights_present"] is False
    assert any("development install" in warning for warning in result["warnings"])


def test_a_manifest_missing_a_registered_model_is_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registry and the image can only disagree if something went wrong."""
    directory = tmp_path / "weights"
    directory.mkdir()
    (directory / models.BAKED_MANIFEST_NAME).write_text(
        json.dumps({"spineps": models.SPINEPS_VERSION, "models": {"t2w": "/w/T2w_semantic"}})
    )
    monkeypatch.setattr(_spine, "spineps_models_dir", lambda: directory)
    result = catalog.list_spine_models()
    assert any("ct" in warning for warning in result["warnings"])


def test_models_render_tells_the_agent_not_to_retry_a_download(weights: Path) -> None:
    """An unavailable model is a dead end, not something to retry."""
    render = catalog.list_spine_models()["_render"]
    assert "network access" in render
    assert "NEXT ACTION" in render


# ── list_spine_labels ────────────────────────────────────────────────────────


def test_labels_default_to_both_modalities() -> None:
    """Both tables, keyed by modality, with string keys for JSON."""
    result = catalog.list_spine_labels()
    assert sorted(result["semantic"]) == ["ct", "t2w"]
    assert result["semantic"]["t2w"]["60"] == "Spinal_Cord"
    assert result["semantic"]["ct"]["73"] == "Sacrum_Body"
    assert result["modalities"] == ["ct", "t2w"]


def test_labels_can_be_restricted_to_one_modality() -> None:
    """Quoting the wrong modality's table is the mistake this prevents."""
    result = catalog.list_spine_labels("ct")
    assert list(result["semantic"]) == ["ct"]
    assert "60" not in result["semantic"]["ct"]


def test_labels_explain_the_instance_convention() -> None:
    """The offsets are not guessable from the mask alone."""
    result = catalog.list_spine_labels()
    assert result["instance"]["19"] == "T12"
    assert result["instance"]["28"] == "T13"
    assert "100 + X" in result["instance_note"]
    assert "200 + X" in result["instance_note"]


def test_labels_warn_that_the_sets_differ_by_modality() -> None:
    """This is the single most consequential thing about these masks."""
    result = catalog.list_spine_labels()
    assert "differ by modality" in result["semantic_note"]
    assert "names the wrong anatomy" in result["_render"]


def test_an_unsupported_modality_is_rejected_by_name() -> None:
    """t1w has no model here, so it has no label table either."""
    with pytest.raises(ValueError, match="'t2w', 'ct' or 'all'"):
        catalog.list_spine_labels("t1w")  # pyright: ignore[reportArgumentType]
