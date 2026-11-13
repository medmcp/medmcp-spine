"""Tests for the container build: the label, the bake plan and the platform.

None of these build an image. They hold the Dockerfile and the workflow to the
invariants that only show up at install or inference time otherwise -- a wrong
timeout kills tool calls mid-run, a missing bake stalls the first call on a
download the container cannot make, and a foreign-arch image is refused by the
core with nothing in the stack's own CI to say why.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

from medmcp_spine import server
from medmcp_spine.tools import models, segmentation

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (REPO_ROOT / "Dockerfile").read_text()
IMAGES_WORKFLOW = (REPO_ROOT / ".github" / "workflows" / "images.yml").read_text()


def _stack_label() -> dict[str, Any]:
    """Return the parsed org.medmcp.stack label from the Dockerfile."""
    line = next(
        line for line in DOCKERFILE.splitlines() if line.startswith("LABEL org.medmcp.stack=")
    )
    payload: dict[str, Any] = json.loads(line.split("'", 2)[1])
    return payload


# ── the discovery label ──────────────────────────────────────────────────────


def test_the_label_is_what_the_core_needs() -> None:
    """The core builds the launch recipe from this, via `docker inspect`."""
    label = _stack_label()
    assert label["name"] == "medmcp-spine"
    assert label["gpu"] is True
    assert label["skills_path"] == "/app/src/medmcp_spine/skills"


def test_the_timeout_agrees_in_all_three_places() -> None:
    """The module constant, the discovery config and the image label.

    Three different consumers read this number -- the subprocess that runs
    inference, the core's uv-tool discovery, and `docker inspect` at install
    time -- so a drift shows up as a tool killed before it finishes.
    """
    assert server.server_config()["tool_timeout_sec"] == segmentation.SUBPROCESS_TIMEOUT_SEC
    assert float(_stack_label()["tool_timeout_sec"]) == segmentation.SUBPROCESS_TIMEOUT_SEC


def test_the_label_name_matches_the_console_script() -> None:
    """The core resolves <uv-tool-env>/bin/<command> by this name."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    scripts = pyproject["project"]["scripts"]
    entry_points = pyproject["project"]["entry-points"]["medmcp.stacks"]
    name = _stack_label()["name"]
    assert name in scripts
    assert name in entry_points
    assert f'ENTRYPOINT ["tini", "--", "{name}"]' in DOCKERFILE


# ── the bake ─────────────────────────────────────────────────────────────────


def test_the_bake_is_driven_by_the_registry_module() -> None:
    """Copied in alone, ahead of `COPY src`, so the layer keys on that one file."""
    assert "COPY src/medmcp_spine/tools/models.py /tmp/models_probe.py" in DOCKERFILE
    assert "weight_specs()" in DOCKERFILE
    assert "scripts/bake_one.py" in DOCKERFILE
    assert "verify_bake.py" in DOCKERFILE
    # The registry copy must precede the full source copy, or the cache key for a
    # five-gigabyte download layer would include every tool edit.
    assert DOCKERFILE.index("/tmp/models_probe.py") < DOCKERFILE.index("COPY src ./src")


def test_the_weight_directories_are_created_before_any_getter_runs() -> None:
    """get_mri_segmentor_models_dir() raises if its directory does not exist."""
    assert DOCKERFILE.index('mkdir -p "${SPINEPS_SEGMENTOR_MODELS}"') < DOCKERFILE.index(
        "retry /app/.venv/bin/python /tmp/bake_one.py"
    )


def test_the_crop_weights_are_linked_where_the_loader_reads_them() -> None:
    """TPTBox's inference loader does not honour $VIBESEG_WEIGHTS_PATH.

    Only ``auto_download.get_weights_dir()`` reads the env var, so the bake lands
    in /opt/vibeseg-models while ``inference_nnunet.run_inference_on_file()`` globs
    a hardcoded ``<TPTBox>/segmentation/nnUNet/nnUNet_results`` and re-raises its
    own StopIteration when that is missing -- "coroutine raised StopIteration" on
    every CT, whose semantic model makes the crop mandatory. The link has to come
    after the last `uv sync`, the last step that can touch site-packages.
    """
    link = DOCKERFILE.index('ln -sfn "${VIBESEG_WEIGHTS_PATH}"')
    assert DOCKERFILE.rindex("uv sync --frozen --no-dev") < link
    # Asserted through the loader's own module attribute, not a copy of the path.
    assert "inference_nnunet import _model_path_" in DOCKERFILE[link:]


@pytest.mark.parametrize(
    "variable",
    [
        "SPINEPS_SEGMENTOR_MODELS",
        "VIBESEG_WEIGHTS_PATH",
        "SPINEPS_NO_CITATION_REMINDER",
        "nnUNet_raw",
        "nnUNet_preprocessed",
        "nnUNet_results",
    ],
)
def test_the_runtime_environment_is_declared(variable: str) -> None:
    """Each of these is load-bearing; see the Dockerfile's comments."""
    assert re.search(rf"^(?:ENV )?\s*{re.escape(variable)}=", DOCKERFILE, re.MULTILINE), variable


def test_the_env_var_names_match_the_registry() -> None:
    """The tools read the weights directory through these names."""
    assert models.SPINEPS_MODELS_ENV == "SPINEPS_SEGMENTOR_MODELS"
    assert models.VIBESEG_MODELS_ENV == "VIBESEG_WEIGHTS_PATH"
    assert f"{models.SPINEPS_MODELS_ENV}=/opt/spineps-models" in DOCKERFILE
    assert f"{models.VIBESEG_MODELS_ENV}=/opt/vibeseg-models" in DOCKERFILE


def test_downloads_are_retried_per_model() -> None:
    """A 5xx on one archive must not restart a five-gigabyte layer."""
    assert "/usr/local/bin/retry" in DOCKERFILE
    assert "retry /app/.venv/bin/python /tmp/bake_one.py" in DOCKERFILE


def test_the_image_smoke_tests_itself() -> None:
    """CI cannot load a 16.7 GB image, so the build has to assert instead."""
    for needle in ("segment_spine", "list_spine_models", "list_spine_labels", "weights_present"):
        assert needle in DOCKERFILE, needle


# ── platform ─────────────────────────────────────────────────────────────────


def test_the_image_workflow_builds_amd64_only() -> None:
    """Deliberate, and documented in the workflow's own header.

    The header mentions ubuntu-24.04-arm when explaining why the leg is off, so
    check the matrix and the verification loop rather than grepping the file.
    """
    assert "runner: ubuntu-24.04-arm" not in IMAGES_WORKFLOW
    assert "arch: arm64" not in IMAGES_WORKFLOW
    assert "for plat in linux/amd64;" in IMAGES_WORKFLOW
    assert "amd64 only, deliberately" in IMAGES_WORKFLOW


def test_the_arm64_toolchain_stays_in_the_dockerfile() -> None:
    """So re-enabling the leg is a workflow change, not a Dockerfile change."""
    assert 'if [ "$(dpkg --print-architecture)" = "arm64" ]' in DOCKERFILE
    assert "ARG CMAKE_BUILD_PARALLEL_LEVEL" in DOCKERFILE


def test_antspyx_still_has_no_aarch64_wheel() -> None:
    """The stated reason for amd64-only. When this fails, re-enable the leg.

    antspyx is pinned to 0.6.3 by SPINEPS and publishes x86_64 wheels only. If a
    manylinux aarch64 wheel appears, the arm64 build stops needing a ~36 minute
    source compile and the second leg becomes affordable.
    """
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    antspyx = next(pkg for pkg in lock["package"] if pkg["name"] == "antspyx")
    wheels = [wheel["url"] for wheel in antspyx.get("wheels", [])]
    assert wheels, "antspyx has no wheels at all in the lock"
    # macosx_*_arm64 wheels do not help a linux/arm64 image, so exclude them.
    aarch64 = [url for url in wheels if ("aarch64" in url or "arm64" in url) and "macos" not in url]
    assert not aarch64, (
        f"antspyx {antspyx['version']} now ships {aarch64}: re-enable the arm64 leg in "
        ".github/workflows/images.yml and delete this test."
    )


def test_torch_is_the_fleet_pin_from_the_cu128_index() -> None:
    """One validated torch + CUDA combination across every GPU stack."""
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    torch = next(pkg for pkg in lock["package"] if pkg["name"] == "torch")
    assert torch["version"].startswith("2.7.1")
    assert "download.pytorch.org/whl/cu128" in json.dumps(torch["source"])
