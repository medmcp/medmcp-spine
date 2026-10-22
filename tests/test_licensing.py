"""NOTICE and README must agree about what this stack redistributes.

The image bakes third-party model weights, so it redistributes them: each stays
under its own license and carries its own citation requirement. A NOTICE that
has drifted from the README is how an attribution quietly goes missing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTICE = (REPO_ROOT / "NOTICE").read_text()
README = (REPO_ROOT / "README.md").read_text()
LICENSE = (REPO_ROOT / "LICENSE").read_text()

#: The DOIs this stack's outputs should be cited with.
DOIS = (
    "10.1007/s00330-024-11155-y",  # SPINEPS, Eur Radiol 2024
    "10.1007/s00330-025-12035-9",  # VIBESegmentator, Eur Radiol 2025
    "10.1038/s41592-020-01008-z",  # nnU-Net, Nat Methods 2021
)

#: Everything the image bundles or bakes.
BUNDLED = ("SPINEPS", "VIBESegmentator", "TPTBox", "nnU-Net", "ANTs", "MONAI")


def test_notice_names_this_package_and_its_licence() -> None:
    """Not the template it was scaffolded from."""
    assert NOTICE.startswith("medmcp-spine\n")
    assert "medmcp-template" not in NOTICE.split("Scaffolding")[0]
    assert "Apache License, Version 2.0" in NOTICE
    assert "Apache License" in LICENSE


@pytest.mark.parametrize("name", BUNDLED)
def test_every_bundled_component_is_attributed_in_both_places(name: str) -> None:
    """The README table and NOTICE are two views of one list."""
    assert name in NOTICE, f"{name} is missing from NOTICE"
    assert name in README, f"{name} is missing from README"


@pytest.mark.parametrize("doi", DOIS)
def test_the_citations_agree(doi: str) -> None:
    """A result produced here should cite the method, not this package."""
    assert doi in NOTICE, f"{doi} is missing from NOTICE"
    assert doi in README, f"{doi} is missing from README"


def test_notice_says_the_weights_are_baked_in() -> None:
    """Redistributing weights is the obligation that makes NOTICE necessary."""
    assert "baked into the published image" in NOTICE


def test_the_readme_says_this_is_not_for_clinical_use() -> None:
    """Required of every stack in the ecosystem."""
    assert "not licensed for clinical use" in README
