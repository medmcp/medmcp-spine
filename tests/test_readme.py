"""The README's tables must match the code they describe.

A tool inventory that has drifted is worse than none: it is what a reader trusts
when deciding whether this stack can do something, and what a reviewer checks a
pull request against.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from medmcp_spine.server import mcp
from medmcp_spine.tools import models

README = (Path(__file__).resolve().parents[1] / "README.md").read_text()

#: A markdown table row's first cell, when it is `backticked`.
_FIRST_CELL = re.compile(r"^\|\s*`([^`]+)`\s*\|", re.MULTILINE)


def _section(heading: str) -> str:
    """Return the README text under *heading*, up to the next heading."""
    start = README.index(heading)
    rest = README[start + len(heading) :]
    end = re.search(r"^#{2,3} ", rest, re.MULTILINE)
    return rest[: end.start()] if end else rest


async def test_the_tool_inventory_matches_the_registered_tools() -> None:
    """One row per tool, no extras, no omissions."""
    rows = set(_FIRST_CELL.findall(_section("## Tool inventory")))
    registered = {tool.name for tool in await mcp.list_tools()}
    assert rows == registered, f"README rows {sorted(rows)} vs tools {sorted(registered)}"


def test_the_models_table_matches_the_registry() -> None:
    """Including the two that are declared but not baked."""
    rows = set(_FIRST_CELL.findall(_section("## Models")))
    assert rows == {model["model_id"] for model in models.MODELS}


def test_the_models_table_marks_the_unbaked_ones() -> None:
    """A reader must be able to see at a glance what will not run offline."""
    section = _section("## Models")
    for model in models.unavailable_models():
        row = next(line for line in section.splitlines() if f"`{model['model_id']}`" in line)
        assert "| no |" in row, row


def test_the_skill_inventory_matches_the_shipped_skills() -> None:
    """The skills directory is what the core extracts from the image."""
    skills_root = Path(__file__).resolve().parents[1] / "src" / "medmcp_spine" / "skills"
    shipped = {path.name for path in skills_root.iterdir() if path.is_dir()}
    assert set(_FIRST_CELL.findall(_section("## Skill inventory"))) == shipped


def _label_rows() -> dict[int, dict[str, str]]:
    """Parse the README's semantic label table into {label: {modality: cell}}.

    The table groups labels into ranges ("41-48", with an en dash) and pairs
    ("52 / 53") because
    that reads better than twenty near-identical rows, so expand them here. A
    cell of "—" means the label does not occur for that modality.
    """
    rows: dict[int, dict[str, str]] = {}
    for line in _section("## Labels").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3 or not re.match(r"^[\d]", cells[0]):
            continue
        labels: list[int] = []
        for part in re.split(r"\s*/\s*", cells[0]):
            # \u2013 is the en dash the README's table uses for ranges.
            if match := re.fullmatch("(\\d+)\\s*[\u2013-]\\s*(\\d+)", part):
                labels += list(range(int(match.group(1)), int(match.group(2)) + 1))
            elif part.isdigit():
                labels.append(int(part))
        for label in labels:
            rows[label] = {"t2w": cells[1], "ct": cells[2]}
    return rows


def test_the_label_table_parses() -> None:
    """Guard the parser the next two tests rely on."""
    rows = _label_rows()
    assert rows, "no label rows found in the README's Labels section"
    assert rows[42]["t2w"] != "—"
    assert rows[60]["ct"] == "—"


@pytest.mark.parametrize("modality", ["t2w", "ct"])
def test_the_label_table_covers_every_label_in_the_registry(modality: str) -> None:
    """Every value a mask of this modality can carry is documented as present."""
    rows = _label_rows()
    for value, name in models.semantic_labels(modality).items():  # pyright: ignore[reportArgumentType]
        assert value in rows, f"label {value} ({name}) is missing from the README's table"
        assert rows[value][modality] != "—", (
            f"label {value} ({name}) occurs in {modality} masks but the README's table "
            "marks it absent"
        )


@pytest.mark.parametrize("modality", ["t2w", "ct"])
def test_the_label_table_claims_nothing_the_registry_denies(modality: str) -> None:
    """And the converse: no row promises a label that modality never emits."""
    registry = models.semantic_labels(modality)  # pyright: ignore[reportArgumentType]
    for value, cells in _label_rows().items():
        if cells[modality] == "—":
            assert value not in registry, (
                f"the README marks label {value} absent for {modality}, but the registry "
                f"lists it as {registry[value]}"
            )


def test_the_label_section_warns_that_the_sets_differ() -> None:
    """The single most consequential fact about these masks."""
    section = _section("## Labels")
    assert "differ by modality" in section
    assert "names the wrong anatomy" in section


def test_the_instance_convention_is_documented() -> None:
    """Offsets and the transitional levels are not guessable from a mask."""
    section = _section("## Labels")
    assert f"{models.DISC_OFFSET} + X" in section
    assert f"{models.ENDPLATE_OFFSET} + X" in section
    for name in ("C1", "T12", "L6", "T13", "Cocc"):
        assert name in section, name
