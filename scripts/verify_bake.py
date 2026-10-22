"""Prove the image can run offline, and that its label tables are right.

Build-time only, after scripts/bake_one.py has run for every baked model. Four
checks, each guarding a failure that would otherwise surface as a stalled tool
call or a mislabelled structure in a report:

1. every baked model id re-resolves to a folder inside ``$SPINEPS_SEGMENTOR_MODELS``
   -- the actual offline guarantee, since resolution goes through SPINEPS's
   release-URL registry and short-circuits only on the version-suffixed folder;
2. the folder matches the registry's ``weight_dir``, so the registry cannot drift
   from what the image holds;
3. ``$VIBESEG_WEIGHTS_PATH`` is not empty, because the CT semantic model's
   ``needs_corp`` makes the spine crop mandatory;
4. each baked semantic model's own ``inference_config.json`` resolves to a label
   set that is a *subset* of the registry's table for that modality. A subset,
   not an equality: post-processing also emits the 52/53 endplates, which no
   config declares.

It then writes ``baked_models.json`` into the weights directory, which is what
the tools read to refuse an unbaked model with a clear message.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any


def _load_registry() -> Any:
    """Load the registry module by path, the way the Dockerfile does."""
    candidates = [
        Path("/tmp/models_probe.py"),
        Path(__file__).resolve().parents[1] / "src" / "medmcp_spine" / "tools" / "models.py",
    ]
    path = next(candidate for candidate in candidates if candidate.exists())
    spec = importlib.util.spec_from_file_location("models_probe", path)
    if spec is None or spec.loader is None:  # pragma: no cover - unreachable in practice
        raise RuntimeError(f"could not load the model registry from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolved_labels(config_path: Path) -> dict[int, str]:
    """Resolve a model config's label names to the integers written into a mask.

    Mirrors ``spineps.utils.seg_modelconfig``: a name is looked up in TPTBox's
    ``Location`` enum first, then in ``v_name2idx`` (which is how the T2w
    model's ``"S1"`` becomes 26), and is otherwise already an integer.
    """
    from TPTBox.core.vert_constants import Location, v_name2idx

    config: dict[str, Any] = json.loads(config_path.read_text())
    labels: dict[int, str] = {}
    names = {member.name for member in Location}
    for value in dict(config.get("labels", {})).values():
        if isinstance(value, str) and value in names:
            labels[Location[value].value] = value
        elif isinstance(value, str) and value in v_name2idx:
            labels[int(v_name2idx[value])] = value
        elif isinstance(value, int):
            labels[value] = Location(value).name if value in set(Location) else str(value)
    return labels


def main() -> int:
    """Run every check and write the manifest.

    Returns:
        0 when the image is provably runnable offline, 1 otherwise.
    """
    from spineps.get_models import get_instance_model, get_labeling_model, get_semantic_model

    registry = _load_registry()
    models_dir = Path(os.environ[registry.SPINEPS_MODELS_ENV]).resolve()
    vibeseg_dir = Path(os.environ[registry.VIBESEG_MODELS_ENV]).resolve()
    getters = {
        "semantic": get_semantic_model,
        "instance": get_instance_model,
        "labeling": get_labeling_model,
    }

    problems: list[str] = []
    manifest: dict[str, str] = {}
    for model in registry.baked_models():
        model_id, phase = model["model_id"], model["phase"]
        if phase == "crop":
            continue
        folder = Path(str(getters[phase](model_id).model_folder)).resolve()
        if models_dir not in folder.parents:
            problems.append(
                f"{model_id} resolved to {folder}, which is outside {models_dir}: it would be "
                "downloaded at inference time."
            )
            continue
        if folder.name != model["weight_dir"]:
            problems.append(
                f"{model_id} resolved to {folder.name}, but the registry says "
                f"{model['weight_dir']}. Update models.py."
            )
        manifest[model_id] = str(folder)
        print(f"resolved {phase}/{model_id} -> {folder}", flush=True)

    crop = [model for model in registry.baked_models() if model["phase"] == "crop"]
    for model in crop:
        entries = (
            sorted(path.name for path in vibeseg_dir.iterdir()) if vibeseg_dir.is_dir() else []
        )
        if not entries:
            problems.append(
                f"{vibeseg_dir} is empty, so the spine crop would download at inference time. "
                "The CT semantic model's needs_corp makes it mandatory."
            )
        else:
            manifest[model["model_id"]] = str(vibeseg_dir)
            print(f"resolved crop/{model['model_id']} -> {vibeseg_dir} {entries}", flush=True)

    for model in registry.baked_models():
        if model["phase"] != "semantic":
            continue
        modality = model["modality"]
        config_path = models_dir / model["weight_dir"] / "inference_config.json"
        if not config_path.exists():
            problems.append(f"{config_path} is missing; the bake did not complete.")
            continue
        declared = _resolved_labels(config_path)
        expected = registry.SEMANTIC_LABELS.get(modality, {})
        unexpected = {value: name for value, name in declared.items() if value not in expected}
        if unexpected:
            problems.append(
                f"{model['model_id']} declares labels the registry does not list: {unexpected}. "
                f"Add them to SEMANTIC_LABELS[{modality!r}] in models.py."
            )
        else:
            print(f"labels ok for {model['model_id']}: {sorted(declared)}", flush=True)

    if problems:
        for problem in problems:
            print(f"verify_bake: {problem}", file=sys.stderr)
        return 1

    manifest_path = models_dir / registry.BAKED_MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(
            {"spineps": registry.SPINEPS_VERSION, "models": manifest}, indent=2, sort_keys=True
        )
    )
    print(f"wrote {manifest_path} with {len(manifest)} models", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
