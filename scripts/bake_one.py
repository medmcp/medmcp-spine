"""Bake one model's weights into the image. Build-time only.

Run per model so a flaky download re-fetches one archive rather than restarting
a multi-gigabyte layer::

    python scripts/bake_one.py <phase> <model_id> <dataset_id>

The model is fetched by calling the same getter the tools call, which is the
point: SPINEPS resolves a built-in id through its release-URL registry and only
short-circuits when ``<models_dir>/<download_name>_<version>`` already exists.
A hand-placed directory with any other name would be ignored and the first call
would try to download, inside a container that has no network.
"""

from __future__ import annotations

import sys


def main(argv: list[str]) -> int:
    """Fetch one model's weights.

    Args:
        argv: ``[phase, model_id, dataset_id]``. ``dataset_id`` is used only by
            the ``crop`` phase and may be ``"0"`` otherwise.

    Returns:
        Process exit code.
    """
    if len(argv) != 3:
        print(f"usage: {sys.argv[0]} <phase> <model_id> <dataset_id>", file=sys.stderr)
        return 2
    phase, model_id, dataset_id = argv

    if phase == "crop":
        # The crop model is TPTBox's, not SPINEPS's, and is keyed by a numeric
        # dataset id. download_weights honours VIBESEG_WEIGHTS_PATH and also
        # pulls the extra folds.
        from TPTBox.segmentation.VibeSeg.auto_download import download_weights

        path = download_weights(int(dataset_id))
        print(f"baked crop/{model_id} -> {path}", flush=True)
        return 0

    from spineps.get_models import get_instance_model, get_labeling_model, get_semantic_model

    getters = {
        "semantic": get_semantic_model,
        "instance": get_instance_model,
        "labeling": get_labeling_model,
    }
    if phase not in getters:
        print(f"unknown phase {phase!r}; expected one of {sorted(getters)}, crop", file=sys.stderr)
        return 2
    model = getters[phase](model_id)
    print(f"baked {phase}/{model_id} -> {model.model_folder}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
