"""Subprocess entry point that segments one volume with SPINEPS.

Inference runs out-of-process for three reasons:

1. **The stdio JSON-RPC stream must stay clean.** stdout belongs to the MCP
   framing, and SPINEPS is chatty on it: a citation banner on the pipeline entry
   points, nnU-Net's own progress output, ANTs printing from native code, and --
   observed on a plain ``import spineps`` -- MONAI's warning handler dumping a
   full traceback for an einops SyntaxWarning. Under ``mcp<2`` nothing shields
   fd 1 (mcp 2.x did, but it moved FastMCP and the ecosystem is pinned below it),
   so a single stray line would corrupt the session for good.
2. **Start-up stays fast.** The MCP server never imports torch, so tool
   discovery answers immediately instead of racing the agent's start-up budget.
3. **A crash or a CUDA OOM kills one call, not the server.**

Invoked as ``python -m medmcp_spine.tools._run_spineps <request> <result>``, both
JSON files. Diagnostics go to stderr, which the parent captures and quotes on
failure. The process exits 0 for any structured SPINEPS error code -- the result
file carries it and the parent decides what it means -- and non-zero only when
something was raised.

This is the one module that imports SPINEPS, TPTBox and torch, which is why it
is the one module pyright excludes (they ship no type information).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

#: Keep SPINEPS's rich citation banner (and its atexit repeat) out of the
#: captured output. Set before SPINEPS is imported, hence before anything else.
os.environ.setdefault("SPINEPS_NO_CITATION_REMINDER", "1")


def _count_labels(path: Path) -> dict[str, int]:
    """Return ``{label: voxel count}`` for a mask, excluding background.

    Args:
        path: A segmentation NIfTI.

    Returns:
        Mapping of label value (as a string, so it survives JSON) to voxel count.
        Empty if the file is missing.
    """
    if not path.exists():
        return {}
    import nibabel as nib
    import numpy as np

    data = np.asarray(nib.load(str(path)).dataobj)
    values, counts = np.unique(data, return_counts=True)
    return {
        str(int(value)): int(count)
        for value, count in zip(values, counts, strict=True)
        if int(value) != 0
    }


def _voxel_geometry(path: Path) -> dict[str, Any]:
    """Return the voxel volume, shape, zooms and orientation of a NIfTI."""
    import nibabel as nib
    from nibabel.orientations import aff2axcodes

    image = nib.load(str(path))
    zooms = [float(zoom) for zoom in image.header.get_zooms()[:3]]
    volume = 1.0
    for zoom in zooms:
        volume *= zoom
    return {
        "voxel_volume_mm3": volume,
        "shape": [int(size) for size in image.shape],
        "zooms": zooms,
        "orientation": "".join(aff2axcodes(image.affine)),
    }


def _device_report(use_cpu: bool) -> dict[str, Any]:
    """Return the device actually used, and the GPU's name when there is one."""
    import torch

    if use_cpu or not torch.cuda.is_available():
        return {"device": "cpu", "gpu_name": None}
    return {"device": "cuda", "gpu_name": str(torch.cuda.get_device_name(0))}


def _run_without_waiting_for_the_gpu() -> None:
    """Start inference at once instead of waiting for the GPU to look idle.

    TPTBox's nnU-Net predictor waits up to 40 min while more than 70 % of GPU
    memory is in use (``get_gpu_util``, read from ``torch.cuda.mem_get_info``).
    On unified-memory GPUs (DGX Spark / GB10) CUDA counts only the OS's free RAM
    as free and the page cache as used, so after any large file copy the GPU
    looks 95 % full and every run waits the whole 40 min. The stack runs on the
    GPU it was given; a real out-of-memory still fails loudly. The function is
    only used by that wait loop.
    """
    from TPTBox.segmentation.nnUnet_utils import predictor

    predictor.get_gpu_util = lambda device: 0.0  # pyright: ignore[reportAttributeAccessIssue]


def run(request: dict[str, Any]) -> dict[str, Any]:
    """Run the SPINEPS pipeline once and return a JSON-serialisable result.

    Args:
        request: The parent's request payload. See the module docstring for the
            contract; keys are ``staged_path``, ``dataset_dir``,
            ``derivative_name``, ``model_semantic``, ``model_instance``,
            ``model_labeling`` (nullable), ``use_cpu``, ``override``,
            ``ignore_compatibility`` and ``save_raw``.

    Returns:
        The result payload, including SPINEPS's error code name, its own output
        path mapping, per-label voxel counts and the resolved device.
    """
    import importlib.metadata

    from spineps.entrypoint import explain_errcode
    from spineps.get_models import get_instance_model, get_labeling_model, get_semantic_model
    from spineps.seg_run import segment_image
    from TPTBox import BIDS_FILE

    staged = Path(request["staged_path"])
    use_cpu = bool(request["use_cpu"])
    override = bool(request["override"])

    model_semantic = get_semantic_model(str(request["model_semantic"]), use_cpu=use_cpu).load()
    model_instance = get_instance_model(str(request["model_instance"]), use_cpu=use_cpu).load()
    labeling_id = request.get("model_labeling")
    model_labeling = (
        get_labeling_model(str(labeling_id), use_cpu=use_cpu).load() if labeling_id else None
    )

    _run_without_waiting_for_the_gpu()
    started = time.monotonic()
    outputs, errcode = segment_image(
        img_ref=BIDS_FILE(str(staged), dataset=str(request["dataset_dir"]), verbose=False),
        model_semantic=model_semantic,
        model_instance=model_instance,
        model_labeling=model_labeling,
        derivative_name=str(request["derivative_name"]),
        override_semantic=override,
        override_instance=override,
        override_postpair=override,
        override_ctd=override,
        save_raw=bool(request.get("save_raw", False)),
        # The staged name is ours and is BIDS-conform, but non-strict mode keeps
        # the naming layer from re-deriving entities we deliberately dropped.
        ignore_bids_filter=True,
        ignore_compatibility_issues=bool(request["ignore_compatibility"]),
        verbose=False,
    )
    elapsed = time.monotonic() - started

    paths = {str(key): str(value) for key, value in outputs.items()}
    semantic_path = Path(paths.get("out_spine", ""))
    instance_path = Path(paths.get("out_vert", ""))
    vibeseg_path = Path(paths.get("out_vibeseg", ""))

    explanation = explain_errcode(errcode)
    if errcode.name == "COMPATIBILITY":
        img_ref = BIDS_FILE(str(staged), dataset=str(request["dataset_dir"]), verbose=False)
        # Only the semantic model reads the scan; the instance model reads its mask.
        reasons = _compatibility_reasons(img_ref, [model_semantic])
        if reasons:
            explanation = " ".join(reasons)

    result: dict[str, Any] = {
        "errcode": errcode.name,
        "explanation": explanation,
        "outputs": paths,
        "label_counts": {
            "spine": _count_labels(semantic_path),
            "vert": _count_labels(instance_path),
        },
        "crop_applied": vibeseg_path.name != "" and vibeseg_path.exists(),
        "elapsed_sec": round(elapsed, 1),
        "spineps_version": importlib.metadata.version("spineps"),
        "tptbox_version": importlib.metadata.version("TPTBox"),
        **_device_report(use_cpu),
    }
    if semantic_path.exists():
        result.update(_voxel_geometry(semantic_path))
    return result


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _compatibility_reasons(img_ref: Any, models: list[Any]) -> list[str]:
    """Why SPINEPS called the input incompatible, in its own words.

    ``segment_image`` runs its check with ``verbose=False``, so the reasons are
    never printed and SPINEPS only returns its command-line hint ("see the
    warnings above"). Running the same check again, with its log captured, gives
    the caller the actual reason (wrong plane, modality key, ...).
    """
    from spineps.seg_utils import check_input_model_compatibility

    reasons: list[str] = []
    for model in models:
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                check_input_model_compatibility(img_ref, model, verbose=True)
        except Exception as exc:  # the reasons are a courtesy; never fail on them
            print(f"compatibility re-check failed: {exc}", file=sys.stderr)
            continue
        for line in _ANSI.sub("", buffer.getvalue()).splitlines():
            text = re.sub(r"^\s*\[[^\]]*\]\s*", "", line)
            # The reasons follow "<file> is incompatible with the selected model." on one line.
            text = re.sub(r"\S+ is incompatible with the selected model\.\s*", "", text).strip()
            if text and text not in reasons:
                reasons.append(text)
    return reasons


def main(argv: list[str] | None = None) -> int:
    """Read the request, run the pipeline, write the result.

    Args:
        argv: ``[request_path, result_path]``. Defaults to ``sys.argv[1:]``.

    Returns:
        0 on success -- including a structured SPINEPS failure, which the result
        file reports -- and 1 when something was raised.
    """
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(f"usage: {Path(__file__).name} <request.json> <result.json>", file=sys.stderr)
        return 2
    request_path, result_path = Path(args[0]), Path(args[1])
    request: dict[str, Any] = json.loads(request_path.read_text())

    # Belt and braces: the parent already captures this process's stdout, and
    # everything here points fd-1 writes at stderr as well, so even a direct
    # os.write(1, ...) from a native extension cannot reach the parent's stdout
    # if the capture is ever relaxed.
    with os.fdopen(os.dup(1), "w") as real_stdout:
        os.dup2(2, 1)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = run(request)
        finally:
            os.dup2(real_stdout.fileno(), 1)

    result_path.write_text(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
