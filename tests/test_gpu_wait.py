"""SPINEPS runs at once on a GPU whose memory looks busy (unified memory)."""

from __future__ import annotations

import sys
import types

import pytest

from medmcp_spine.tools import _run_spineps


def test_the_gpu_wait_is_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """``get_gpu_util`` drives only TPTBox's 40-minute wait loop; it must report idle."""
    predictor = types.ModuleType("TPTBox.segmentation.nnUnet_utils.predictor")
    predictor.get_gpu_util = lambda device: 0.95  # type: ignore[attr-defined]
    package = types.ModuleType("TPTBox.segmentation.nnUnet_utils")
    package.predictor = predictor  # type: ignore[attr-defined]
    for name, module in {
        "TPTBox": types.ModuleType("TPTBox"),
        "TPTBox.segmentation": types.ModuleType("TPTBox.segmentation"),
        "TPTBox.segmentation.nnUnet_utils": package,
        "TPTBox.segmentation.nnUnet_utils.predictor": predictor,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    _run_spineps._run_without_waiting_for_the_gpu()  # pyright: ignore[reportPrivateUsage]

    assert predictor.get_gpu_util("cuda:0") == 0.0  # type: ignore[attr-defined]
