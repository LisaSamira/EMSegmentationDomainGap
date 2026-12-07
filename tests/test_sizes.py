"""Tests für die Bildgrößen-Auswahl (crop_reflect), ohne torch/GPU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.pairs import Pair  # noqa: E402
from src.data.sizes import select_pairs_by_size, size_rows, summarize_sizes  # noqa: E402


def _pairs(names):
    return [Pair(Path(f"/d/ds/images/{n}.tiff"), Path(f"/d/ds/masks/{n}.tiff"), "ds") for n in names]


def _shape_fn(sizes):
    return lambda p: sizes[p.stem]


def _sizes_by_name(pairs, sizes):
    return {p.name: sizes[p.image.stem] for p in pairs}


def test_select_prefers_large_when_enough():
    pairs = _pairs(["a", "b", "c"])
    sizes = {"a": (128, 128), "b": (32, 32), "c": (16, 16)}
    sel = select_pairs_by_size(pairs, 64, required_total=1, shape_fn=_shape_fn(sizes))
    assert [p.image.stem for p in sel.pairs] == ["a"]
    assert sel.stats["selection_reason"] == "large_only"
    assert sel.stats["n_large_available"] == 1 and sel.stats["n_small_available"] == 2
    assert sel.stats["n_selected"] == 1 and sel.stats["n_padded_selected"] == 0


def test_select_adds_small_when_not_enough():
    pairs = _pairs(["a", "b", "c"])
    sizes = {"a": (128, 128), "b": (32, 32), "c": (16, 16)}
    sel = select_pairs_by_size(pairs, 64, required_total=2, shape_fn=_shape_fn(sizes))
    assert len(sel.pairs) == 3
    assert sel.stats["selection_reason"] == "include_small"
    assert sel.stats["n_large_selected"] == 1 and sel.stats["n_small_selected"] == 2
    assert sel.stats["n_padded_selected"] == 2
    assert sel.stats["image_size_counts_selected"] == {"128x128": 1, "16x16": 1, "32x32": 1}


def test_select_can_be_disabled():
    pairs = _pairs(["a", "b"])
    sizes = {"a": (128, 128), "b": (32, 32)}
    sel = select_pairs_by_size(pairs, 64, required_total=1, prefer_large=False, shape_fn=_shape_fn(sizes))
    assert len(sel.pairs) == 2
    assert sel.stats["selection_reason"] == "prefer_large_disabled"


def test_summarize_sizes_and_rows():
    pairs = _pairs(["a", "b", "c"])
    sizes = _sizes_by_name(pairs, {"a": (128, 128), "b": (64, 32), "c": (32, 64)})
    st = summarize_sizes(pairs, sizes, 64)
    assert st["n"] == 3 and st["n_large"] == 1 and st["n_small"] == 2
    assert st["n_padded"] == 2 and st["n_padded_h"] == 1 and st["n_padded_w"] == 1
    assert st["n_padded_both"] == 0
    assert st["image_size_counts"] == {"128x128": 1, "32x64": 1, "64x32": 1}
    rows = size_rows(pairs, sizes, 64, "train")
    assert len(rows) == 3 and rows[0]["split"] == "train"
    assert rows[0]["orig_h"] == 128 and not rows[0]["padded"]
    assert rows[1]["pad_h"] == 0 and rows[1]["pad_w"] == 32
