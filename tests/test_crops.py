"""Crop-Tests (ohne GPU, ohne torch)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.data.crops import choose_crop, crop_rng, extract_crop, summarize_crops  # noqa: E402


def _blob(h=300, w=400, y0=100, x0=250, hh=30, ww=30):
    m = np.zeros((h, w), bool)
    m[y0:y0 + hh, x0:x0 + ww] = True
    return m


def test_crop_bounds_and_threshold_when_possible():
    m = _blob()
    img = np.random.default_rng(0).random(m.shape).astype(np.float32)
    ic, mc, meta = extract_crop(img, m, 128, 0.05, "a.tiff", 0)
    assert ic.shape == mc.shape == (128, 128)
    assert 0 <= meta["y"] <= 300 - 128 and 0 <= meta["x"] <= 400 - 128
    assert meta["fg_frac"] >= 0.05 and not meta["fallback"]
    assert mc.mean() == pytest.approx(meta["fg_frac"])  # gemeldeter Anteil == tatsächlicher Anteil
    assert np.array_equal(ic, img[meta["y"]:meta["y"] + 128, meta["x"]:meta["x"] + 128])


def test_deterministic_per_name_seed_size():
    m, img = _blob(), np.zeros((300, 400), np.float32)
    a = extract_crop(img, m, 128, 0.02, "n.tiff", 0)[2]
    assert a == extract_crop(img, m, 128, 0.02, "n.tiff", 0)[2]
    boxes = {extract_crop(img, m, 128, 0.02, f"n{i}.tiff", 0)[2]["y"] for i in range(20)}
    assert len(boxes) > 1  # verschiedene Namen -> verschiedene Crops
    assert crop_rng(0, 128, "x").integers(10**9) == crop_rng(0, 128, "x").integers(10**9)


def test_fallback_picks_maximum_fraction_and_never_new_empty():
    m = _blob(hh=3, ww=3)  # winzig: 9 px / 128² < 5 %
    img = np.zeros(m.shape, np.float32)
    _, mc, meta = extract_crop(img, m, 128, 0.05, "tiny.tiff", 0)
    assert meta["fallback"] and mc.sum() == 9  # ganzes Mito im Crop -> Maximum
    st = summarize_crops([meta])
    assert st["n_new_empty_crops"] == 0 and st["n_below_thr_nonempty"] == 1


def test_empty_mask_stays_empty_and_is_counted():
    m = np.zeros((200, 200), bool)
    _, mc, meta = extract_crop(np.zeros((200, 200), np.float32), m, 128, 0.05, "e.tiff", 0)
    assert mc.sum() == 0 and not meta["fallback"]
    st = summarize_crops([meta])
    assert st["n_empty_images"] == 1 and st["n_empty_crops"] == 1 and st["n_new_empty_crops"] == 0


def test_small_image_is_padded_with_mean_and_mask_zero():
    m = np.zeros((100, 150), bool)
    m[10:40, 10:40] = True
    img = np.full((100, 150), 0.4, np.float32)
    ic, mc, meta = extract_crop(img, m, 224, 0.05, "s.tiff", 0)
    assert ic.shape == mc.shape == (224, 224) and meta["padded"]
    assert meta["pad_mode"] == "mean"
    assert ic[-1, -1] == pytest.approx(0.4) and mc[-1, -1] == 0 and mc.sum() == 900


def test_small_image_is_reflected_with_mask():
    m = np.zeros((2, 2), bool)
    m[0, 0] = True
    img = np.arange(4, dtype=np.float32).reshape(2, 2)
    ic, mc, meta = extract_crop(img, m, 4, 0.0, "r.tiff", 0, pad_mode="reflect")
    assert ic.shape == mc.shape == (4, 4)
    assert meta["padded"] and meta["pad_mode"] == "reflect"
    assert meta["pad_h"] == 2 and meta["pad_w"] == 2
    assert mc[2:, 2:].sum() > 0  # Maske wurde ebenfalls gespiegelt, nicht mit 0 aufgefüllt
    st = summarize_crops([meta])
    assert st["n_padded"] == 1 and st["n_small"] == 1 and st["n_large"] == 0
    assert st["image_size_counts"] == {"2x2": 1}


def test_choose_crop_edge_position_reachable():
    m = np.zeros((130, 130), bool)
    m[129, 129] = True  # nur die Randposition (2, 2) enthält das Pixel
    y, x, frac, fb = choose_crop(m, 128, 0.0, np.random.default_rng(0), stride=16)
    assert frac >= 0
    y, x, frac, fb = choose_crop(m, 128, 1e-9, np.random.default_rng(0), stride=16)
    assert (y, x) == (2, 2) and not fb


def test_choose_crop_rejects_too_small():
    with pytest.raises(ValueError):
        choose_crop(np.zeros((50, 50), bool), 128, 0.05, np.random.default_rng(0))
