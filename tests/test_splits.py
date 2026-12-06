"""Split-Tests (ohne GPU, ohne torch): geschachtelte Trainingsmengen, feste Val/Test-Mengen, Determinismus."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from src.data.pairs import Pair  # noqa: E402
from src.data.splits import make_splits  # noqa: E402
from src.data.tiff_io import natural_sort_key  # noqa: E402


def _pairs(n_per_ds=(300, 200)):
    return [Pair(Path(f"/d/{ds}/images/img{i}.tiff"), Path(f"/d/{ds}/masks/img{i}.tiff"), ds)
            for ds, n in zip(("ds_a", "ds_b"), n_per_ds) for i in range(n)]


@pytest.mark.parametrize("mode", ["contiguous", "random"])
def test_nested_train_and_fixed_val_test(mode):
    pairs = _pairs()
    sizes = [15, 25, 50, 100, 200]
    sp = {n: make_splits(pairs, n, 25, 25, 0, mode) for n in sizes}
    for a, b in zip(sizes, sizes[1:]):
        assert [p.name for p in sp[a]["train"]] == [p.name for p in sp[b]["train"]][:a]  # geschachtelt
    for n in sizes:
        assert [p.name for p in sp[n]["val"]] == [p.name for p in sp[15]["val"]]  # val hängt nicht von n_train ab
        assert [p.name for p in sp[n]["test"]] == [p.name for p in sp[15]["test"]]
        names = [{p.name for p in sp[n][k]} for k in ("train", "val", "test")]
        assert len(sp[n]["val"]) == 25 and len(sp[n]["test"]) == 25
        assert not (names[0] & names[1]) and not (names[0] & names[2]) and not (names[1] & names[2])


def test_deterministic_and_seed_dependent():
    pairs = _pairs()
    a = [p.name for p in make_splits(pairs, 25, 25, 25, 0)["train"]]
    assert a == [p.name for p in make_splits(list(reversed(pairs)), 25, 25, 25, 0)["train"]]
    assert a != [p.name for p in make_splits(pairs, 25, 25, 25, 1)["train"]]


def test_contiguous_takes_blocks_from_end_of_each_dataset():
    sp = make_splits(_pairs(), 15, 25, 25, 0, "contiguous")
    test_a = [p.image.name for p in sp["test"] if p.dataset == "ds_a"]
    assert test_a == sorted(test_a, key=natural_sort_key) and test_a[-1] == "img299.tiff"


def test_errors():
    with pytest.raises(ValueError):
        make_splits(_pairs((20, 20)), 15, 25, 25)
    with pytest.raises(ValueError):
        make_splits(_pairs(), 15, 25, 25, mode="nope")


def test_natural_sort_key():
    names = ["heart_image10.tiff", "heart_image2.tiff", "heart_image1.tiff"]
    assert sorted(names, key=natural_sort_key) == ["heart_image1.tiff", "heart_image2.tiff", "heart_image10.tiff"]
