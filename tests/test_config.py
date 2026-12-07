"""Config-Tests (ohne GPU, ohne torch): die neuen YAML-Defaults müssen den früheren DEFAULTS aus train.py (v1.0) entsprechen."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from src import paths  # noqa: E402
from src.config import dataset_tag, derive_tag, load_defaults, parse_args, parse_override  # noqa: E402

# Kopie von DEFAULTS aus train.py im Tag v1.0_dataset_size_tests_448x448 (data_root/out_dir werden aus paths.py abgeleitet).
V1_DEFAULTS = dict(
    datasets="Bleck2018_SoleusBV2", train_size=25, val_size=25, test_size=25, split_mode="contiguous",
    split_seed=0, img_size=448, num_workers=4, cache_data=True,
    aug_flip=True, aug_rot90=True, aug_rot_deg=0.0, aug_intensity=0.2,
    model="dinov3", backbone_name="facebook/dinov3-vitl16-pretrain-lvd1689m", n_feature_layers=1,
    head_channels=256, head_dropout=0.1,
    epochs=100, batch_size=8, lr=1e-3, weight_decay=1e-2, warmup_frac=0.05, grad_clip=1.0, dice_weight=1.0,
    threshold=0.5, patience=20, amp=True, seed=0,
    wandb_project="sdg-datasize-tests", wandb_entity=None, wandb_mode="online",
)


def test_defaults_match_v1():
    d = load_defaults()
    for k, v in V1_DEFAULTS.items():
        assert d[k] == v, k
        assert type(d[k]) is type(v), f"{k}: {type(d[k])} statt {type(v)}"
    assert set(d) == set(V1_DEFAULTS) | {"data_root", "out_dir", "experiment", "backbone",
                                         "input_mode", "crop_min_fg", "crop_seed",
                                         "prefer_native_size", "native_size_min_total"}
    # Neue Optionen: Default = v1.0-Verhalten (Resize)
    assert d["input_mode"] == "resize" and d["crop_min_fg"] == 0.05 and d["crop_seed"] == 0
    assert d["prefer_native_size"] is True and d["native_size_min_total"] is None


def test_experiment_s01_is_consistent_with_defaults():
    d, e = load_defaults(), load_defaults("s01_datasize_448")
    assert {k: v for k, v in e.items() if k != "experiment"} == {k: v for k, v in d.items() if k != "experiment"}
    assert e["experiment"] == "s01_datasize_448"


def test_experiment_s02_is_crop_reflect_with_variable_size():
    e = load_defaults("s02_datasize_inputsize")
    assert e["input_mode"] == "crop_reflect" and e["crop_min_fg"] == 0.05
    assert e["prefer_native_size"] is True and e["native_size_min_total"] == 450
    assert e["experiment"] == "s02_datasize_inputsize"
    assert e["val_size"] == 25 and e["test_size"] == 25 and e["split_mode"] == "contiguous"
    cfg = parse_args(["--experiment", "s02_datasize_inputsize", "--img_size", "128"])
    assert cfg["img_size"] == 128 and cfg["input_mode"] == "crop_reflect"


def test_cli_overrides_and_types():
    cfg = parse_args(["--lr", "3e-4", "--amp", "false", "--train_size", "15", "--img_size=224", "--wandb_mode", "offline"])
    assert cfg["lr"] == 3e-4 and cfg["amp"] is False and cfg["train_size"] == 15
    assert cfg["img_size"] == 224 and cfg["wandb_mode"] == "offline"


def test_experiment_via_cli_and_precedence():
    cfg = parse_args(["--experiment", "s01_datasize_448", "--patience", "0"])
    assert cfg["experiment"] == "s01_datasize_448" and cfg["patience"] == 0


def test_paths_are_resolved(monkeypatch):
    monkeypatch.setenv("SDG_WORKSPACE", "/ws")
    monkeypatch.delenv("DATA_ROOT", raising=False)
    cfg = parse_args([])
    assert cfg["out_dir"] == "/ws/runs"
    assert cfg["data_root"] == "/ws/data/EMPIAR-11037/cem_mitolab"
    monkeypatch.setenv("DATA_ROOT", "/elsewhere/cem_mitolab")
    assert parse_args([])["data_root"] == "/elsewhere/cem_mitolab"
    assert parse_args(["--data_root", "/x"])["data_root"] == "/x"


def test_unknown_experiment_key_is_rejected(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("img_sze: 224\n")
    with pytest.raises(KeyError):
        load_defaults(str(f))


def test_parse_override_uses_default_types():
    d = load_defaults()
    assert parse_override(d, "epochs=50") == ("epochs", 50)
    assert parse_override(d, "amp=false") == ("amp", False)
    assert parse_override(d, "lr=3e-4") == ("lr", 3e-4)
    with pytest.raises(KeyError):
        parse_override(d, "nope=1")


def test_dataset_tags_match_v1():
    v1 = {"Bleck2018_SoleusBV2": "Bleck2018", "Wei2020_MitoEM-H": "Wei2020H", "Wei2020_MitoEM-R": "Wei2020R",
          "314W440Y68Pf573BO3p2_3D": "314W440", "5j54Gst6j5069xCUpF5M_2D": "5j54Gst"}
    for name, tag in v1.items():
        assert dataset_tag(name) == tag
        assert (paths.CONFIG_DIR / "data" / f"{name}.yaml").is_file()
    assert dataset_tag(None) == "all" and dataset_tag("") == "all"
    assert dataset_tag("Foo-Bar_2D, Baz") == derive_tag("Foo-Bar_2D") == "Foo-Bar"
