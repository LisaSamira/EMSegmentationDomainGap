"""Erzeugt configs/data/<datensatz>.yaml für alle Sub-Datensätze unter DATA_ROOT.

Bestehende Dateien bleiben unberührt (außer mit --force). Der `tag` ist ein Kurzname für Ordnernamen in runs/;
er wird aus dem Datensatznamen abgeleitet und kann danach von Hand angepasst werden. Doppelte Tags werden gemeldet.

    python scripts/make_data_configs.py
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import paths  # noqa: E402
from src.config import derive_tag  # noqa: E402
from src.data.pairs import list_datasets  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", "--data_root", dest="root", default=str(paths.data_root()),
                    help="Default: $DATA_ROOT bzw. <Workspace>/data/EMPIAR-11037/cem_mitolab (siehe src/paths.py)")
    ap.add_argument("--force", action="store_true", help="bestehende Dateien überschreiben")
    a = ap.parse_args()

    out_dir = paths.CONFIG_DIR / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in list_datasets(paths.collection_root(a.root)):
        f = out_dir / f"{name}.yaml"
        if f.exists() and not a.force:
            continue
        with open(f, "w") as fh:
            yaml.safe_dump({"name": name, "tag": derive_tag(name)}, fh, sort_keys=False)
        print(f"[data-config] geschrieben: {f.relative_to(paths.REPO_ROOT)}")

    tags = defaultdict(list)
    for f in sorted(out_dir.glob("*.yaml")):
        cfg = yaml.safe_load(f.read_text()) or {}
        tags[cfg.get("tag")].append(f.stem)
    for tag, names in tags.items():
        if len(names) > 1:
            print(f"[data-config] WARNUNG: Tag '{tag}' mehrfach vergeben: {names} -> von Hand eindeutig machen")
    print(f"[data-config] {sum(len(v) for v in tags.values())} Datensatz-Configs in {out_dir}")
