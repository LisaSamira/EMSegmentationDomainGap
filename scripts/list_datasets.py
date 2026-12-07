"""Sub-Datensätze und Bildanzahlen auflisten.

    python scripts/list_datasets.py --min_images 450
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import paths  # noqa: E402
from src.data.pairs import list_datasets  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sub-Datensätze und Bildanzahlen auflisten")
    ap.add_argument("--root", "--data_root", dest="root", default=str(paths.data_root()),
                    help="Default: $DATA_ROOT bzw. <Workspace>/data/EMPIAR-11037/cem_mitolab (siehe src/paths.py)")
    ap.add_argument("--min_images", type=int, default=0)
    a = ap.parse_args()
    counts = {k: v for k, v in list_datasets(paths.collection_root(a.root)).items() if v >= a.min_images}
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"{v:6d}  {k}")
    print(f"-> {len(counts)} Sub-Datensätze, {sum(counts.values())} Bilder")
