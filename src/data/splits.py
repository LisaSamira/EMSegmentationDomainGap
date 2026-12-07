"""Train/Val/Test-Splits (reines Python, ohne torch)."""
from __future__ import annotations

import random

from src.data.pairs import Pair
from src.data.tiff_io import natural_sort_key


def make_splits(
    pairs: list[Pair],
    n_train: int,
    n_val: int,
    n_test: int,
    split_seed: int = 0,
    mode: str = "contiguous",
) -> dict[str, list[Pair]]:
    """Feste Val-/Test-Mengen + geschachtelte Trainingsmengen.

    Val und Test hängen NICHT von n_train ab. Der Trainings-Pool wird mit split_seed gemischt,
    train = pool[:n_train]. Dadurch gilt train(15) ⊂ train(25) ⊂ ... ⊂ train(400): Unterschiede
    zwischen den Größen sind echte Größeneffekte und keine Stichproben-Effekte.

    mode="contiguous" (Standard): pro Sub-Datensatz werden Val/Test als zusammenhängende Blöcke
                       vom Ende der sortierten Liste genommen. Achtung: gruppiert nur nach
                       Sub-Datensatz, nicht nach LOC/Volume -> bei mehreren LOCs kann der
                       Schnitt durch ein Volume laufen (Z-Slice-Leakage zwischen Train und Val).
    mode="random":     globales Mischen (Gefahr: Nachbar-Slices desselben Volumens in Train & Test).
    """
    pairs = sorted(
        pairs,
        key=lambda p: (natural_sort_key(p.dataset), natural_sort_key(p.image.name)),
    )
    n = len(pairs)
    if n_train + n_val + n_test > n:
        raise ValueError(
            f"Zu wenige Bilder: {n} vorhanden, benötigt {n_train}+{n_val}+{n_test}="
            f"{n_train + n_val + n_test}. Mehr Sub-Datensätze wählen oder Größen reduzieren."
        )
    rng = random.Random(split_seed)
    if mode == "random":
        idx = list(range(n))
        rng.shuffle(idx)
        test = [pairs[i] for i in idx[:n_test]]
        val = [pairs[i] for i in idx[n_test : n_test + n_val]]
        pool = [pairs[i] for i in idx[n_test + n_val :]]
    elif mode == "contiguous":
        groups: dict[str, list[Pair]] = {}
        for p in pairs:
            groups.setdefault(p.dataset, []).append(p)
        test, val, pool = [], [], []
        rem_t, rem_v, rem_n = n_test, n_val, n
        for g in groups.values():
            m = len(g)
            t = round(rem_t * m / rem_n) if rem_n > 0 else 0
            v = round(rem_v * m / rem_n) if rem_n > 0 else 0
            test += g[m - t :]
            val += g[m - t - v : m - t]
            pool += g[: m - t - v]
            rem_t -= t
            rem_v -= v
            rem_n -= m
        rng.shuffle(pool)
    else:
        raise ValueError(f"Unbekannter split_mode: {mode}")
    if len(pool) < n_train:
        raise ValueError(f"Trainings-Pool ({len(pool)}) kleiner als n_train ({n_train}).")
    return {"train": pool[:n_train], "val": val, "test": test}
