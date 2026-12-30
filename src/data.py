from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import load_dataset

DATASET = "cfilt/iitb-english-hindi"


def _get_pair(row: dict[str, Any]) -> tuple[str, str] | None:
    translation = row.get("translation")
    if isinstance(translation, dict):
        en, hi = translation.get("en", ""), translation.get("hi", "")
    else:
        en, hi = row.get("en", ""), row.get("hi", "")
    en, hi = str(en).strip(), str(hi).strip()
    if not en or not hi or "\n" in en or "\n" in hi:
        return None
    return en, hi


def load_parallel(split: str, max_examples: int | None = None, seed: int = 17) -> list[dict[str, str]]:
    ds = load_dataset(DATASET, split=split)
    if max_examples:
        ds = ds.shuffle(seed=seed).select(range(min(max_examples, len(ds))))
    result, seen = [], set()
    for row in ds:
        pair = _get_pair(row)
        if pair and (split != "train" or pair not in seen):
            if split == "train": seen.add(pair)
            result.append({"en": pair[0], "hi": pair[1]})
    return result


def load_synthetic(path: str | Path) -> list[dict[str, str]]:
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pair = _get_pair(row)
            if pair:
                pairs.append({"en": pair[0], "hi": pair[1]})
    return pairs
