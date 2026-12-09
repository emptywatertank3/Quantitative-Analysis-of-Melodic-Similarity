"""Build the 39-case Yuan perceptual mapping from source data at run time.

Inputs: config.json's yuan_csv, data/mcic_yuan_mapping_ids.csv, and an optional
legacy perceptual_mapping_csv for a one-time equality check.
Output: an in-memory DataFrame with mcic_case_id and
yuan_melody_perceptual_similarity; no score-bearing mapping is committed.
Command: called by run_reproduction.py and check_inputs.py; to validate directly,
run `python check_inputs.py` after configuring local inputs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def build_perceptual_mapping(
    yuan_csv: Path,
    ids_csv: Path,
    legacy_mapping_csv: Path | None = None,
) -> pd.DataFrame:
    ids = pd.read_csv(ids_csv, dtype={"case_name": str})
    required = {"yuan_stimuli_id", "mcic_case_id", "case_name", "match_status"}
    if not required.issubset(ids.columns):
        raise ValueError(f"ID map missing columns: {sorted(required - set(ids.columns))}")
    ids["yuan_stimuli_id"] = pd.to_numeric(ids["yuan_stimuli_id"], errors="raise").astype(int)
    if len(ids) != 40 or ids["yuan_stimuli_id"].nunique() != 40:
        raise ValueError("Expected 40 unique Yuan stimulus IDs in the ID map")
    matched = ids[ids["match_status"].eq("matched")].copy()
    excluded = ids[ids["match_status"].eq("excluded")]
    if len(matched) != 39 or set(excluded["yuan_stimuli_id"]) != {14}:
        raise ValueError("Expected 39 matched cases and only Yuan ID 14 excluded")
    matched["mcic_case_id"] = pd.to_numeric(matched["mcic_case_id"], errors="raise").astype(int)
    if matched["mcic_case_id"].nunique() != 39:
        raise ValueError("MCIC case IDs in the matched map must be unique")

    raw = pd.read_csv(yuan_csv, encoding="utf-8-sig")
    if not {"stimuli ID", "MelodySimilarity"}.issubset(raw.columns):
        raise ValueError("Yuan source must contain 'stimuli ID' and 'MelodySimilarity'")
    raw["yuan_stimuli_id"] = pd.to_numeric(raw["stimuli ID"], errors="raise").astype(int)
    if raw["yuan_stimuli_id"].duplicated().any():
        raise ValueError("Yuan source contains duplicate stimulus IDs")
    raw["yuan_melody_perceptual_similarity"] = pd.to_numeric(
        raw["MelodySimilarity"], errors="raise"
    )
    joined = matched.merge(
        raw[["yuan_stimuli_id", "yuan_melody_perceptual_similarity"]],
        on="yuan_stimuli_id", how="left", validate="one_to_one",
    )
    if len(joined) != 39 or joined["yuan_melody_perceptual_similarity"].isna().any():
        raise ValueError("Expected 39 matched source perceptual scores")

    result = joined[[
        "yuan_stimuli_id", "mcic_case_id", "case_name",
        "yuan_melody_perceptual_similarity",
    ]].copy()
    if legacy_mapping_csv is not None and Path(legacy_mapping_csv).is_file():
        legacy = pd.read_csv(legacy_mapping_csv)
        needed = {"mcic_case_id", "yuan_melody_perceptual_similarity"}
        if not needed.issubset(legacy.columns):
            raise ValueError("Legacy mapping lacks case IDs or perceptual scores")
        legacy = legacy[list(needed)].copy()
        legacy = legacy.dropna(subset=["mcic_case_id", "yuan_melody_perceptual_similarity"])
        legacy["mcic_case_id"] = pd.to_numeric(legacy["mcic_case_id"], errors="raise").astype(int)
        legacy = legacy.groupby("mcic_case_id", as_index=False).mean(numeric_only=True)
        check = result.merge(legacy, on="mcic_case_id", suffixes=("_source", "_legacy"),
                             how="outer", validate="one_to_one", indicator=True)
        if len(check) != 39 or not check["_merge"].eq("both").all():
            raise AssertionError("Runtime mapping cases differ from legacy mapping")
        if not np.allclose(
            check["yuan_melody_perceptual_similarity_source"],
            check["yuan_melody_perceptual_similarity_legacy"],
            rtol=0, atol=1e-12,
        ):
            raise AssertionError("Runtime Yuan scores differ from legacy mapping")
    return result
