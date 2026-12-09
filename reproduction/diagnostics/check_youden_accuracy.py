"""Standalone diagnostic for accuracy at Youden-optimal ROC thresholds.

Inputs: configured reproduction data plus a prior run's case_similarity_raw.csv
and labels loaded by run_reproduction.py. Outputs: all-config and Figure 3
diagnostic CSVs plus a note under results_diagnostics/youden/ by default.
Exact command (from reproduction/):
  `M2W_INPUT_RESULTS_DIR=results_seed_reference/seed_runs/seed1 python diagnostics/check_youden_accuracy.py`
No Word2Vec training is performed and no pipeline definition is changed.
"""
from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import run_reproduction


RESULTS = Path(os.environ.get(
    "M2W_INPUT_RESULTS_DIR", HERE / "results_seed_reference" / "seed_runs" / "seed1"
)).resolve()
OUT = Path(os.environ.get("M2W_DIAGNOSTICS_DIR", HERE / "results_diagnostics" / "youden")).resolve()
CONFIG = ["feature", "dictionary", "weight", "normalization", "normalization_order"]
DATASETS = ("Full", "Subset1", "Subset2")
MAJORITY_RATE = 66 / 108


def youden_summary(y: np.ndarray, scores: np.ndarray) -> dict:
    """Return both ends of the tied Youden optimum and existing best accuracy."""
    y = np.asarray(y, dtype=int)
    scores = np.round(np.asarray(scores, dtype=float), 10)
    if np.all(scores == scores[0]):
        return {"J_max": np.nan, "n_tied_thresholds": np.nan,
                "threshold_low": np.nan, "threshold_high": np.nan,
                "acc_youden_low": np.nan, "acc_youden_high": np.nan,
                "tpr_low": np.nan, "fpr_low": np.nan,
                "tpr_high": np.nan, "fpr_high": np.nan,
                "best_accuracy": np.nan, "note": "constant_scores"}

    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    fpr, tpr, thresholds = fpr[finite], tpr[finite], thresholds[finite]
    j = tpr - fpr
    j_max = float(np.max(j))
    ties = np.flatnonzero(np.abs(j - j_max) < 1e-12)
    # Keep the ROC threshold's aligned coordinates when selecting numeric ends.
    low_i = ties[np.argmin(thresholds[ties])]
    high_i = ties[np.argmax(thresholds[ties])]

    def acc_at(t):
        return float(np.mean((scores >= t).astype(int) == y))

    return {"J_max": j_max, "n_tied_thresholds": int(len(ties)),
            "threshold_low": float(thresholds[low_i]),
            "threshold_high": float(thresholds[high_i]),
            "acc_youden_low": acc_at(thresholds[low_i]),
            "acc_youden_high": acc_at(thresholds[high_i]),
            "tpr_low": float(tpr[low_i]), "fpr_low": float(fpr[low_i]),
            "tpr_high": float(tpr[high_i]), "fpr_high": float(fpr[high_i]),
            "best_accuracy": float(run_reproduction.best_accuracy_threshold(y, scores)[0]),
            "note": ""}


def tiny_example_check():
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.55, 0.7, 0.8, 0.9])
    result = youden_summary(y, s)
    print("Requested tiny example:", result)
    # The supplied example actually has a high-accuracy Youden optimum (.55).
    # Exercise the below-majority behavior with an inverted ranking: Youden's
    # only finite optimum is the all-positive endpoint, with 4/10 accuracy.
    y_below = np.array([0] * 6 + [1] * 4)
    s_below = np.array([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 0.1, 0.2, 0.3, 0.4])
    below = youden_summary(y_below, s_below)
    assert below["acc_youden_low"] < 0.6 and below["acc_youden_high"] < 0.6
    print("Below-majority test:", below)


def load_labels_and_membership():
    cases = run_reproduction.load_cases()
    by_id = {int(c["case_id"]): c for c in cases}
    full = [c for c in cases if c["Full"]]
    positives = sum(int(c["label"]) == 1 for c in full)
    negatives = sum(int(c["label"]) == 0 for c in full)
    assert (positives, negatives) == (42, 66), (positives, negatives)
    return by_id


def selected_figure_rows(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame[frame.feature == "all"].copy()
    full_auc = ((f.dataset == "Full") & (
        ((f.weight == "None") & (f.normalization == "None")) |
        ((f.weight == "TV_TF_IDF") & (f.normalization == "Robust"))))
    full_acc = ((f.dataset == "Full") & (
        ((f.weight == "None") & (f.normalization == "None")) |
        ((f.weight == "TV_TF_IDF") & (f.normalization == "LogMinMax"))))
    subset_quant = ((f.dataset == "Subset1") & (f.weight == "TV_TF_IDF") &
                    (f.normalization == "QuantileGaussian"))
    subset_sqrt = ((f.dataset == "Subset1") & (f.weight == "TV_TF_IDF") &
                   (f.normalization == "Sqrt"))
    selected = f[full_auc | full_acc | subset_quant | subset_sqrt]
    return selected.sort_values(["dataset", "weight", "normalization", "dictionary",
                                 "normalization_order"]).reset_index(drop=True)


def fmt(x):
    return "NaN" if pd.isna(x) else f"{x:.3f}"


def write_note(all_rows: pd.DataFrame):
    full = all_rows[all_rows.dataset == "Full"]
    below = (full.acc_youden_low < MAJORITY_RATE) | (full.acc_youden_high < MAJORITY_RATE)
    rhythm_n0 = full[(full.feature == "rhythm") & (full.dictionary == "N0")]
    rhythm_below = ((rhythm_n0.acc_youden_low < MAJORITY_RATE) |
                    (rhythm_n0.acc_youden_high < MAJORITY_RATE))
    panel = all_rows[(all_rows.feature == "all") & (all_rows.dataset == "Full") &
                     (((all_rows.weight == "None") & (all_rows.normalization == "None")) |
                      ((all_rows.weight == "TV_TF_IDF") & (all_rows.normalization == "LogMinMax")))]
    # Full/ALL ACC raw and weighted comparison, retaining both available orders.
    lines = ["# Youden accuracy feasibility diagnostic", "",
             f"Full rows below 66/108 ({MAJORITY_RATE:.6f}) on either reported tie end: "
             f"{int(below.sum())}/{len(full)} ({below.mean():.1%}).",
             f"Full rhythm/N0 rows below 66/108 on either tie end: "
             f"{int(rhythm_below.sum())}/{len(rhythm_n0)} "
             f"({rhythm_below.mean():.1%}).", "",
             "Full/ALL ACC panel (raw None/None; weighted TV_TF_IDF/LogMinMax):",
             "| weighting | dictionary | order | best_accuracy | acc_youden_low | acc_youden_high | paper reading |",
             "|---|---|---|---:|---:|---:|---:|"]
    paper_raw = [0.595, 0.665, 0.625, 0.635, 0.635]
    paper_weighted = [0.595, 0.695, 0.675, 0.655, 0.635]
    dicts = ["N0", "N100", "N500", "N1000", "Full"]
    for weight, paper in (("None", paper_raw), ("TV_TF_IDF", paper_weighted)):
        for order in sorted(all_rows.normalization_order.unique()):
            for dictionary, reading in zip(dicts, paper):
                row = panel[(panel.weight == weight) & (panel.dictionary == dictionary) &
                            (panel.normalization_order == order)]
                if row.empty:
                    continue
                r = row.iloc[0]
                label = "raw" if weight == "None" else "weighted"
                lines.append(f"| {label} | {dictionary} | {order} | {fmt(r.best_accuracy)} | "
                             f"{fmt(r.acc_youden_low)} | {fmt(r.acc_youden_high)} | {reading:.3f} |")
    lines += ["", "This is a feasibility check only; the definition is not adopted. Values come from a single non-deterministic Word2Vec run (workers=3), so differences of ~0.02–0.05 are within retraining noise.", ""]
    (OUT / "YOUDEN_NOTE.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    tiny_example_check()
    membership = load_labels_and_membership()
    # Preserve the literal configuration label "None" instead of pandas NA.
    raw = pd.read_csv(RESULTS / "case_similarity_raw.csv", keep_default_na=False)
    raw["mcic_case_id"] = raw["mcic_case_id"].astype(int)
    if not set(raw.mcic_case_id).issubset(membership):
        raise ValueError("Similarity CSV contains unknown case IDs")
    outputs = []
    for config, group in raw.groupby(CONFIG, dropna=False, sort=False):
        group = group.set_index("mcic_case_id")
        for dataset in DATASETS:
            ids = [case_id for case_id, case in membership.items() if case[dataset]]
            missing = set(ids) - set(group.index)
            if missing:
                raise ValueError(f"Missing {len(missing)} {dataset} scores for config {config}")
            y = np.array([membership[i]["label"] for i in ids], dtype=int)
            s = np.round(group.loc[ids, "similarity"].to_numpy(dtype=float), 10)
            summary = youden_summary(y, s)
            outputs.append(dict(zip(CONFIG, config), dataset=dataset, n_cases=len(ids), **summary))
    all_rows = pd.DataFrame(outputs)
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows.to_csv(OUT / "youden_accuracy_all.csv", index=False)
    selected_figure_rows(all_rows).to_csv(OUT / "youden_figure3.csv", index=False)
    write_note(all_rows)
    print(f"Wrote {len(all_rows)} all-config rows and "
          f"{len(selected_figure_rows(all_rows))} Figure 3 rows to {OUT}")


if __name__ == "__main__":
    main()
