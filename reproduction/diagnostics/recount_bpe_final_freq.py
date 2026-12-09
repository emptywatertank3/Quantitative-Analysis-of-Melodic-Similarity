"""Recount BPE candidate frequency in the final encoded MTC-FS corpus.

Inputs: config.json, cache/mtc_m2w.pkl, and configured mel2word.py.
Output: results_diagnostics/bpe_candidate_size_counts.csv.
Exact command (from reproduction/): `python diagnostics/recount_bpe_final_freq.py`
This diagnostic rebuilds BPE counts only; it does not train Word2Vec or evaluate.
"""
from __future__ import annotations

import copy
import csv
import importlib.util
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
MEL2WORD_PATH = Path(CFG["mel2word_module"]).resolve()
sys.path.insert(0, str(MEL2WORD_PATH.parent))
spec = importlib.util.spec_from_file_location("mel2word_bpe_frequency_scan", MEL2WORD_PATH)
mel2word = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(mel2word)
data_path = HERE / "cache" / "mtc_m2w.pkl"
source_data = pickle.load(data_path.open("rb"))
rows = []
for feature, cfg_key in [("pitch", "pitch"), ("rhythm", "rhythm"), ("all", "all")]:
    spec_cfg = CFG["features"][cfg_key]
    data = copy.deepcopy(source_data)
    feat_code = spec_cfg["feature_option"]
    feat_str = feature
    data, bp_stat = mel2word.prep_for_bytepair(data, feat_str)
    merges = 1
    while True:
        bpword, pre_freq = mel2word.get_bped_word(
            data, "bped", bp_stat, spec_cfg["base_max_length"]
        )
        if pre_freq <= spec_cfg["base_min_frequency"]:
            break
        for midi in data:
            midi["bped"], _ = mel2word.encode_bytepair(midi["bped"], bpword)
        bp_stat[bpword] = sum(midi["bped"].count(bpword) for midi in data)
        merges += 1
        if merges % 250 == 0:
            print(f"{feature}: merges={merges}, next_candidate_freq={pre_freq}", flush=True)
    final_counts = Counter(token for midi in data for token in midi["bped"])
    original_tokens = Counter(token for midi in source_data for token in midi[f"M2W_{feat_str}"])
    candidates = {**bp_stat, **original_tokens}
    candidates = {k: v for k, v in candidates.items() if "_" in k}
    observed_candidates = set(candidates).intersection(final_counts)
    rows.append({
        "feature": feature,
        "candidate_vocab_size": len(candidates),
        "distinct_candidates_observed_in_final_bped": len(observed_candidates),
        "candidates_with_final_frequency_gt_10": sum(final_counts[t] > 10 for t in candidates),
        "candidates_with_final_frequency_eq_10": sum(final_counts[t] == 10 for t in candidates),
        "candidate_tokens_not_seen_final": sum(t not in final_counts for t in candidates),
        "merge_count": merges,
        "min_freq_stop_rule": "> 10; stop when top unused candidate frequency <= 10",
        "max_length": spec_cfg["base_max_length"],
    })
    print(f"{feature}: done {rows[-1]}", flush=True)
out = HERE / "results_diagnostics" / "bpe_candidate_size_counts.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {out}", flush=True)
