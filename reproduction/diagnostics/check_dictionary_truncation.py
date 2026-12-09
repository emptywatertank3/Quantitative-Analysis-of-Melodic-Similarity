"""Verify that base truncation does not change N=100/500/1000 token sets.

Inputs: config.json; cache/dictionaries/{feature}_base_v2.pkl and
cache/dictionaries/{feature}_bpe_candidates.pkl; configured mel2word.py.
Outputs: results/dictionary_truncation_check.csv; exits nonzero if any key sets differ.
Exact command (from reproduction/): `python diagnostics/check_dictionary_truncation.py`
No Word2Vec training or evaluation is performed.
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
module_path = Path(CFG["mel2word_module"]).resolve()
sys.path.insert(0, str(module_path.parent))
spec = importlib.util.spec_from_file_location("mel2word_for_truncation_check", module_path)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)

rows = []
cache = HERE / "cache" / "dictionaries"
for feature, settings in CFG["features"].items():
    base = pickle.loads((cache / f"{feature}_base_v2.pkl").read_bytes())
    candidates = pickle.loads((cache / f"{feature}_bpe_candidates.pkl").read_bytes())
    for size in (100, 500, 1000):
        kwargs = {
            "dic_size": size,
            "min_freq": settings["sub_min_frequency"],
            "max_length": settings["sub_max_length"],
        }
        from_base = module.get_customed_dictionary(base, **kwargs)
        from_candidates = module.get_customed_dictionary(candidates, **kwargs)
        keys_base, keys_candidates = set(from_base), set(from_candidates)
        rows.append({
            "feature": feature,
            "dictionary_size": size,
            "base_key_count": len(keys_base),
            "candidate_key_count": len(keys_candidates),
            "key_sets_identical": keys_base == keys_candidates,
            "only_from_base": len(keys_base - keys_candidates),
            "only_from_candidates": len(keys_candidates - keys_base),
        })
        assert keys_base == keys_candidates, f"Key set mismatch: {feature} N={size}"

out = HERE / "results" / "dictionary_truncation_check.csv"
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
print(f"All {len(rows)} key-set assertions passed; wrote {out}")
