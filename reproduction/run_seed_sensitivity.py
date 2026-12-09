"""Run deterministic ALL-feature Word2Vec seeds and aggregate Figure 3 metrics."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec


HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("M2W_RESULTS_DIR", HERE / "results_v4")).resolve()
RUNNER = HERE / "run_reproduction.py"
PYTHON = HERE / ".venv" / "bin" / "python"
SEEDS = (1, 2, 3, 4, 5)
CSV_OUTPUTS = (
    "figure3_metrics.csv",
    "figure3_selected_metrics.csv",
    "case_similarity_raw.csv",
    "weight_diagnostics.csv",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_seed(seed: int, output: Path) -> None:
    env = os.environ.copy()
    env.update({
        "PYTHONHASHSEED": "0",
        "M2W_SEED": str(seed),
        "M2W_WORKERS": "1",
        "M2W_FEATURES": "all",
        "M2W_RESULTS_DIR": str(output),
    })
    output.mkdir(parents=True, exist_ok=True)
    print(f"Running ALL feature with seed={seed} -> {output}", flush=True)
    subprocess.run([str(PYTHON), "-u", str(RUNNER)], cwd=HERE, env=env, check=True)


def compare_repeated_seed(first: Path, repeated: Path) -> dict:
    files = {}
    for name in CSV_OUTPUTS:
        a, b = first / name, repeated / name
        files[name] = {
            "sha256_first": sha256_file(a),
            "sha256_repeat": sha256_file(b),
            "identical": a.read_bytes() == b.read_bytes(),
        }
    model_results = {}
    manifest_a = json.loads((first / "run_manifest.json").read_text())
    manifest_b = json.loads((repeated / "run_manifest.json").read_text())
    for key in sorted(manifest_a["word2vec_resolved"]):
        ma = Word2Vec.load(manifest_a["word2vec_resolved"][key]["model_file"])
        mb = Word2Vec.load(manifest_b["word2vec_resolved"][key]["model_file"])
        same_vocab = ma.wv.key_to_index == mb.wv.key_to_index
        same_vectors = same_vocab and np.array_equal(ma.wv.vectors, mb.wv.vectors)
        same_negative_weights = True
        if hasattr(ma, "syn1neg") or hasattr(mb, "syn1neg"):
            same_negative_weights = (
                hasattr(ma, "syn1neg") and hasattr(mb, "syn1neg") and
                np.array_equal(ma.syn1neg, mb.syn1neg)
            )
        model_results[key] = {
            "same_vocabulary": same_vocab,
            "same_input_vectors": same_vectors,
            "same_negative_sampling_weights": same_negative_weights,
        }
    identical = all(v["identical"] for v in files.values()) and all(
        v["same_vocabulary"] and v["same_input_vectors"] and v["same_negative_sampling_weights"]
        for v in model_results.values()
    )
    return {"identical": identical, "csv_files": files, "models": model_results}


def aggregate_seed_metrics(seed_dirs: dict[int, Path]) -> pd.DataFrame:
    frames = []
    for seed, folder in seed_dirs.items():
        df = pd.read_csv(folder / "figure3_selected_metrics.csv")
        df["seed"] = seed
        frames.append(df)
    joined = pd.concat(frames, ignore_index=True)
    key_cols = [
        "metric", "dataset", "feature", "dictionary", "series", "weight",
        "normalization", "normalization_order",
    ]
    value_wide = joined.pivot(index=key_cols, columns="seed", values="value").reset_index()
    seed_cols = [seed for seed in SEEDS if seed in value_wide.columns]
    value_wide["n_seeds"] = value_wide[seed_cols].count(axis=1)
    value_wide["mean"] = value_wide[seed_cols].mean(axis=1)
    value_wide["std_sample"] = value_wide[seed_cols].std(axis=1, ddof=1)
    value_wide["min"] = value_wide[seed_cols].min(axis=1)
    value_wide["max"] = value_wide[seed_cols].max(axis=1)
    return value_wide


def main() -> None:
    seed_root = OUT / "seed_runs"
    stability_dir = OUT / "stability" / "seed1_repeat"
    seed_dirs = {seed: seed_root / f"seed{seed}" for seed in SEEDS}

    # First seed-1 run contributes to the variance table; an independent repeat
    # checks end-to-end determinism before the remaining seeds are launched.
    run_seed(1, seed_dirs[1])
    run_seed(1, stability_dir)
    stability = compare_repeated_seed(seed_dirs[1], stability_dir)
    (OUT / "seed_stability_check.json").write_text(
        json.dumps(stability, indent=2), encoding="utf-8"
    )
    if not stability["identical"]:
        raise RuntimeError("Repeated seed=1 results differed; stopped before seeds 2–5")
    print("Repeated seed=1 run is exactly reproducible.", flush=True)

    for seed in SEEDS[1:]:
        run_seed(seed, seed_dirs[seed])

    variance = aggregate_seed_metrics(seed_dirs)
    variance.to_csv(OUT / "seed_variance.csv", index=False)
    manifest = {
        "feature": "all",
        "seeds": list(SEEDS),
        "workers": 1,
        "PYTHONHASHSEED": "0",
        "repeat_seed": 1,
        "repeat_exactly_identical": stability["identical"],
        "aggregation": "mean and sample standard deviation (ddof=1) of Figure 3 selected metrics",
        "seed_runs": {str(seed): str(path) for seed, path in seed_dirs.items()},
        "stability_repeat": str(stability_dir),
        "variance_rows": len(variance),
    }
    (OUT / "seed_sensitivity_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {OUT / 'seed_variance.csv'} ({len(variance)} rows)", flush=True)


if __name__ == "__main__":
    main()
