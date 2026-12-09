"""CPU pipeline for the Mel2Word Figure 3 reproduction.

This script is intentionally not run during setup: the full MIDI conversion,
BPE and Word2Vec stages are the long-running parts.
"""
from __future__ import annotations

import copy
import csv
import importlib
import hashlib
import json
import math
import os
import pickle
import re
import sys
import tarfile
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from scipy.stats import pearsonr, rankdata, norm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from build_perceptual_mapping import build_perceptual_mapping

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
for _parameter in ("seed", "workers"):
    _override = os.environ.get(f"M2W_{_parameter.upper()}")
    if _override is not None:
        CFG["word2vec"][_parameter] = int(_override)
OUT = Path(os.environ.get("M2W_RESULTS_DIR", HERE / "results")).resolve()
CACHE = HERE / "cache"
MTC_DIR = CACHE / "MTC-FS-INST-2.0" / "midi_mono"
FEATURES = CFG["features"]
_feature_override = os.environ.get("M2W_FEATURES")
if _feature_override:
    _requested_features = [item.strip() for item in _feature_override.split(",") if item.strip()]
    _unknown_features = sorted(set(_requested_features) - set(FEATURES))
    if _unknown_features:
        raise ValueError(f"Unknown M2W_FEATURES: {_unknown_features}")
    FEATURES = {name: FEATURES[name] for name in _requested_features}
SIZES = CFG["dictionary_sizes"]
FEAT_CODES = {name: spec["feature_option"] for name, spec in FEATURES.items()}
WEIGHTS = ["None", "TV", "TF", "IDF", "TF_IDF", "TV_TF", "TV_IDF", "TV_TF_IDF"]
NORMALIZATION_ORDERS = CFG.get("normalization_order", ["after_combine"])
NORMALIZATIONS = [
    "None", "L1", "L2", "MinMax", "Log", "LogMinMax", "Sqrt",
    "SqrtMinMax", "ZScore", "Robust", "ECDF", "ECDFMinMax",
    "QuantileUniform", "QuantileGaussian",
]
DICTIONARY_MISMATCHES = []


def load_mel2word():
    module_path = Path(CFG["mel2word_module"]).resolve()
    sys.path.insert(0, str(module_path.parent))
    importlib.invalidate_caches()
    return importlib.import_module("mel2word")


def extract_mtc():
    expected = CFG["expected_mtc_midi_mono_files"]
    if MTC_DIR.exists() and len(list(MTC_DIR.glob("*.mid"))) == expected:
        return
    MTC_DIR.mkdir(parents=True, exist_ok=True)
    archive = Path(CFG["mtc_archive"])
    prefix = "MTC-FS-INST-2.0/midi_mono/"
    with tarfile.open(archive, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.startswith(prefix)]
        if len(members) != expected:
            raise RuntimeError(f"Expected {expected} midi_mono files; archive has {len(members)}")
        # Extract selected MIDI files in one sequential pass through the gzip tar.
        # The archive has already been counted above and Python's data filter
        # prevents members from escaping CACHE.
        tf.extractall(path=CACHE, members=members, filter="data")
    found = list(MTC_DIR.glob("*.mid")) + list(MTC_DIR.glob("*.midi"))
    if len(found) != expected:
        raise RuntimeError(f"Extracted {len(found)} MIDI files, expected {expected}")


def cache_pickle(path: Path, build_fn):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    value = build_fn()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return value


def load_m2w_dataset(module, directory: Path, cache_name: str):
    path = CACHE / cache_name
    def build():
        data = module.get_M2W_dataset(str(directory), log_freq=500)
        return data
    data = cache_pickle(path, build)
    if not data:
        raise RuntimeError(f"No melodies loaded from {directory}")
    return data


def size_name(size):
    return "Full" if size == "Full" else f"N{size}"


def dictionary_hash(dictionary, feature, size):
    """Stable short identity for a dictionary and the special N=0 representation."""
    if dictionary is None:
        payload = {"feature": feature, "size": size, "representation": "two-event-morpheme"}
    else:
        payload = sorted((str(token), int(freq)) for token, freq in dictionary.items())
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha1(serialized.encode("utf-8")).hexdigest()[:10]


def model_identity(params):
    return (f"epochs{params['epochs']}_seed{params['seed']}_"
            f"workers{params['workers']}_neg{params['negative']}")


def token_cache_path(dataset_name, feature, label, dict_hash):
    return CACHE / "tokens" / f"{dataset_name}_{feature}_{label}_{dict_hash}.pkl"


def model_cache_path(feature, label, dict_hash):
    params = CFG["word2vec"]
    return (OUT / "models" / feature /
            f"{label}_{dict_hash}_{model_identity(params)}.model")


def build_dictionary(module, m2w_data, feature):
    spec = FEATURES[feature]
    base_path = CACHE / "dictionaries" / f"{feature}_base_v2.pkl"
    candidate_path = CACHE / "dictionaries" / f"{feature}_bpe_candidates.pkl"
    expected_base = spec["expected_base_vocab"]
    candidates = cache_pickle(
        candidate_path,
        lambda: module.BPE(
            copy.deepcopy(m2w_data), feat=spec["feature_option"], dic_size=10**9,
            min_freq=spec["base_min_frequency"], max_length=spec["base_max_length"],
        ),
    )
    expected_candidates = spec.get("expected_candidate_vocab")
    if expected_candidates is not None and len(candidates) != expected_candidates:
        msg = f"{feature} BPE candidate vocab {len(candidates)}; supplementary reports {expected_candidates}"
        print("WARNING:", msg)
        DICTIONARY_MISMATCHES.append(msg)
    if base_path.exists():
        with base_path.open("rb") as f:
            cached_base = pickle.load(f)
        if len(cached_base) != expected_base:
            base_path.unlink()
    def make_base():
        return module.get_customed_dictionary(
            candidates, dic_size=expected_base, min_freq=spec["base_min_frequency"],
            max_length=spec["base_max_length"],
        )
    base = cache_pickle(base_path, make_base)
    if len(base) != expected_base:
        raise RuntimeError(f"{feature} base vocabulary is {len(base)}, expected {expected_base}")

    dictionaries = {}
    for size in SIZES:
        if size == 0:  # N=0 is the original two-event morpheme representation.
            continue
        requested = len(base) if size == "Full" else int(size)
        source = candidates if size == "Full" else base
        dictionary = module.get_customed_dictionary(
            source, dic_size=requested, min_freq=spec["sub_min_frequency"],
            max_length=spec["sub_max_length"],
        )
        if size == "Full" and len(dictionary) != spec["expected_full_vocab"]:
            msg = (f"{feature} Full dictionary has {len(dictionary)} entries; "
                   f"supplementary reports {spec['expected_full_vocab']}")
            print("WARNING:", msg)
            DICTIONARY_MISMATCHES.append(msg)
        if isinstance(size, int) and len(dictionary) != size:
            raise RuntimeError(f"{feature} N={size} dictionary has {len(dictionary)} entries")
        p = CACHE / "dictionaries" / f"{feature}_{size_name(size)}.pkl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(dictionary, f, protocol=pickle.HIGHEST_PROTOCOL)
        dictionaries[size_name(size)] = dictionary
    return base, dictionaries


def token_sequences(module, data, dictionary, feature, size):
    feat = FEATURES[feature]["feature_option"]
    if size in (0, "N0"):
        key = {1: "M2W_pitch", 2: "M2W_rhythm", 3: "M2W_all"}[feat]
        return [row[key] for row in data]
    raw_size = len(dictionary)
    tokenized = module.get_M2W_tokenized_dataset(
        copy.deepcopy(data), dictionary, feat=feat, dic_size=raw_size,
        min_num=FEATURES[feature]["sub_min_frequency"],
        max_length=FEATURES[feature]["sub_max_length"],
    )
    key = {1: "token_pitch", 2: "token_rhythm", 3: "token_all"}[feat]
    return [row[key] for row in tokenized]


def case_number(value):
    m = re.search(r"(\d+)", str(value))
    return int(m.group(1)) if m else None


def filename_key(value):
    ascii_value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", ascii_value.lower())


def parse_binary(value):
    try:
        f = float(value)
        if f in (0.0, 1.0):
            return int(f)
    except (TypeError, ValueError):
        pass
    return None


def load_cases():
    book = Path(CFG["mcic_metadata_xlsx"])
    main = pd.read_excel(book, sheet_name="MCIC")
    subsets = pd.read_excel(book, sheet_name="MCIC Sub-Datasets")
    main["_case_id"] = main["Case"].map(case_number)
    subsets["_case_id"] = subsets["Case"].map(case_number)
    subset_cols = {c.lower().replace("-", "").replace("_", ""): c for c in subsets.columns}
    full_col = subset_cols.get("fulldataset")
    subset1_col = subset_cols.get("subdataset1")
    subset2_col = subset_cols.get("subdataset2")
    decision_col = "Decision" if "Decision" in subsets else None
    if full_col is None or decision_col is None:
        raise RuntimeError(f"Could not locate Full-Dataset/Decision columns: {list(subsets.columns)}")
    cases = []
    for case_id, group in main.groupby("_case_id", dropna=True):
        rows = group.dropna(subset=["File ID"])
        files = [str(x).strip() for x in rows["File ID"].tolist() if str(x).strip()]
        if len(files) != 2:
            continue
        sg = subsets[subsets["_case_id"] == case_id]
        if sg.empty:
            continue
        full = parse_binary(sg.iloc[0][full_col])
        subset1 = parse_binary(sg.iloc[0][subset1_col]) if subset1_col else 0
        subset2 = parse_binary(sg.iloc[0][subset2_col]) if subset2_col else 0
        if full != 1 and subset1 != 1 and subset2 != 1:
            continue
        label = parse_binary(sg.iloc[0][decision_col])
        if label is None:
            # Per personal communication with the first author (2026), included settlements are label 1.
            label = 1
        cases.append({"case_id": int(case_id), "file_a": files[0], "file_b": files[1],
                      "label": label, "Full": full == 1,
                      "Subset1": subset1 == 1, "Subset2": subset2 == 1})
    counts = {name: sum(c[name] for c in cases) for name in ("Full", "Subset1", "Subset2")}
    expected = {"Full": 108, "Subset1": 39, "Subset2": 17}
    if counts != expected:
        raise RuntimeError(f"MCIC subset counts {counts} differ from expected {expected}")
    return cases


def align_occurrence_weights(tokens, row_idx, vectorizer, matrix):
    idf = vectorizer.idf_
    result_tf, result_idf = [], []
    for token in tokens:
        key = token.lower()
        col = vectorizer.vocabulary_.get(key)
        if col is None:
            result_tf.append(0.0)
            result_idf.append(0.0)
        else:
            iv = float(idf[col])
            result_tf.append(float(matrix[row_idx, col]) / iv if iv else 0.0)
            result_idf.append(iv)
    return result_tf, result_idf


def tversky_weights(a, b):
    ca, cb = Counter(a), Counter(b)
    shared = set(ca).intersection(cb)
    la, lb = len(a), len(b)
    if not la or not lb:
        return [0.0] * la, [0.0] * lb
    alpha, beta = la / (la + lb), lb / (la + lb)
    def row_weights(seq, own, other, own_len, other_len):
        alpha = own_len / (own_len + other_len)
        beta = other_len / (own_len + other_len)
        out = []
        for token in seq:
            if token not in shared:
                out.append(0.0)
                continue
            ax, bx = own[token], other[token]
            top = ax / own_len
            bottom = top + alpha * (1 - ax / own_len) + beta * (1 - bx / other_len)
            out.append(top / bottom if bottom else 0.0)
        return out
    return row_weights(a, ca, cb, la, lb), row_weights(b, cb, ca, lb, la)


def normalize_weights(values, method):
    x = np.asarray(values, dtype=float)
    if not len(x) or method == "None":
        return x
    eps = 1e-12
    if method == "L1":
        d = np.abs(x).sum(); return x / d if d > eps else np.zeros_like(x)
    if method == "L2":
        d = np.linalg.norm(x); return x / d if d > eps else np.zeros_like(x)
    if method == "MinMax":
        d = x.max() - x.min(); return (x - x.min()) / d if d > eps else np.zeros_like(x)
    if method in ("Log", "LogMinMax", "Sqrt", "SqrtMinMax"):
        if np.any(x < 0):
            x = x - x.min()
        y = np.log1p(x) if method.startswith("Log") else np.sqrt(x)
        if method.endswith("MinMax"):
            d = y.max() - y.min(); return (y - y.min()) / d if d > eps else np.zeros_like(y)
        return y
    if method == "ZScore":
        d = x.std(); return (x - x.mean()) / d if d > eps else np.zeros_like(x)
    if method == "Robust":
        med = np.median(x); q25, q75 = np.quantile(x, [0.25, 0.75]); d = q75 - q25
        return (x - med) / d if d > eps else np.zeros_like(x)
    if method == "ECDF":
        return rankdata(x, method="average") / len(x)
    if method == "ECDFMinMax":
        ranks = rankdata(x, method="average") / len(x)
        d = ranks.max() - ranks.min(); return (ranks - ranks.min()) / d if d > eps else np.zeros_like(x)
    if method in ("QuantileUniform", "QuantileGaussian"):
        u = rankdata(x, method="average") / (len(x) + 1)
        return u if method == "QuantileUniform" else norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
    raise ValueError(method)


def combine_weight(kind, tv, tf, idf):
    if kind == "None": return None
    tv, tf, idf = (np.asarray(values, dtype=float) for values in (tv, tf, idf))
    if kind == "TV": return tv
    if kind == "TF": return tf
    if kind == "IDF": return idf
    if kind == "TF_IDF": return (1 + tf) * (1 + idf)
    if kind == "TV_TF": return (1 + tv) * (1 + tf)
    if kind == "TV_IDF": return (1 + tv) * (1 + idf)
    if kind == "TV_TF_IDF": return (1 + tv) * (1 + tf) * (1 + idf)
    raise ValueError(kind)


def mean_vector(tokens, weights, model):
    found = [(model.wv[t], weights[i] if weights is not None else 1.0)
             for i, t in enumerate(tokens) if t in model.wv]
    if not found:
        return np.zeros(model.vector_size)
    vectors = np.asarray([x[0] for x in found])
    w = np.asarray([x[1] for x in found], dtype=float)
    denom = w.sum()
    if abs(denom) < 1e-12:
        return np.zeros(model.vector_size)
    return np.average(vectors, axis=0, weights=w)


def cosine(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def best_accuracy_threshold(y, scores):
    unique = np.unique(scores)
    candidates = np.concatenate(([np.nextafter(unique.min(), -np.inf)], unique,
                                 [np.nextafter(unique.max(), np.inf)]))
    vals = [(float(np.mean((scores >= t).astype(int) == y)), float(t)) for t in candidates]
    best = max(v[0] for v in vals)
    # Tie rule is explicit because the paper does not specify one.
    threshold = max(t for acc, t in vals if abs(acc - best) < 1e-12)
    return best, threshold


def accuracy_alternatives(y, scores):
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    total = positives + negatives
    acc = (tpr * positives + (1 - fpr) * negatives) / total
    finite = np.isfinite(thresholds)
    balanced = (tpr + 1 - fpr) / 2
    youden_j = tpr - fpr
    max_j = np.max(youden_j)
    max_j_indices = np.flatnonzero(np.isclose(youden_j, max_j, rtol=0, atol=1e-12))
    youden_threshold = np.max(thresholds[max_j_indices])
    acc_at_youden = float(np.mean((scores >= youden_threshold).astype(int) == y))
    return {
        "acc_roc_all": float(np.max(acc)),
        "acc_roc_finite": float(np.max(acc[finite])) if np.any(finite) else float("nan"),
        "balanced_acc_max": float(np.max(balanced)),
        "acc_at_youden": acc_at_youden,
    }


def build_weights(kind, tv, tf, idf, method, order):
    if kind == "None":
        return None
    if order == "after_combine":
        return normalize_weights(combine_weight(kind, tv, tf, idf), method)
    if order == "per_component":
        ntv, ntf, nidf = (normalize_weights(v, method) for v in (tv, tf, idf))
        return combine_weight(kind, ntv, ntf, nidf)
    raise ValueError(order)


def verify_single_weight_order_equivalence():
    examples = {
        "TV": ([0.0, 0.2, 0.8], [0.0, 0.3, 0.7], [1.2, 1.5, 2.0]),
        "TF": ([0.1, 0.4, 0.5], [0.0, 0.2, 0.8], [1.2, 1.5, 2.0]),
        "IDF": ([0.1, 0.4, 0.5], [0.0, 0.2, 0.8], [1.2, 1.5, 2.0]),
    }
    for kind, (tv, tf, idf) in examples.items():
        for method in NORMALIZATIONS:
            old = build_weights(kind, tv, tf, idf, method, "after_combine")
            new = build_weights(kind, tv, tf, idf, method, "per_component")
            if not np.allclose(old, new, equal_nan=True, atol=1e-12):
                raise AssertionError(f"Single-component normalization differs for {kind}/{method}")


def verify_auc_scale_invariance(metrics):
    """Rounding makes scale-invariant cosine AUC ties deterministic."""
    test_rows = metrics[
        ((metrics["normalization_order"] == "after_combine") &
         metrics["weight"].isin(WEIGHTS)) |
        ((metrics["normalization_order"] == "per_component") &
         metrics["weight"].isin(["None", "TV", "TF", "IDF"]))
    ]
    keys = ["dataset", "feature", "dictionary", "weight", "normalization_order"]
    tested = 0
    for _, group in test_rows.groupby(keys, dropna=False):
        values = group[group["normalization"].isin(["None", "L1", "L2"])].set_index("normalization")["auc"]
        if not all(name in values.index for name in ("None", "L1", "L2")):
            continue
        if not (values["None"] == values["L1"] == values["L2"]):
            raise AssertionError(f"None/L1/L2 AUC mismatch for {group[keys].iloc[0].to_dict()}: {values.to_dict()}")
        tested += 1
    if not tested:
        raise AssertionError("No None/L1/L2 AUC groups were checked")
    return tested


def eval_one(feature, size, dict_hash, mtc_tokens, mcic_tokens, cases, mapping, mcic_names):
    label = size_name(size)
    model_path = model_cache_path(feature, label, dict_hash)
    model = Word2Vec.load(str(model_path))
    full_names = {filename_key(name) for c in cases if c["Full"]
                  for name in (c["file_a"], c["file_b"])}
    corpus_mcic_pairs = [(name, seq) for name, seq in zip(mcic_names, mcic_tokens)
                         if filename_key(name) in full_names]
    corpus = mtc_tokens + [seq for _, seq in corpus_mcic_pairs]
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform([" ".join(s) for s in corpus]).tocsr()
    name_to_row = {name: len(mtc_tokens) + i for i, (name, _) in enumerate(corpus_mcic_pairs)}
    token_by_name = dict(zip(mcic_names, mcic_tokens))
    canonical_names = {filename_key(name): name for name in mcic_names}
    case_scores = {order: {w: {} for w in WEIGHTS} for order in NORMALIZATION_ORDERS}
    diag_accum = {}
    for case in cases:
        a_name = canonical_names.get(filename_key(case["file_a"]))
        b_name = canonical_names.get(filename_key(case["file_b"]))
        if a_name not in name_to_row or b_name not in name_to_row:
            raise RuntimeError(f"Missing tokenized MCIC MIDI for case {case['case_id']}: {case['file_a']}, {case['file_b']}")
        a, b = token_by_name[a_name], token_by_name[b_name]
        ia, ib = name_to_row[a_name], name_to_row[b_name]
        tf_a, idf_a = align_occurrence_weights(a, ia, vectorizer, matrix)
        tf_b, idf_b = align_occurrence_weights(b, ib, vectorizer, matrix)
        tv_a, tv_b = tversky_weights(a, b)
        for kind in WEIGHTS:
            for method in NORMALIZATIONS:
                for order in NORMALIZATION_ORDERS:
                    na = build_weights(kind, tv_a, tf_a, idf_a, method, order)
                    nb = build_weights(kind, tv_b, tf_b, idf_b, method, order)
                    for seq, weights in ((a, na), (b, nb)):
                        vals = np.ones(len(seq), dtype=float) if weights is None else np.asarray(weights, dtype=float)
                        vals = np.asarray([w for token, w in zip(seq, vals) if token in model.wv], dtype=float)
                        key = (order, kind, method)
                        stat = diag_accum.setdefault(key, {"songs": 0, "near_zero_sum": 0,
                                                            "negative_sum": 0, "tokens": 0,
                                                            "negative_tokens": 0})
                        stat["songs"] += 1
                        stat["near_zero_sum"] += int(abs(float(vals.sum())) < 1e-6)
                        stat["negative_sum"] += int(float(vals.sum()) < 0)
                        stat["tokens"] += len(vals)
                        stat["negative_tokens"] += int(np.sum(vals < 0))
                    va, vb = mean_vector(a, na, model), mean_vector(b, nb, model)
                    stat = diag_accum[(order, kind, method)]
                    stat["zero_vector_cases"] = stat.get("zero_vector_cases", 0) + int(
                        np.linalg.norm(va) < 1e-15 or np.linalg.norm(vb) < 1e-15)
                    case_scores[order][kind].setdefault(method, {})[case["case_id"]] = cosine(va, vb)

    summaries, raw = [], []
    human = mapping.groupby("mcic_case_id")["yuan_melody_perceptual_similarity"].mean()
    for order in NORMALIZATION_ORDERS:
      for kind in WEIGHTS:
        for method in NORMALIZATIONS:
            d = case_scores[order][kind][method]
            for dataset_name in ("Full", "Subset1", "Subset2"):
                selected = [c for c in cases if c[dataset_name]]
                ids = [c["case_id"] for c in selected]
                y = np.asarray([c["label"] for c in selected], dtype=int)
                scores = np.round(np.asarray([d[i] for i in ids], dtype=float), 10)
                auc = float(roc_auc_score(y, scores))
                acc, threshold = best_accuracy_threshold(y, scores)
                acc_alternatives = accuracy_alternatives(y, scores)
                pairs = [(float(np.round(d[i], 10)), float(human.loc[i])) for i in ids
                          if i in human.index and pd.notna(human.loc[i])]
                if dataset_name != "Subset1":
                    pairs = []
                pearson = float(pearsonr(*np.asarray(pairs).T).statistic) if len(pairs) > 2 else float("nan")
                summaries.append({"dataset": dataset_name, "feature": feature, "dictionary": label,
                                  "weight": kind, "normalization": method,
                                  "normalization_order": order, "n_cases": len(ids),
                                  "auc": auc, "best_accuracy": acc, "threshold": threshold,
                                  **acc_alternatives,
                                  "n_perceptual": len(pairs), "pearson": pearson})
            for cid, score in d.items():
                raw.append({"feature": feature, "dictionary": label, "weight": kind,
                            "normalization": method, "normalization_order": order,
                            "mcic_case_id": cid, "similarity": score})
    diagnostics = []
    for (order, kind, method), stat in diag_accum.items():
        d = case_scores[order][kind][method]
        zero_cosine_cases = sum(abs(float(score)) < 1e-15 for score in d.values())
        diagnostics.append({"feature": feature, "dictionary": label, "weight": kind,
                            "normalization": method, "normalization_order": order,
                            "n_songs": stat["songs"],
                            "near_zero_sum_song_fraction": stat["near_zero_sum"] / stat["songs"] if stat["songs"] else 0,
                            "negative_sum_song_fraction": stat["negative_sum"] / stat["songs"] if stat["songs"] else 0,
                            "negative_weight_token_fraction": stat["negative_tokens"] / stat["tokens"] if stat["tokens"] else 0,
                            "zero_vector_case_count": stat.get("zero_vector_cases", 0),
                            "zero_cosine_case_count": zero_cosine_cases})
    return summaries, raw, diagnostics


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    module = load_mel2word()
    extract_mtc()
    mtc = load_m2w_dataset(module, MTC_DIR, "mtc_m2w.pkl")
    if len(mtc) != CFG["expected_mtc_midi_mono_files"]:
        raise RuntimeError(f"MTC Mel2Word conversion loaded {len(mtc)} songs")
    mcic_dir = Path(CFG["mcic_midi_dir"])
    mcic = load_m2w_dataset(module, mcic_dir, "mcic_m2w.pkl")
    cases = load_cases()
    ids_path = Path(CFG.get("perceptual_mapping_ids_csv", "data/mcic_yuan_mapping_ids.csv"))
    if not ids_path.is_absolute():
        ids_path = HERE / ids_path
    legacy_value = CFG.get("perceptual_mapping_csv", "")
    legacy_path = Path(legacy_value) if legacy_value else None
    if legacy_path is not None and not legacy_path.is_absolute():
        legacy_path = HERE / legacy_path
    mapping = build_perceptual_mapping(
        yuan_csv=Path(CFG["yuan_csv"]),
        ids_csv=ids_path,
        legacy_mapping_csv=legacy_path,
    )
    verify_single_weight_order_equivalence()
    subset_counts = {name: sum(c[name] for c in cases) for name in ("Full", "Subset1", "Subset2")}
    run_manifest = {
        "gensim_version": __import__("gensim").__version__,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "word2vec": {"requested": CFG["word2vec"], "unspecified": "installed Gensim defaults"},
        "normalization_orders": NORMALIZATION_ORDERS,
        "accuracy_definitions": ["best_accuracy_threshold", "acc_roc_all", "acc_roc_finite", "balanced_acc_max", "acc_at_youden"],
        "word2vec_resolved": {},
        "dictionary_hashes": {},
        "regression_checks": {"single_weight_orders_equivalent": True},
        "datasets": {"MTC-FS_midi_mono": len(mtc), "MCIC_MIDI_files": len(mcic),
                     "evaluation_case_counts": subset_counts,
                     "idf_corpus": "all MTC-FS melodies + MIDI belonging to MCIC Full-Dataset cases"},
        "assumptions": [
            "Sub-dictionary frequency condition follows mel2word.py (>14), checked against expected sizes.",
            "N=0 uses two-event morphemes as tokens and trains a corresponding Word2Vec model.",
            "Both post-combination normalization and component-wise normalization are computed; component-wise order follows the author's clarification that components are normalized before combination.",
            "Best-accuracy threshold candidates are unique observed scores plus all-positive/all-negative endpoints; ties choose the largest threshold. ROC-based variants are also recorded without choosing one as authoritative.",
            "Pearson is reported only for Subset1, matching the 39-case Yuan perceptual mapping; Full Dataset has no reported perceptual metric.",
            "Dictionary and token/model cache identities include a stable dictionary hash; model names also include epochs, seed, workers, and negative-sampling parameters.",
            "The configured Gensim defaults are pinned to the resolved values from Gensim 4.3.3 for this run.",
        ],
        "supplementary_figure3_normalizations": {
            "Full/ALL/AUC": "Robust",
            "Full/ALL/Accuracy": "LogMinMax",
            "Subset1/ALL/Pearson": "Sqrt",
        },
    }
    (OUT / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    all_summaries, all_raw, all_diagnostics = [], [], []
    for feature in FEATURES:
        _, dictionaries = build_dictionary(module, mtc, feature)
        for size in SIZES:
            label = size_name(size)
            dictionary = dictionaries.get(label)
            dict_hash = dictionary_hash(dictionary, feature, label)
            run_manifest["dictionary_hashes"][f"{feature}/{label}"] = dict_hash
            for dataset_name, dataset in [("mtc", mtc), ("mcic", mcic)]:
                path = token_cache_path(dataset_name, feature, label, dict_hash)
                seqs = cache_pickle(
                    path, lambda d=dataset, di=dictionary, fe=feature, sz=size:
                        token_sequences(module, d, di, fe, sz),
                )
                if dataset_name == "mtc":
                    mtc_tok = seqs
                else:
                    mcic_tok = seqs
            model_path = model_cache_path(feature, label, dict_hash)
            model_path.parent.mkdir(parents=True, exist_ok=True)
            if not model_path.exists():
                sentences = [list(s) for s in mtc_tok if s]
                params = CFG["word2vec"]
                model = Word2Vec(sentences=sentences, vector_size=params["vector_size"],
                                 window=params["window"], min_count=params["min_count"], sg=params["sg"],
                                 epochs=params["epochs"], negative=params["negative"],
                                 workers=params["workers"], seed=params["seed"])
                model.save(str(model_path))
            model_info = Word2Vec.load(str(model_path))
            run_manifest["word2vec_resolved"][f"{feature}/{label}"] = {
                "vector_size": model_info.vector_size,
                "window": model_info.window,
                "min_count": model_info.min_count,
                "sg": model_info.sg,
                "epochs": model_info.epochs,
                "negative": model_info.negative,
                "seed": model_info.seed,
                "workers": model_info.workers,
                "vocab_size": len(model_info.wv),
                "model_file": str(model_path),
                "dictionary_hash": dict_hash,
            }
            feature_summary, feature_raw, feature_diagnostics = eval_one(
                feature, size, dict_hash, mtc_tok, mcic_tok, cases, mapping,
                [row["f_name"] for row in mcic],
            )
            all_summaries.extend(feature_summary)
            all_raw.extend(feature_raw)
            all_diagnostics.extend(feature_diagnostics)
            print(f"Finished {feature}/{label}")
    metrics = pd.DataFrame(all_summaries)
    auc_scale_groups = verify_auc_scale_invariance(metrics)
    raw = pd.DataFrame(all_raw)
    diagnostics = pd.DataFrame(all_diagnostics)
    metrics.to_csv(OUT / "figure3_metrics.csv", index=False)
    raw.to_csv(OUT / "case_similarity_raw.csv", index=False)
    diagnostics.to_csv(OUT / "weight_diagnostics.csv", index=False)
    all_feature = metrics[metrics["feature"] == "all"]
    panel_specs = [
        ("AUC", "Full", "auc", "Robust"),
        ("Accuracy", "Full", "best_accuracy", "LogMinMax"),
        ("Pearson", "Subset1", "pearson", "Sqrt"),
    ]
    selected_rows = []
    for metric_name, dataset_name, value_col, weighted_norm in panel_specs:
        for _, row in all_feature[
            (all_feature["dataset"] == dataset_name) &
            (all_feature["weight"] == "None") &
            (all_feature["normalization"] == "None")
        ].iterrows():
            selected_rows.append({**row.to_dict(), "metric": metric_name,
                                  "series": "Raw tokens", "value": row[value_col]})
        for _, row in all_feature[
            (all_feature["dataset"] == dataset_name) &
            (all_feature["weight"] == "TV_TF_IDF") &
            (all_feature["normalization"] == weighted_norm)
        ].iterrows():
            selected_rows.append({**row.to_dict(), "metric": metric_name,
                                  "series": "TV×TF×IDF", "value": row[value_col]})
    selected = pd.DataFrame(selected_rows)
    selected.to_csv(OUT / "figure3_selected_metrics.csv", index=False)
    run_manifest["dictionary_mismatches"] = DICTIONARY_MISMATCHES
    run_manifest["assertions"] = {
        "n_mtc_midi_mono": len(mtc) == CFG["expected_mtc_midi_mono_files"],
        "case_subset_counts": subset_counts,
        "single_weight_normalization_orders_equivalent": True,
        "none_l1_l2_auc_equal_in_scale_invariant_orders": auc_scale_groups,
        "metrics_rows": len(metrics),
        "case_similarity_rows": len(raw),
    }
    (OUT / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    print(f"Wrote {OUT / 'figure3_metrics.csv'} and case_similarity_raw.csv")


if __name__ == "__main__":
    main()
